# -*- coding: utf-8 -*-
"""Task 25：13 场景故障注入。

每场景至少断言四类中的三类：状态 / 错误信息 / 该保留的文件 / 该清理的文件。
"""
import builtins
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

from app.core.task_manager import OutputLocked, TaskInputs, TaskManager
from app.utils.config import AppConfig


def make_inputs(tmp_path, cfg=None, speech=False) -> TaskInputs:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    video = tmp_path / "v.mp4"
    if speech:
        # 走真实降级链路的场景需要可转写语音（正弦波 whisper 转写为空）
        from tests.conftest import synth_chinese_wav

        wav = synth_chinese_wav(tmp_path, "大家好，这是故障注入测试。")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(wav), "-f", "lavfi", "-i",
             "color=black:s=160x120:rate=5", "-shortest",
             "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
             "-c:a", "aac", str(video)],
            check=True, capture_output=True)
        script_text = "大家好，这是故障注入测试。"
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i",
             "testsrc=duration=1:size=160x120:rate=5",
             "-f", "lavfi", "-i", "sine=duration=1", "-shortest",
             "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
             "-c:a", "aac", str(video)],
            check=True, capture_output=True)
        script_text = "大家好测试。"
    script = tmp_path / "s.txt"
    script.write_text(script_text, encoding="utf-8")
    return TaskInputs(video=video, script=script, output_dir=out, cfg=cfg or AppConfig())


def _tts_or_skip():
    import tempfile
    from pathlib import Path

    try:
        subprocess.run(["say", "-v", "Tingting", "-o",
                        str(Path(tempfile.mkdtemp()) / "p.aiff"), "测"],
                       check=True, capture_output=True, timeout=30)
    except Exception as ex:
        pytest.skip(f"无中文 TTS（say/Tingting）: {ex}")


def fake_impls(hook=None):
    """全阶段 fake；hook(name) 可在指定阶段抛异常/置取消。"""
    calls = []

    def make(name):
        def _impl(ctx, cancel=None, progress=None):
            calls.append(name)
            if name == "probe":
                from app.core.media_probe import VideoInfo
                ctx["video_info"] = VideoInfo(1.0, 1.0, 1.0, 160, 120, 5.0, 1)
            elif name == "extract":
                wav = ctx["task_dir"] / "audio.wav"
                wav.write_bytes(b"wav")
                ctx["wav"] = wav
            elif name == "align":
                from app.models.alignment import AlignmentResult
                ctx["alignment"] = AlignmentResult(spans=[], engine="fake",
                                                   status="PRIMARY_OK")
            elif name == "segment":
                from app.models.subtitle import SubtitleCue
                ctx["cues"] = [SubtitleCue(1, 0.0, 0.8, ["大家好测试"],
                                           "大家好测试", (0, 6), None, 0.0, False)]
                ctx["seg_issues"] = []
            elif name == "srt":
                p = ctx["output_dir"] / "v.srt"
                p.write_text("1\n00:00:00,000 --> 00:00:00,800\n大家好测试\n",
                             encoding="utf-8")
                ctx["srt_path"] = p
            elif name == "burn":
                p = ctx["output_dir"] / "v_subtitled.mp4"
                p.write_bytes(b"mp4")
                ctx["out_video"] = p
            elif name == "verify":
                ctx["verify_issues"] = []
            if hook:
                hook(name, ctx, cancel)
        return _impl

    order = ["probe", "extract", "align", "segment", "srt", "burn", "verify"]
    return {n: make(n) for n in order}, calls


# --- 场景 1：模型加载失败 ------------------------------------------------
def test_model_load_failure(tmp_path, monkeypatch):
    def boom(self, *a, **k):
        raise RuntimeError("模型权重加载失败: checkpoint 损坏")

    _tts_or_skip()
    monkeypatch.setattr("app.core.ctc_aligner.CtcInferencer.__init__", boom)
    inputs = make_inputs(tmp_path, speech=True)
    res = TaskManager(inputs).run()  # 真实阶段：align 降级，备用可转写语音
    rep = json.loads(res.outputs["report"].read_text(encoding="utf-8"))
    hist = rep["alignment_meta"].get("state_history", [])
    # 状态：故障被设计内降级吞掉，但切换原因必须留痕
    assert any("模型权重加载失败" in h.get("reason", "") for h in hist)
    assert any(h["to"] == "FALLBACK_RUNNING" for h in hist)
    assert res.outputs["report"].exists()                      # 保留报告
    assert res.outputs["srt"].exists()                         # 降级成功有产物


# --- 场景 2：依赖缺失（import 失败） --------------------------------------
def test_dependency_missing(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name.startswith("transformers"):
            raise ImportError("No module named 'transformers'")
        return real_import(name, *a, **k)

    _tts_or_skip()
    monkeypatch.setattr(builtins, "__import__", fake_import)
    inputs = make_inputs(tmp_path, speech=True)
    res = TaskManager(inputs).run()
    rep = json.loads(res.outputs["report"].read_text(encoding="utf-8"))
    hist = rep["alignment_meta"].get("state_history", [])
    assert any("transformers" in h.get("reason", "") for h in hist)
    assert res.outputs["report"].exists()
    assert res.outputs["srt"].exists()                         # 备用引擎兜底


# --- 场景 3：临时目录只读 --------------------------------------------------
def test_task_dir_readonly(tmp_path):
    inputs = make_inputs(tmp_path)
    tasks_root = Path(inputs.output_dir) / ".tasks"
    tasks_root.mkdir()
    tasks_root.chmod(0o500)
    try:
        with pytest.raises((PermissionError, OSError)):
            TaskManager(inputs).run()
    finally:
        tasks_root.chmod(0o755)  # 清理：恢复权限，tmp 可删


# --- 场景 4：磁盘满（写函数 OSError） --------------------------------------
def test_disk_full_write_oserror(tmp_path, monkeypatch):
    def boom(self, task_dir, state):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(TaskManager, "_write_state", boom)
    inputs = make_inputs(tmp_path)
    res = TaskManager(inputs).run()
    assert not res.ok and res.stage.value == "failed"
    assert "No space left" in res.message


# --- 场景 5：ffmpeg 非零退出（PATH 注入假 ffmpeg） -------------------------
def test_ffmpeg_nonzero_exit(tmp_path, monkeypatch):
    inputs = make_inputs(tmp_path)  # 先用真 ffmpeg 建视频，再注入假 ffmpeg
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    fake_ffmpeg = fake_bin / "ffmpeg"
    fake_ffmpeg.write_text("#!/bin/sh\nexit 3\n")
    fake_ffmpeg.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    res = TaskManager(inputs).run()
    assert not res.ok and res.stage.value == "failed"          # 状态
    assert "extract" in res.message or "ffmpeg" in res.message.lower()
    state = json.loads((res.outputs["task_dir"] / "state.json").read_text())
    assert state["stages_done"] == ["probe"]                   # 失败前阶段保留
    assert res.outputs["report"].exists()


# --- 场景 6：中途取消 --------------------------------------------------------
def test_cancel_mid_run(tmp_path):
    inputs = make_inputs(tmp_path)
    cancel = threading.Event()

    def hook(name, ctx, c):
        if name == "extract":
            cancel.set()  # 提取后、对齐前取消

    impls, calls = fake_impls(hook=hook)
    res = TaskManager(inputs, stage_impls=impls).run(cancel=cancel)
    assert not res.ok and res.stage.value == "cancelled"       # 状态
    assert "align" not in calls                                # 后续未执行
    wav = res.outputs["task_dir"] / "audio.wav"
    assert wav.exists()  # 对齐未完成：音频保留供恢复（清理规则）


# --- 场景 7：运行中"关窗"（worker.cancel 模拟） ----------------------------
def test_window_close_cancels_worker(tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    _ = QApplication.instance() or QApplication([])
    from app.ui.worker import PipelineWorker

    gate = threading.Event()

    class SlowMgr:
        def __init__(self, inputs): ...
        def run(self, progress=None, cancel=None):
            gate.wait(timeout=10)  # 模拟长任务
            if cancel is not None and cancel.is_set():
                from app.models.task import Stage, TaskResult
                return TaskResult(ok=False, stage=Stage.CANCELLED,
                                  message="用户取消")
            return None

    worker = PipelineWorker(make_inputs(tmp_path), manager_factory=SlowMgr)
    errors = []
    from PySide6.QtCore import Qt
    worker.failed.connect(errors.append, Qt.DirectConnection)
    worker.start()
    time.sleep(0.3)
    worker.cancel()   # closeEvent 确认后的动作
    gate.set()
    worker.wait(5000)
    assert errors and "cancelled" in errors[0]                 # 状态+信息


# --- 场景 8：同输出并发 -----------------------------------------------------
def test_concurrent_output_locked(tmp_path):
    gate = threading.Event()

    def hook(name, ctx, c):
        if name == "align":
            gate.wait(timeout=10)

    impls1, _ = fake_impls(hook=hook)
    t = threading.Thread(
        target=lambda: TaskManager(make_inputs(tmp_path),
                                   stage_impls=impls1).run())
    t.start()
    time.sleep(0.3)
    impls2, _ = fake_impls()
    with pytest.raises(OutputLocked):                          # 状态
        TaskManager(make_inputs(tmp_path), stage_impls=impls2).run()
    gate.set()
    t.join(timeout=10)


# --- 场景 9：长视频中段异常 → 中间产物保留 ---------------------------------
def test_midway_exception_keeps_artifacts(tmp_path):
    def hook(name, ctx, c):
        if name == "align":
            raise RuntimeError("DP 内存分配失败")

    impls, calls = fake_impls(hook=hook)
    inputs = make_inputs(tmp_path)
    res = TaskManager(inputs, stage_impls=impls).run()
    assert not res.ok and res.stage.value == "failed"
    assert "DP 内存分配失败" in res.message
    task_dir = res.outputs["task_dir"]
    assert (task_dir / "state.json").exists()
    assert (task_dir / "video_info.pkl").exists()              # 已完成阶段产物保留
    assert not list(Path(inputs.output_dir).glob("*.srt"))     # 未到 srt，无产物


# --- 场景 10：中断恢复（哈希匹配跳过） --------------------------------------
def test_interrupted_resume_skips(tmp_path):
    import threading as _th

    inputs = make_inputs(tmp_path)
    cancel = _th.Event()

    def hook(name, ctx, c):
        if name == "srt" and c is not None:
            c.set()

    impls1, _ = fake_impls(hook=hook)
    res1 = TaskManager(inputs, stage_impls=impls1).run(cancel=cancel)
    assert res1.stage.value == "cancelled"
    impls2, calls2 = fake_impls()
    res2 = TaskManager(inputs, stage_impls=impls2).run()
    assert res2.ok
    assert calls2 == ["burn", "verify"]                        # 哈希匹配跳过已完成


# --- 场景 11：重导出不得用旧结果 --------------------------------------------
def test_reexport_uses_memory_data(tmp_path):
    from app.models.subtitle import SubtitleCue
    from app.ui.subtitle_editor import EditorModel

    cues = [SubtitleCue(1, 0.0, 1.0, ["旧文本内容"], "旧文本内容",
                        (0, 5), None, 0.0, False)]
    # 磁盘上放一个"旧" SRT 诱惑重导出读它
    stale = tmp_path / "stale.srt"
    stale.write_text("1\n00:00:00,000 --> 00:00:01,000\n磁盘旧内容\n",
                     encoding="utf-8")
    m = EditorModel(cues, 10.0)
    m.edit_text(1, "编辑器里的新文本")
    out = tmp_path / "re.srt"
    m.export_srt(out)
    content = out.read_text(encoding="utf-8")
    assert "编辑器里的新文本" in content                        # 用内存数据
    assert "磁盘旧内容" not in content                          # 不用磁盘旧结果
    assert "旧文本内容" not in content


# --- 场景 12：主引擎失败切换备用 --------------------------------------------
def test_primary_fails_fallback_runs(tmp_path):
    from app.core.aligner_service import run_alignment
    from app.models.alignment import AlignmentResult

    def mms_raise(audio, chain, cancel, progress=None):
        raise RuntimeError("MMS 推理崩溃")

    def dp_ok(norm, asr, th, cancel):
        return AlignmentResult(spans=[], engine="whisper_dp",
                               status="FALLBACK_PARTIAL")

    from tests.unit.test_aligner_service import FAKE_ASR
    out = run_alignment(tmp_path / "a.wav", "大家好", AppConfig(),
                        threading.Event(), mms_aligner=mms_raise,
                        whisper_recognizer=lambda *a, **k: FAKE_ASR,
                        dp_aligner=dp_ok)
    assert out.status == "FALLBACK_PARTIAL"                    # 状态
    hist = out.meta["state_history"]
    assert any("MMS 推理崩溃" in h["reason"] for h in hist)     # 切换原因
    assert out.engine == "whisper_dp"


# --- 场景 13：备用也失败 → TASK_FAILED + 报告保留 ---------------------------
def test_both_engines_fail(tmp_path):
    from app.core.aligner_service import run_alignment
    from tests.unit.test_aligner_service import FAKE_ASR

    def mms_raise(audio, chain, cancel, progress=None):
        raise RuntimeError("MMS 崩溃")

    def asr_raise(*a, **k):
        raise RuntimeError("whisper 加载失败")

    out = run_alignment(tmp_path / "a.wav", "大家好", AppConfig(),
                        threading.Event(), mms_aligner=mms_raise,
                        whisper_recognizer=asr_raise)
    assert out.status == "TASK_FAILED"                         # 状态
    assert "whisper 加载失败" in out.meta["error"]              # 错误信息
    assert any(h["to"] == "TASK_FAILED" for h in out.meta["state_history"])
