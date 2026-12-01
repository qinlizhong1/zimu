# -*- coding: utf-8 -*-
"""Task 3：v2 子进程编排（fake subprocess，不真跑 v2）。"""
import subprocess
import threading
from pathlib import Path

import pytest

from app.core.workflow.v2_runner import (WorkflowCancelled, WorkflowError,
                                         run_step1, run_step2, v2_python)


def test_v2_python_missing_env_raises_with_guidance(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", str(tmp_path / "nope.bin"))
    with pytest.raises(WorkflowError) as ei:
        v2_python()
    assert "TRANSFER_VENV_PYTHON" in str(ei.value) or "v2" in str(ei.value)
    assert "指引" in str(ei.value) or "install" in str(ei.value).lower()


def test_v2_python_default_path(monkeypatch):
    monkeypatch.delenv("TRANSFER_VENV_PYTHON", raising=False)
    p = v2_python()
    assert p.endswith((".venv/bin/python", ".venv/bin/python3"))


class FakePopen:
    """记录命令行与终止调用；按脚本返回码。"""
    instances = []

    def __init__(self, cmd, stdout=None, stderr=None, text=False, cwd=None,
                 **kw):
        self.cmd = cmd
        self.cwd = cwd
        self.stdout = stdout
        self.stderr = stderr
        self.terminated = False
        self._rc = 0
        FakePopen.instances.append(self)

    def set_returncode(self, rc):
        self._rc = rc

    def poll(self):
        return self._rc if self.terminated or getattr(self, "_eof", True) else None

    def wait(self, timeout=None):
        self._waited = 1
        self.returncode = self._rc
        return self._rc

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.terminated = True

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return True


class _Pipe:
    def __init__(self, lines=()):
        self._lines = list(lines)

    def __iter__(self):
        return iter(self._lines)


def test_run_step1_command_shape(tmp_path, monkeypatch):
    captured = {}

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        captured["cwd"] = kw.get("cwd")
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["Step 1/6: ..."])
        proc.stderr = _Pipe([])
        proc.wait = lambda: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    # step1 完成后找 output/ 下 *_zh.mp4
    task = tmp_path / "t"
    (task / "output").mkdir(parents=True)
    (task / "output" / "demo_zh.mp4").write_bytes(b"mp4")
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")

    out = run_step1("https://youtu.be/x", task)
    cmd = " ".join(captured["cmd"])
    assert "-m video_translator.app.main" in cmd
    assert "--subtitle-mode none" in cmd
    assert "https://youtu.be/x" in cmd
    assert str(task) in cmd
    assert captured["cwd"].endswith("SmartSubtitleSync/video_translator")
    assert out.name == "demo_zh.mp4"


def test_run_step2_compose_only_cwd_is_task_dir(tmp_path, monkeypatch):
    captured = {}

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        captured["cwd"] = kw.get("cwd")
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda **kw: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    task = tmp_path / "t"
    (task / "downloads").mkdir(parents=True)
    (task / "downloads" / "input.mp4").write_bytes(b"mp4")
    (task / "output").mkdir(parents=True)
    (task / "output" / "demo_zh.mp4").write_bytes(b"mp4")

    out = run_step2(task)
    cmd = " ".join(captured["cmd"])
    assert "--compose-only" in cmd and "--subtitle-mode none" in cmd
    assert Path(captured["cwd"]) == task
    assert out.name == "demo_zh.mp4"


def test_nonzero_exit_raises_with_stderr_tail(tmp_path, monkeypatch):
    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda: 3
        proc.returncode = 3
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    with pytest.raises(WorkflowError) as ei:
        run_step1("https://youtu.be/x", tmp_path)
    assert "3" in str(ei.value) or "退出" in str(ei.value)


def test_cancel_terminates_process(tmp_path, monkeypatch):
    procs = []

    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["..."] * 50)  # 长输出流等取消
        proc.stderr = _Pipe([])
        proc.wait = lambda **kw: 0
        proc.returncode = 0
        proc.terminate = lambda: setattr(proc, "terminated", True)
        procs.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(WorkflowError):
        run_step1("https://youtu.be/x", tmp_path, cancel=cancel)
    assert procs and procs[0].terminated


def test_missing_zh_video_after_step1_raises(tmp_path, monkeypatch):
    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    (tmp_path / "output").mkdir(parents=True)  # 空目录：无 *_zh.mp4
    with pytest.raises(WorkflowError) as ei:
        run_step1("https://youtu.be/x", tmp_path)
    assert "_zh.mp4" in str(ei.value)


def _ok_popen(monkeypatch, captured):
    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        captured["cwd"] = kw.get("cwd")
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")


def _mk_task(tmp_path):
    task = tmp_path / "t"
    (task / "downloads").mkdir(parents=True)
    (task / "downloads" / "input.mp4").write_bytes(b"v")
    (task / "output").mkdir(parents=True)
    (task / "output" / "demo_zh.mp4").write_bytes(b"m")
    return task


def test_run_step1_forwards_workflow_params(tmp_path, monkeypatch):
    captured = {}
    _ok_popen(monkeypatch, captured)
    run_step1("https://x", _mk_task(tmp_path),
              segment_min=10, segment_max=40,
              tts_speed_up_limit=1.53, tts_engine="edge-tts")
    cmd = " ".join(captured["cmd"])
    assert "--segment-min 10" in cmd
    assert "--segment-max 40" in cmd
    assert "--tts-speed-up-limit 1.53" in cmd
    assert "--tts-engine edge-tts" in cmd


def test_run_step2_forwards_tts_params_only(tmp_path, monkeypatch):
    captured = {}
    _ok_popen(monkeypatch, captured)
    run_step2(_mk_task(tmp_path), tts_speed_up_limit=1.53,
              tts_engine="edge-tts")
    cmd = " ".join(captured["cmd"])
    assert "--tts-speed-up-limit 1.53" in cmd
    assert "--tts-engine edge-tts" in cmd
    assert "--segment-min" not in cmd  # compose-only 复用既有分段


def test_workflow_config_defaults():
    import json
    from app.utils.paths import PROJECT_ROOT
    cfg = json.loads((PROJECT_ROOT / "resources" / "default_config.json")
                     .read_text(encoding="utf-8"))
    wf = cfg["workflow"]
    assert wf["tts_speed_up_limit"] == 1.53  # 用户实测工作值
    assert wf["tts_engine"] == "edge-tts"
    assert wf["segment_min"] == 15 and wf["segment_max"] == 35


def test_run_step1_defaults_from_config(tmp_path, monkeypatch):
    captured = {}
    _ok_popen(monkeypatch, captured)
    run_step1("https://x", _mk_task(tmp_path))  # 不传 kwargs → 读配置默认
    cmd = " ".join(captured["cmd"])
    assert "--tts-speed-up-limit 1.53" in cmd
    assert "--segment-min 15" in cmd and "--segment-max 35" in cmd


def test_zero_exit_with_failure_marker_raises(tmp_path, monkeypatch):
    # v2 CLI 吞异常后 exit 0：编排层须识别失败标记行，不误判成功
    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["Video Translator v0.1.0",
                             "Downloading to: ...",
                             "Download failed: HTTP Error 403: Forbidden"])
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    with pytest.raises(WorkflowError) as ei:
        run_step1("https://x", tmp_path)
    assert "Download failed" in str(ei.value)


def test_pipeline_error_marker_raises_with_tail(tmp_path, monkeypatch):
    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["Step 5/6: TTS...",
                             "Pipeline error: DeepSeek API key missing"])
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    with pytest.raises(WorkflowError) as ei:
        run_step1("https://x", tmp_path)
    assert "DeepSeek API key missing" in str(ei.value)


def test_unsupported_url_marker_shows_real_reason(tmp_path, monkeypatch):
    # URL 不支持被 v2 打印后 exit 0：报错须是真实原因而非"缺 _zh.mp4"
    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["Video Translator v0.1.0",
                             "Error: Unsupported URL. Supported platforms: ..."])
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    (tmp_path / "output").mkdir(parents=True)
    with pytest.raises(WorkflowError) as ei:
        run_step1("https://x", tmp_path)
    assert "Unsupported URL" in str(ei.value)  # 真实原因可见
    assert "_zh.mp4" not in str(ei.value)  # 不再误指"需先完成步骤②"


def test_on_line_callback_receives_stdout(tmp_path, monkeypatch):
    got = []

    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["line-a", "line-b"])
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    task = _mk_task(tmp_path)
    run_step1("https://x", task, on_line=got.append)
    assert got == ["line-a", "line-b"]


def _patch_registry(monkeypatch, tmp_path):
    from app.core.workflow import url_registry
    p = tmp_path / "URL.numbers"
    monkeypatch.setattr(url_registry, "registry_path", lambda: p)
    return p


def test_run_step1_duplicate_url_skips_subprocess(tmp_path, monkeypatch):
    p = _patch_registry(monkeypatch, tmp_path)
    p.write_text("https://x.com/v\n", encoding="utf-8")
    spawned = []

    def fake_popen(cmd, **kw):
        spawned.append(cmd)
        raise AssertionError("重复 URL 不应调起子进程")

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    with pytest.raises(WorkflowError) as ei:
        run_step1("https://x.com/v&t=5", tmp_path)
    assert "URL.numbers" in str(ei.value) or "已处理" in str(ei.value)
    assert "https://x.com/v" in str(ei.value)
    assert not spawned


def test_run_step1_new_url_recorded_after_success(tmp_path, monkeypatch):
    p = _patch_registry(monkeypatch, tmp_path)
    captured = {}

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    task = _mk_task(tmp_path)
    run_step1("https://x.com/v\\&t=30", task)
    assert "https://x.com/v" in p.read_text(encoding="utf-8")  # 成功后规范化入册


def test_run_step1_failure_not_recorded(tmp_path, monkeypatch):
    p = _patch_registry(monkeypatch, tmp_path)

    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["Pipeline error: boom"])
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    with pytest.raises(WorkflowError):
        run_step1("https://x.com/fail", tmp_path)
    assert not p.exists()  # 记录时机 B：失败不入册


def test_run_step1_local_file_not_registered(tmp_path, monkeypatch):
    p = _patch_registry(monkeypatch, tmp_path)
    captured = {}

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    task = _mk_task(tmp_path)
    run_step1("/tmp/local.mp4", task)
    assert not p.exists()  # 本地文件不入 URL 注册表


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch, tmp_path):
    """所有 runner 测试的 URL 注册表都指向临时文件，绝不碰真实清单。"""
    from app.core.workflow import url_registry
    monkeypatch.setattr(url_registry, "registry_path",
                        lambda: tmp_path / "URL.done.txt")


def test_run_step2_clears_tts_cache(tmp_path, monkeypatch):
    # 全量重录策略：②前清空 tts 缓存，消除复用分支的 0.00 记账瑕疵
    captured = {}
    _ok_popen(monkeypatch, captured)
    task = _mk_task(tmp_path)
    tts = task / "tts"
    tts.mkdir()
    (tts / "edge_tts_0.mp3").write_bytes(b"a")
    (tts / "edge_tts_1.mp3").write_bytes(b"b")
    run_step2(task)
    assert not tts.exists()          # 子进程启动前已删除
    assert "compose-only" in " ".join(captured["cmd"])  # 子进程照常执行


def test_run_step2_without_tts_dir_ok(tmp_path, monkeypatch):
    captured = {}
    _ok_popen(monkeypatch, captured)
    task = _mk_task(tmp_path)        # 无 tts 目录
    out = run_step2(task)
    assert out.name == "demo_zh.mp4"  # 不报错，流程照常


class _OneShotPipe:
    """模拟真实管道：内容只能被迭代消费一次。"""

    def __init__(self, lines=()):
        self._it = iter(lines)

    def __iter__(self):
        return self._it


def test_stderr_drained_during_run_and_surfaced_on_failure(tmp_path, monkeypatch):
    # stderr 若不被持续排水，v2 写满管道缓冲（约 64KB）会假死；
    # 失败信息必须带上排水线程收到的 stderr 尾部
    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["Pipeline error: boom"])
        proc.stderr = _OneShotPipe(["warn-a\n", "boom-stderr\n"])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    with pytest.raises(WorkflowError) as ei:
        run_step1("https://x", tmp_path)
    assert "boom-stderr" in str(ei.value)


def test_cancel_kills_process_group(tmp_path, monkeypatch):
    # 取消必须整组终止（v2 的 ffmpeg 孙进程同组），不能只杀 v2 python
    import signal as _signal
    killed = []

    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.pid = 4242  # start_new_session 后 pgid == pid
        proc.stdout = _Pipe(["..."] * 50)
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr("os.killpg", lambda pgid, sig: killed.append((pgid, sig)))
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(WorkflowCancelled):
        run_step1("https://x", tmp_path, cancel=cancel)
    assert killed and killed[0][0] == 4242
    assert killed[0][1] == _signal.SIGTERM
    assert issubclass(WorkflowCancelled, WorkflowError)  # 旧 except 兼容


def test_v2_subprocess_env_unbuffered(tmp_path, monkeypatch):
    """stdout 走 PIPE 是块缓冲：不注 PYTHONUNBUFFERED，进度行积压到退出才到。"""
    captured = {}

    def fake_popen(cmd, **kw):
        captured.update(kw)
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    run_step1("https://x", _mk_task(tmp_path))
    assert captured.get("env", {}).get("PYTHONUNBUFFERED") == "1"


def test_stderr_markers_drive_progress(tmp_path, monkeypatch):
    """Step/TTS 阶段标记实际走 loguru→stderr：stderr 行必须进 tracker。"""
    seen = []

    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _OneShotPipe(
            ["2026-11-29 07:00:00 | INFO | x:synthesize:1 - Step 2/6: Transcribing...\n"])
        proc.wait = lambda **k: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    run_step1("https://x", _mk_task(tmp_path), progress=seen.append)
    assert pytest.approx(1 / 6) in seen


def test_run_step1_review_off_passes_no_review_flag(tmp_path, monkeypatch):
    captured = {}
    _ok_popen(monkeypatch, captured)
    run_step1("https://x", _mk_task(tmp_path), deepseek_review=False)
    assert "--no-review" in " ".join(captured["cmd"])


def test_run_step1_review_on_omits_flag(tmp_path, monkeypatch):
    captured = {}
    _ok_popen(monkeypatch, captured)
    run_step1("https://x", _mk_task(tmp_path), deepseek_review=True)
    assert "--no-review" not in " ".join(captured["cmd"])
