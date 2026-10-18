# -*- coding: utf-8 -*-
"""Task 20：任务流水线/目录/恢复/并发锁（fake 注入各阶段）。"""
import json
import threading
import time
from pathlib import Path

import pytest

from app.core.task_manager import OutputLocked, TaskInputs, TaskManager
from app.models.alignment import AlignmentResult
from app.models.subtitle import SubtitleCue
from app.utils.config import AppConfig


def make_inputs(tmp_path, cfg=None) -> TaskInputs:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake-video-bytes")
    script = tmp_path / "s.txt"
    script.write_text("大家好今天介绍计算机缓存。", encoding="utf-8")
    return TaskInputs(video=video, script=script, output_dir=out, cfg=cfg or AppConfig())


def make_fakes(cancel_after=None, align_delay=0.0, gate=None):
    """全链路 fake；cancel_after: 该阶段执行完后置取消事件。"""
    calls = []

    def impl(name):
        def _impl(ctx, cancel=None, progress=None):
            calls.append(name)
            if name == "probe":
                from app.core.media_probe import VideoInfo
                ctx["video_info"] = VideoInfo(10.0, 10.0, 10.0, 320, 240,
                                              10.0, 1)
            elif name == "extract":
                wav = ctx["task_dir"] / "audio.wav"
                wav.write_bytes(b"RIFF-fake")
                ctx["wav"] = wav
            elif name == "align":
                if align_delay:
                    time.sleep(align_delay)
                ctx["alignment"] = AlignmentResult(spans=[], engine="fake",
                                                   status="PRIMARY_OK")
            elif name == "segment":
                ctx["cues"] = [SubtitleCue(1, 0.0, 2.0, ["大家好"],
                                           "大家好", (0, 3), None, 0.0, False)]
                ctx["seg_issues"] = []
            elif name == "srt":
                p = ctx["output_dir"] / "v.srt"
                p.write_text("1\n00:00:00,000 --> 00:00:02,000\n大家好\n",
                             encoding="utf-8")
                ctx["srt_path"] = p
            elif name == "burn":
                p = ctx["output_dir"] / "v_subtitled.mp4"
                p.write_bytes(b"mp4-fake")
                ctx["out_video"] = p
            elif name == "verify":
                ctx["verify_issues"] = []
            if cancel_after == name and cancel is not None:
                cancel.set()
            if gate is not None and name == "align":
                gate.wait(timeout=10)
        return _impl

    order = ["probe", "extract", "align", "segment", "srt", "burn", "verify"]
    return {n: impl(n) for n in order}, calls


def test_full_pipeline_ok(tmp_path):
    inputs = make_inputs(tmp_path)
    impls, calls = make_fakes()
    mgr = TaskManager(inputs, stage_impls=impls)
    res = mgr.run()
    assert res.ok and res.stage.value == "done"
    assert calls == ["probe", "extract", "align", "segment", "srt", "burn",
                     "verify"]
    assert res.outputs["srt"].exists()
    assert res.outputs["video"].exists()
    assert res.outputs["report"].exists()
    # 任务目录 state.json 记录阶段与产物
    state = json.loads((res.outputs["task_dir"] / "state.json").read_text())
    assert state["stages_done"][-1] == "verify"


def test_cancel_after_srt_keeps_outputs_cleans_temp(tmp_path):
    inputs = make_inputs(tmp_path)
    impls, calls = make_fakes(cancel_after="srt")
    cancel = threading.Event()
    mgr = TaskManager(inputs, stage_impls=impls)
    res = mgr.run(cancel=cancel)
    assert not res.ok and res.stage.value == "cancelled"
    assert calls[-1] == "srt"  # burn/verify 未被调用
    assert "burn" not in calls and "verify" not in calls
    # 临时音频已删，srt/报告保留
    assert not any(p.name == "audio.wav" for p in res.outputs["task_dir"].iterdir())
    assert res.outputs["srt"].exists()
    assert res.outputs["report"].exists()


def test_failure_marks_failed_and_keeps_report(tmp_path):
    inputs = make_inputs(tmp_path)
    impls, calls = make_fakes()

    def boom(ctx, cancel=None, progress=None):
        calls.append("align")
        raise RuntimeError("对齐引擎崩溃")

    impls["align"] = boom
    res = TaskManager(inputs, stage_impls=impls).run()
    assert not res.ok and res.stage.value == "failed"
    assert "崩溃" in res.message
    assert res.outputs["report"].exists()


def test_resume_skips_completed_stages(tmp_path):
    inputs = make_inputs(tmp_path)
    impls1, _ = make_fakes(cancel_after="srt")
    cancel = threading.Event()
    res1 = TaskManager(inputs, stage_impls=impls1).run(cancel=cancel)
    assert res1.stage.value == "cancelled"

    impls2, calls2 = make_fakes()
    res2 = TaskManager(inputs, stage_impls=impls2).run()
    assert res2.ok
    # 已完成阶段（probe/extract/align/segment/srt）跳过，仅 burn/verify 重跑
    assert calls2 == ["burn", "verify"]


def test_hash_mismatch_reruns_all(tmp_path):
    inputs = make_inputs(tmp_path)
    impls1, _ = make_fakes(cancel_after="srt")
    cancel = threading.Event()
    TaskManager(inputs, stage_impls=impls1).run(cancel=cancel)

    inputs.script.write_text("完全不同的讲稿内容，哈希必变。", encoding="utf-8")
    impls2, calls2 = make_fakes()
    res = TaskManager(inputs, stage_impls=impls2).run()
    assert res.ok
    assert calls2 == ["probe", "extract", "align", "segment", "srt", "burn",
                      "verify"]


def test_concurrent_same_output_locked(tmp_path):
    inputs = make_inputs(tmp_path)
    gate = threading.Event()
    slow_impls, _ = make_fakes(align_delay=0.0, gate=gate)
    # slow align 等待 gate，占住输出锁
    results = {}

    def run_first():
        results["first"] = TaskManager(inputs, stage_impls=slow_impls).run()

    t = threading.Thread(target=run_first)
    t.start()
    time.sleep(0.3)  # 等第一个 manager 拿到锁
    impls2, _ = make_fakes()
    with pytest.raises(OutputLocked):
        TaskManager(inputs, stage_impls=impls2).run()
    gate.set()
    t.join(timeout=10)
    assert results["first"].ok
