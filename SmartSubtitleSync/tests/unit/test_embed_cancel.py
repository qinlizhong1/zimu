# -*- coding: utf-8 -*-
"""步骤③取消语义：对齐阶段取消不得被吞成回退；烧录后取消跳过发布物料。"""
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.errors import OperationCancelled
from app.core.timeline_validator import Issue
from app.core.workflow import embed as embed_module
from app.core.workflow.dub_alignment import FALLBACK_ENGINE  # noqa: F401
from app.core.workflow.v2_runner import WorkflowCancelled


def _mk_task(tmp_path):
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    (out / "demo_zh.mp4").write_bytes(b"v")
    (out / "demo_zh.json").write_text(json.dumps([
        {"index": 1, "start": 0.0, "end": 2.0, "text": "hi",
         "translation": "你好"}]), encoding="utf-8")
    return task


def _cfg(use_align=True, use_publish=False):
    return SimpleNamespace(
        workflow={"embed_forced_alignment": use_align,
                  "publish_materials": use_publish},
        segment={}, burn={}, output={},
        quality_thresholds=SimpleNamespace(calibration={}))


def _fake_probe(monkeypatch):
    monkeypatch.setattr(embed_module, "probe", lambda v: SimpleNamespace(
        container_duration=10.0, audio_duration=10.0, video_duration=10.0,
        width=100, height=100, fps=30.0, audio_streams=1))


class _CancelProvider:
    """对齐到一半被取消的 SpanProvider 替身。"""

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def set_total(self, n):
        pass

    meta = []

    def __call__(self, win):
        raise OperationCancelled()


def test_cancel_during_alignment_propagates(tmp_path, monkeypatch):
    task = _mk_task(tmp_path)
    monkeypatch.setattr(embed_module, "load_config",
                        lambda: _cfg(use_align=True))
    import app.core.workflow.dub_alignment as da
    monkeypatch.setattr(da, "SpanProvider", _CancelProvider)
    _fake_probe(monkeypatch)
    called = {"burn": 0}

    def fake_burn(video, srt, out, style, crf=20, progress=None, cancel=None):
        called["burn"] += 1
        return Path(out)

    monkeypatch.setattr(embed_module, "burn", fake_burn)

    with pytest.raises(WorkflowCancelled):
        embed_module.run_embed(task)
    assert called["burn"] == 0  # 取消后不得继续烧录


def test_cancel_after_burn_skips_publish(tmp_path, monkeypatch):
    task = _mk_task(tmp_path)
    monkeypatch.setattr(embed_module, "load_config",
                        lambda: _cfg(use_align=False, use_publish=True))
    _fake_probe(monkeypatch)
    cancel = threading.Event()

    def fake_burn(video, srt, out, style, crf=20, progress=None, cancel=None):
        cancel.set()  # 烧录结束时用户取消
        return Path(out)

    monkeypatch.setattr(embed_module, "burn", fake_burn)
    monkeypatch.setattr(embed_module, "verify_output", lambda out, info: [])
    import app.core.workflow.title_summary as tsm

    def no_generate(*a, **k):
        raise AssertionError("取消后不应生成发布物料")

    monkeypatch.setattr(tsm, "generate_publish_materials", no_generate)

    result = embed_module.run_embed(task, cancel=cancel)
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert any("已取消" in n for n in report["publish"]["notes"])


def test_verify_warnings_recorded_in_report(tmp_path, monkeypatch):
    task = _mk_task(tmp_path)
    monkeypatch.setattr(embed_module, "load_config",
                        lambda: _cfg(use_align=False, use_publish=False))
    _fake_probe(monkeypatch)
    monkeypatch.setattr(embed_module, "burn",
                        lambda v, s, o, st, crf=20, progress=None, cancel=None:
                        Path(o))
    monkeypatch.setattr(
        embed_module, "verify_output", lambda out, info: [
            Issue("AV_DURATION_DIFF", "warning", None, "差 2s（片尾黑屏）"),
            Issue("DURATION_MISMATCH", "error", None, "差 9s"),
        ])

    result = embed_module.run_embed(task)
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["status"] == "verify_failed"  # error 语义不变
    assert len(report["verify_errors"]) == 1
    assert len(report["verify_warnings"]) == 1  # warning 不再静默丢弃
