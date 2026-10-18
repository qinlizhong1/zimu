# -*- coding: utf-8 -*-
"""Task 21：PipelineWorker 状态转发（offscreen，直接同步执行逻辑部分）。"""
import os
import threading

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from app.core.task_manager import TaskInputs  # noqa: E402
from app.models.task import Stage, TaskResult  # noqa: E402
from app.ui.worker import PipelineWorker  # noqa: E402
from app.utils.config import AppConfig  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def make_inputs(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    script = tmp_path / "s.txt"
    script.write_text("内容", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    return TaskInputs(video=video, script=script, output_dir=out,
                      cfg=AppConfig())


class FakeMgr:
    def __init__(self, inputs):
        self.cancel = None

    def run(self, progress=None, cancel=None):
        self.cancel = cancel
        if cancel is not None and cancel.is_set():
            return TaskResult(ok=False, stage=Stage.CANCELLED, message="用户取消")
        for frac in (0.05, 0.34, 0.67, 1.0):
            progress(frac)
        return TaskResult(ok=True, stage=Stage.DONE, message="完成",
                          outputs={})


def test_worker_forwards_progress_stage_result(tmp_path, qapp):
    worker = PipelineWorker(make_inputs(tmp_path), manager_factory=FakeMgr)
    seen_p, seen_s, results = [], [], []
    worker.progress.connect(seen_p.append)
    worker.stage_changed.connect(seen_s.append)
    worker.finished.connect(results.append)
    worker.run()  # 同步执行逻辑（不启线程）
    assert seen_p == [0.05, 0.34, 0.67, 1.0]
    assert seen_s and seen_s[0] == "probe"
    assert results and results[0].ok


def test_worker_cancel_yields_failed_signal(tmp_path, qapp):
    worker = PipelineWorker(make_inputs(tmp_path), manager_factory=FakeMgr)
    errors = []
    worker.failed.connect(errors.append)
    worker.cancel()
    worker.run()
    assert errors and "cancelled" in errors[0]


def test_worker_exception_yields_failed(tmp_path, qapp):
    class Boom:
        def __init__(self, inputs): ...
        def run(self, progress=None, cancel=None):
            raise RuntimeError("管线爆炸")

    worker = PipelineWorker(make_inputs(tmp_path), manager_factory=Boom)
    errors = []
    worker.failed.connect(errors.append)
    worker.run()
    assert errors and "管线爆炸" in errors[0]
