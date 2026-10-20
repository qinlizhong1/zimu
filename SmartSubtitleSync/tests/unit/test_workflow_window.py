# -*- coding: utf-8 -*-
"""Task 6：工作台主窗（offscreen，fake 步骤函数注入）。"""
import os
import threading
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QFrame, QMessageBox  # noqa: E402

from app.ui.workflow_window import WorkflowWorker, WorkflowWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_modal(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: 0))
    monkeypatch.setattr(QMessageBox, "information",
                        staticmethod(lambda *a, **k: 0))


def make_window(tmp_path, **fns):
    win = WorkflowWindow(**fns)
    win.url_edit.setText("https://youtu.be/demo")
    win.taskdir_edit.setText(str(tmp_path / "task"))
    return win


def _wait_done(win, qapp, timeout=5000):
    win.worker.wait(timeout)
    qapp.processEvents()  # 投递跨线程排队信号


def test_window_two_entry_cards(qapp, tmp_path):
    win = make_window(tmp_path)
    names = [w.objectName() for w in win.findChildren(QFrame)]
    assert "translateCard" in names and "alignCard" in names
    assert win.btn_step1.text().startswith("①")
    assert win.btn_step2.text().startswith("②")
    assert win.btn_step3.text().startswith("③")


def test_worker_forwards_progress_and_result(qapp):
    def fake(progress, cancel, log=None):
        progress(0.4)
        progress(1.0)
        return {"video": Path("/tmp/x.mp4")}

    w = WorkflowWorker(fake)
    seen_p, results = [], []
    w.progress.connect(seen_p.append, __import__("PySide6.QtCore",
                                                 fromlist=["Qt"]).Qt.DirectConnection)
    w.finished_ok.connect(results.append, __import__("PySide6.QtCore",
                                                      fromlist=["Qt"]).Qt.DirectConnection)
    w.run()  # 同步执行逻辑
    assert seen_p == [0.4, 1.0]
    assert results and results[0]["video"] == Path("/tmp/x.mp4")


def test_worker_error_signal(qapp):
    def boom(progress, cancel, log=None):
        raise RuntimeError("venv 缺失，请设置 TRANSFER_VENV_PYTHON")

    w = WorkflowWorker(boom)
    errors = []
    from PySide6.QtCore import Qt
    w.failed.connect(errors.append, Qt.DirectConnection)
    w.run()
    assert errors and "TRANSFER_VENV_PYTHON" in errors[0]


def test_step1_button_runs_injected_fn(qapp, tmp_path):
    calls = {}

    def fake_step1(progress, cancel, log=None):
        calls["ran"] = True
        progress(1.0)
        return {"video": tmp_path / "out.mp4"}

    win = make_window(tmp_path, step1_fn=fake_step1)
    win._launch_step(1)
    _wait_done(win, qapp)
    assert calls.get("ran") is True
    assert win.result_label.text().endswith("out.mp4")


def test_step_error_shows_in_log(qapp, tmp_path):
    def boom(progress, cancel, log=None):
        raise RuntimeError("v2 命令失败（退出码 3）")

    win = make_window(tmp_path, step1_fn=boom)
    win._launch_step(1)
    _wait_done(win, qapp)
    assert "退出码 3" in win.log_view.toPlainText()
    assert win.btn_step1.isEnabled()  # 失败后按钮恢复


def test_running_disables_buttons(qapp, tmp_path):
    started = threading.Event()

    def slow(progress, cancel, log=None):
        started.set()
        cancel.wait(timeout=5)
        return {}

    win = make_window(tmp_path, step1_fn=slow)
    win._launch_step(1)
    assert started.wait(timeout=3000)
    assert not win.btn_step1.isEnabled()
    assert not win.btn_step2.isEnabled()
    assert not win.btn_step3.isEnabled()
    win.cancel()
    _wait_done(win, qapp)
    assert win.btn_step1.isEnabled()


def test_open_editor_missing_json_shows_warning(qapp, tmp_path, monkeypatch):
    # 步骤①未完成：编辑器打开应弹提示而非槽内静默异常
    from PySide6.QtWidgets import QMessageBox
    calls = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: calls.append(a) or 0))
    win = make_window(tmp_path)  # 任务目录无 output/*_zh.json
    win._open_editor()
    assert calls  # 弹了提示
