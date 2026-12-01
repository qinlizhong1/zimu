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
    assert "translateCard" in names and "toolsCard" in names
    assert win.btn_step1.text().startswith("①")
    assert win.btn_step2.text().startswith("②")
    assert win.btn_step3.text().startswith("③")
    assert win.btn_polyphone.text() == "多音字配置（发音纠正）"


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
    assert "out.mp4" in win.log_view.toPlainText()  # 产物在日志
    assert "①" in win.result_label.text()           # 状态区自动刷新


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


def test_summary_button_missing_taskdir_shows_warning(qapp, tmp_path, monkeypatch):
    win = make_window(tmp_path)
    win.taskdir_edit.setText("")
    calls = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: calls.append(a) or 0))
    win._open_summary()
    assert calls  # 缺任务目录弹提示


def test_summary_button_missing_file_shows_warning(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    win = make_window(tmp_path)  # 任务目录存在但无 output/汇总.txt

    def no_spawn(cmd, **kw):
        raise AssertionError("文件不存在时不应调起打开命令")

    monkeypatch.setattr(sp, "Popen", no_spawn)
    calls = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: calls.append(a) or 0))
    win._open_summary()
    assert calls and "步骤" in calls[0][2]


def test_summary_button_opens_file(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    summary = out / "汇总.txt"
    summary.write_text("段落汇总", encoding="utf-8")
    win = make_window(tmp_path)  # taskdir 指向 task
    opened = []
    monkeypatch.setattr(sp, "Popen", lambda cmd, **kw: opened.append(cmd))
    win._open_summary()
    assert opened and opened[0][-1] == str(summary)


class _FakeProc:
    def __init__(self, rc=0):
        self.returncode = rc

    def wait(self, timeout=None):
        return self.returncode


def test_polyphone_button_opens_default_yaml(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    import app.ui.workflow_window as ww
    expected = (Path(ww.__file__).resolve().parents[2]
                / "video_translator/video_translator/config/default.yaml")
    assert expected.exists()  # 仓库内真实文件
    win = make_window(tmp_path)
    opened = []
    monkeypatch.setattr(ww, "_coteditor_installed", lambda: True)
    monkeypatch.setattr(sp, "Popen",
                        lambda cmd, **kw: (opened.append(cmd), _FakeProc(0))[1])
    win._open_polyphone()
    assert len(opened) == 1
    assert opened[0][:3] == ["open", "-a", "CotEditor"]
    assert opened[0][-1] == str(expected)


def test_polyphone_button_missing_file_warns(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    win = make_window(tmp_path)

    def no_spawn(cmd, **kw):
        raise AssertionError("文件不存在时不应调起打开命令")

    monkeypatch.setattr(sp, "Popen", no_spawn)
    monkeypatch.setattr(WorkflowWindow, "_polyphone_yaml_path",
                        staticmethod(lambda: tmp_path / "nope.yaml"))
    calls = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: calls.append(a) or 0))
    win._open_polyphone()
    assert calls and "nope.yaml" in calls[0][2]  # 警告文案含实际缺失路径


def test_subtitle_button_missing_taskdir_shows_warning(qapp, tmp_path, monkeypatch):
    win = make_window(tmp_path)
    win.taskdir_edit.setText("")
    calls = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: calls.append(a) or 0))
    win._open_subtitles()
    assert calls


def test_subtitle_button_missing_file_shows_warning(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    win = make_window(tmp_path)  # 无 output/input_zh.json

    def no_spawn(cmd, **kw):
        raise AssertionError("文件不存在时不应调起打开命令")

    monkeypatch.setattr(sp, "Popen", no_spawn)
    calls = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: calls.append(a) or 0))
    win._open_subtitles()
    assert calls and "步骤①" in calls[0][2]


def test_subtitle_button_opens_with_coteditor(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    import app.ui.workflow_window as ww
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    zh = out / "input_zh.json"
    zh.write_text("[]", encoding="utf-8")
    win = make_window(tmp_path)
    opened = []
    monkeypatch.setattr(ww, "_coteditor_installed", lambda: True)
    monkeypatch.setattr(sp, "Popen",
                        lambda cmd, **kw: (opened.append(cmd), _FakeProc(0))[1])
    win._open_subtitles()
    assert len(opened) == 1
    assert opened[0][:3] == ["open", "-a", "CotEditor"]
    assert opened[0][-1] == str(zh)
    assert "CotEditor" not in win.log_view.toPlainText()  # 成功时不写回退日志


def test_subtitle_button_falls_back_when_coteditor_missing(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    import app.ui.workflow_window as ww
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    zh = out / "input_zh.json"
    zh.write_text("[]", encoding="utf-8")
    win = make_window(tmp_path)
    opened = []
    monkeypatch.setattr(ww, "_coteditor_installed", lambda: False)
    monkeypatch.setattr(sp, "Popen",
                        lambda cmd, **kw: (opened.append(cmd), _FakeProc(0))[1])
    win._open_subtitles()
    assert len(opened) == 1                       # 未安装 → 直接默认应用
    assert opened[0] == ["open", str(zh)]
    assert "默认应用" in win.log_view.toPlainText()


def test_editor_button_removed(qapp, tmp_path):
    # 「打开译文编辑器」按钮已按需求移除
    win = make_window(tmp_path)
    assert not hasattr(win, "btn_editor")
    assert not hasattr(win, "_open_editor")
    assert win.btn_summary.text() == "汇总.txt"
    assert win.btn_subtitle.text() == "视频字幕"


def test_align_button_removed(qapp, tmp_path):
    # 讲稿对齐入口已按 2026-11-24 设计移除（MainWindow 代码保留）
    win = make_window(tmp_path)
    assert not hasattr(win, "btn_align")
    assert not hasattr(win, "_open_align")
    assert not hasattr(win, "_align_win")


def test_clear_button_refreshes_status(qapp, tmp_path):
    from PySide6.QtWidgets import QPushButton
    win = make_window(tmp_path)
    assert hasattr(win, "btn_clear")
    win._log("旧日志行一")
    win._log("旧日志行二")
    win._clear_and_refresh()
    assert win.log_view.toPlainText() == ""      # 清屏
    text = win.result_label.text()
    assert "①" in text and "②" in text and "③" in text  # 状态三行
    assert "未开始" in text                       # 空任务目录的真实状态


def test_clear_button_status_detects_step1(tmp_path, qapp):
    import json
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    (out / "input_zh.mp4").write_bytes(b"v")
    (out / "input_zh.json").write_text(json.dumps([
        {"index": 1, "start": 0.0, "end": 9.0, "text": "en",
         "translation": "你好"}], ensure_ascii=False), encoding="utf-8")
    (out / "input_original.json").write_text('{"0": "你好"}', encoding="utf-8")
    win = make_window(tmp_path)  # taskdir 指向 task
    win._clear_and_refresh()
    text = win.result_label.text()
    assert "input_zh.mp4" in text and "已同步" in text


def _last_block_color(win):
    frag = win.log_view.document().lastBlock().begin().fragment()
    return frag.charFormat().foreground().color().name()


def test_step_done_last_line_green(qapp, tmp_path):
    def ok(progress, cancel, log=None):
        return {"video": tmp_path / "out.mp4"}

    win = make_window(tmp_path, step1_fn=ok)
    win._launch_step(1)
    _wait_done(win, qapp)
    assert "out.mp4" in win.log_view.toPlainText()
    assert _last_block_color(win).upper() == "#2E7D32"  # 完成行绿色


def test_step_fail_last_line_red(qapp, tmp_path):
    def boom(progress, cancel, log=None):
        raise RuntimeError("v2 命令失败（退出码 3）")

    win = make_window(tmp_path, step1_fn=boom)
    win._launch_step(1)
    _wait_done(win, qapp)
    assert "退出码 3" in win.log_view.toPlainText()
    assert _last_block_color(win).upper() == "#C62828"  # 失败行红色


def test_duplicate_url_shows_red_line(qapp, tmp_path, monkeypatch):
    # 重复 URL：走失败路径 → 日志末行红色，子进程未起
    import subprocess as sp
    from app.core.workflow import url_registry
    p = tmp_path / "URL.numbers"
    p.write_text("https://youtu.be/demo\n", encoding="utf-8")
    monkeypatch.setattr(url_registry, "registry_path", lambda: p)

    def no_spawn(cmd, **kw):
        raise AssertionError("重复 URL 不应调起子进程")

    monkeypatch.setattr(sp, "Popen", no_spawn)
    win = WorkflowWindow()  # 不注入 fake：走真实 run_step1 的去重路径
    win.url_edit.setText("https://youtu.be/demo&t=9")
    win.taskdir_edit.setText(str(tmp_path / "task"))
    win._launch_step(1)
    _wait_done(win, qapp)
    assert "已处理过" in win.log_view.toPlainText()
    assert _last_block_color(win).upper() == "#C62828"
    assert win.btn_step1.isEnabled()


def test_worker_cancelled_is_neutral_not_failure(qapp):
    """用户取消走中性信号：不触发 failed（红字/弹窗路径）。"""
    from app.core.workflow.v2_runner import WorkflowCancelled
    from PySide6.QtCore import Qt

    def cancel_fn(progress, cancel, log=None):
        raise WorkflowCancelled("已取消")

    w = WorkflowWorker(cancel_fn)
    cancels, errors = [], []
    w.cancelled.connect(lambda: cancels.append(1), Qt.DirectConnection)
    w.failed.connect(errors.append, Qt.DirectConnection)
    w.run()
    assert cancels == [1]
    assert errors == []


def test_window_cancel_restores_buttons_without_red(qapp, tmp_path):
    def cancel_fn(progress, cancel, log=None):
        raise _WorkflowCancelled("已取消")

    win = make_window(tmp_path, step1_fn=cancel_fn)
    win._launch_step(1)
    _wait_done(win, qapp)
    assert win.btn_step1.isEnabled()
    assert "已取消" in win.log_view.toPlainText()
    assert _last_block_color(win).upper() != "#C62828"  # 不是失败红


def _import_cancelled():
    from app.core.workflow.v2_runner import WorkflowCancelled
    return WorkflowCancelled


_WorkflowCancelled = _import_cancelled()


def test_worker_operation_cancelled_is_neutral(qapp):
    """烧录等内核抛的 OperationCancelled 也归入中性取消（步骤③语义）。"""
    from app.core.errors import OperationCancelled
    from PySide6.QtCore import Qt

    def boom(progress, cancel, log=None):
        raise OperationCancelled()

    w = WorkflowWorker(boom)
    cancels, errors = [], []
    w.cancelled.connect(lambda: cancels.append(1), Qt.DirectConnection)
    w.failed.connect(errors.append, Qt.DirectConnection)
    w.run()
    assert cancels == [1]
    assert errors == []


def test_subtitle_button_opens_any_stem_zh_json(qapp, tmp_path, monkeypatch):
    """本地视频任务 stem 不是 input：按最新 *_zh.json 打开而非误报缺失。"""
    import subprocess as sp
    import app.ui.workflow_window as ww
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    zh = out / "myvideo_zh.json"
    zh.write_text("[]", encoding="utf-8")
    win = make_window(tmp_path)
    opened = []
    monkeypatch.setattr(ww, "_coteditor_installed", lambda: True)
    monkeypatch.setattr(sp, "Popen",
                        lambda cmd, **kw: (opened.append(cmd), _FakeProc(0))[1])
    win._open_subtitles()
    assert opened and opened[0][-1] == str(zh)


def test_coteditor_installed_check_no_gui_thread_wait(qapp, tmp_path, monkeypatch):
    """探测改为目录存在性判断：未安装走回退，不再 GUI 线程 wait(10)。"""
    import subprocess as sp
    import app.ui.workflow_window as ww
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    zh = out / "input_zh.json"
    zh.write_text("[]", encoding="utf-8")
    win = make_window(tmp_path)
    opened = []
    monkeypatch.setattr(ww, "_coteditor_installed", lambda: False)
    monkeypatch.setattr(sp, "Popen",
                        lambda cmd, **kw: (opened.append(cmd), _FakeProc(0))[1])
    win._open_subtitles()
    assert opened and opened[0][0] == "open" and opened[0][1] == str(zh)
    assert "CotEditor" in win.log_view.toPlainText()  # 回退有提示


def test_glossary_button_label(qapp, tmp_path):
    win = make_window(tmp_path)
    assert win.btn_glossary.text() == "术语表（翻译一致）"


def test_glossary_creates_template_then_opens(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    import app.ui.workflow_window as ww
    p = tmp_path / "glossary.yaml"
    monkeypatch.setattr(WorkflowWindow, "_glossary_path",
                        staticmethod(lambda: p))
    win = make_window(tmp_path)
    opened = []
    monkeypatch.setattr(ww, "_coteditor_installed", lambda: True)
    monkeypatch.setattr(sp, "Popen",
                        lambda cmd, **kw: (opened.append(cmd), _FakeProc(0))[1])
    win._open_glossary()
    assert p.exists()                                  # 缺文件时先落模板
    assert "术语表" in p.read_text(encoding="utf-8")
    assert opened and opened[0][-1] == str(p)


def test_glossary_existing_file_not_overwritten(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    import app.ui.workflow_window as ww
    p = tmp_path / "glossary.yaml"
    p.write_text('"custom": "自定义"\n', encoding="utf-8")
    monkeypatch.setattr(WorkflowWindow, "_glossary_path",
                        staticmethod(lambda: p))
    win = make_window(tmp_path)
    monkeypatch.setattr(ww, "_coteditor_installed", lambda: True)
    monkeypatch.setattr(sp, "Popen",
                        lambda cmd, **kw: (opened.append(cmd), _FakeProc(0))[1] if (opened := []) or True else None)
    win._open_glossary()
    assert p.read_text(encoding="utf-8") == '"custom": "自定义"\n'
