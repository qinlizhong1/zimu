# -*- coding: utf-8 -*-
"""Task 7：译文编辑模型（纯逻辑）+ 对话框构造。"""
import json
import os

import pytest

from app.ui.translation_editor import TranslationModel

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def make_task(tmp_path, rows=None):
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    (out / "demo_zh.json").write_text(json.dumps(rows or [
        {"index": 1, "start": 0.0, "end": 2.0, "text": "hello",
         "translation": "你好"},
        {"index": 2, "start": 2.2, "end": 4.0, "text": "cache",
         "translation": "缓存"},
    ], ensure_ascii=False), encoding="utf-8")
    return task


def test_load_and_segments(tmp_path):
    m = TranslationModel(make_task(tmp_path))
    assert len(m.segments) == 2
    assert m.segments[0].translation == "你好"
    assert m.segments[1].text == "cache"


def test_edit_marks_modified(tmp_path):
    m = TranslationModel(make_task(tmp_path))
    m.edit(2, "高速缓存")
    assert m.segments[1].translation == "高速缓存"
    assert m.segments[1].modified
    assert not m.segments[0].modified


def test_save_writes_compose_format_zero_based(tmp_path):
    task = make_task(tmp_path)
    m = TranslationModel(task)
    m.edit(2, "高速缓存")
    path = m.save()
    data = json.loads(path.read_text(encoding="utf-8"))
    # v2 compose 格式：键为 0 基段 index（_zh.json 的 index 是 +1 后的）
    assert data == {"0": "你好", "1": "高速缓存"}
    assert path == task / "output" / "input_zh.json"


def test_corrupted_zh_json_raises_readable(tmp_path):
    task = make_task(tmp_path)
    (task / "output" / "demo_zh.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError) as ei:
        TranslationModel(task)
    assert "_zh.json" in str(ei.value)


def test_dialog_constructs_with_rows(tmp_path):
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from app.ui.translation_editor import get_dialog_class
    D = get_dialog_class()
    dlg = D(TranslationModel(make_task(tmp_path)))
    assert dlg.table.rowCount() == 2
    assert dlg.table.item(0, 2).text() == "你好"  # 译文列
