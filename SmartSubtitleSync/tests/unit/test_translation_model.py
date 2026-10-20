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
         "translation": "你好", "tts_duration": 1.9, "tts_adjusted": 2.0},
        {"index": 2, "start": 2.2, "end": 4.0, "text": "cache",
         "translation": "缓存", "tts_duration": 1.7, "tts_adjusted": 1.8},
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


def test_save_writes_list_format_back_to_metadata(tmp_path):
    # v2 compose-only 期望 input_zh.json 是分段列表（=元数据文件本身）：
    # 保存=写回加载的 _zh.json，仅更新 translation，其余字段原样保留
    task = make_task(tmp_path)
    m = TranslationModel(task)
    m.edit(2, "高速缓存")
    path = m.save()
    assert path == task / "output" / "demo_zh.json"  # 写回加载的元数据文件
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list) and len(data) == 2
    row2 = data[1]
    assert row2["index"] == 2 and row2["start"] == 2.2 and row2["end"] == 4.0
    assert row2["text"] == "cache"
    assert row2["translation"] == "高速缓存"
    assert row2["tts_duration"] == 1.7  # 其他字段不丢
    assert data[0]["translation"] == "你好"  # 未改段不动


def test_save_reload_roundtrip(tmp_path):
    task = make_task(tmp_path)
    m1 = TranslationModel(task)
    m1.edit(1, "改动后的第一段")
    m1.save()
    m2 = TranslationModel(task)  # 重新加载，编辑结果可见
    assert m2.segments[0].translation == "改动后的第一段"
    assert m2.segments[0].t0 == 0.0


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
