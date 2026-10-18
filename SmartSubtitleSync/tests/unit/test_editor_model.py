# -*- coding: utf-8 -*-
"""Task 22：字幕编辑模型（纯逻辑，无 Qt）。"""
import pytest

from app.core.subtitle_writer import parse_srt
from app.models.subtitle import SubtitleCue
from app.ui.subtitle_editor import EditorModel


def cue(i, start, end, text=None):
    t = text or f"内容{i}"
    return SubtitleCue(index=i, start=start, end=end, lines=[t],
                       original_text=t, source_span=(0, len(t)), quality=None,
                       estimated_ratio=0.0, needs_review=False)


def test_edit_text_creates_record_and_keeps_original():
    m = EditorModel([cue(1, 0, 1), cue(2, 1.2, 2)], 10.0)
    rec = m.edit_text(2, "人工修正后的文本")
    assert rec.cue_id == 2 and rec.kind == "text"
    assert rec.before == "内容2" and rec.after == "人工修正后的文本"
    assert rec.at  # ISO 时间戳
    assert m.cues[1].edited_by_user is True
    assert m.cues[1].original_text == "内容2"  # 原稿切片不变
    assert m.cues[1].lines == ["人工修正后的文本"]


def test_edit_time_returns_validation_issues():
    m = EditorModel([cue(1, 0, 1), cue(2, 1.2, 2)], 10.0)
    rec, issues = m.edit_time(2, 0.5, 0.9)  # 改成与 cue1 倒序重叠
    assert rec.kind == "time"
    codes = {i.code for i in issues}
    assert "REVERSED_ORDER" in codes or "ILLEGAL_OVERLAP" in codes


def test_delete_reindexes_and_records():
    m = EditorModel([cue(1, 0, 1), cue(2, 1.2, 2), cue(3, 2.2, 3)], 10.0)
    rec = m.delete(2)
    assert rec.kind == "delete"
    assert [c.index for c in m.cues] == [1, 2]
    # 删除后时间仍单调无冲突
    assert m.validate_issues() == [] or all(
        i.code not in ("REVERSED_ORDER", "ILLEGAL_OVERLAP")
        for i in m.validate_issues())


def test_move_then_reindex_continuous():
    m = EditorModel([cue(1, 0, 1), cue(2, 1.2, 2), cue(3, 2.2, 3)], 10.0)
    m.move_up(3)  # 第三条上移一位
    assert [c.original_text for c in m.cues] == ["内容1", "内容3", "内容2"]
    assert [c.index for c in m.cues] == [1, 2, 3]
    m.move_down(1)  # 第一条下移一位
    assert [c.original_text for c in m.cues] == ["内容3", "内容1", "内容2"]
    assert [c.index for c in m.cues] == [1, 2, 3]
    assert m.move_up(1) is None  # 已在顶部
    assert m.move_down(3) is None  # 已在底部


def test_export_uses_in_memory_data(tmp_path):
    m = EditorModel([cue(1, 0, 1), cue(2, 1.2, 2)], 10.0)
    m.edit_text(2, "内存中的新文本")
    out = tmp_path / "re.srt"
    issues = m.export_srt(out)
    back = parse_srt(out)
    assert back[1].lines == ["内存中的新文本"]  # 导出来自内存，非磁盘旧 SRT
    assert m.cues[1].edited_by_user


def test_history_accumulates():
    m = EditorModel([cue(1, 0, 1)], 10.0)
    m.edit_text(1, "a")
    m.edit_text(1, "b")
    m.move_down(1)  # 单条 move 无效果但不动历史
    assert [r.after for r in m.history if r.kind == "text"] == ["a", "b"]
