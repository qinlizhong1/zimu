# -*- coding: utf-8 -*-
"""Task 4：配音窗口 → 切分桥接（纯单测）。"""
import json

import pytest

from app.core.subtitle_segmenter import SegmentConfig
from app.core.workflow.v2_runner import WorkflowError
from app.core.workflow.window_bridge import (WindowSegment,
                                             cues_from_windows,
                                             load_window_segments)


def write_zh_json(tmp_path, rows):
    p = tmp_path / "demo_zh.json"
    p.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return p


def rows_basic():
    return [
        {"index": 1, "start": 0.0, "end": 2.0, "text": "hello",
         "translation": "大家好，缓存是高速数据存储层。", "tts_duration": 1.9},
        {"index": 2, "start": 2.2, "end": 4.0, "text": "world",
         "translation": "", "tts_duration": 0.0},  # 空译文段（RF#2）
        {"index": 3, "start": 4.2, "end": 9.5, "text": "long",
         "translation": "这一段译文超过三十六个字符因此会在段内被二次切分成多条字幕以符合每行长度约束要求。"
                        "补充说明也要足够长才能触发切分边界条件检查。",
         "tts_duration": 5.2},
    ]


def test_load_window_segments(tmp_path):
    segs = load_window_segments(write_zh_json(tmp_path, rows_basic()))
    assert len(segs) == 3
    assert segs[0] == WindowSegment(index=1, t0=0.0, t1=2.0,
                                    text="大家好，缓存是高速数据存储层。")


def test_load_rejects_reversed_windows(tmp_path):
    rows = rows_basic()
    rows[1]["start"] = 1.0  # 与段1重叠/倒序
    with pytest.raises(WorkflowError) as ei:
        load_window_segments(write_zh_json(tmp_path, rows))
    assert "倒序" in str(ei.value) or "重叠" in str(ei.value)


def test_cues_skip_empty_translation_with_issue():
    segs = [WindowSegment(1, 0.0, 2.0, "有译文"),
            WindowSegment(2, 2.2, 4.0, "")]
    cues, issues = cues_from_windows(segs, 10.0, SegmentConfig())
    assert cues and all("有译文" in c.original_text for c in cues)
    assert any("2" in i.message for i in issues)  # 提及段 index


def test_cues_long_segment_split_within_window():
    long_text = ("这一段译文超过三十六个字符因此会在段内被二次切分成多条字幕"
                 "以符合每行长度约束要求。补充说明也要足够长才能触发切分。")
    segs = [WindowSegment(1, 1.0, 9.0, long_text)]
    cues, _ = cues_from_windows(segs, 12.0, SegmentConfig())
    assert len(cues) >= 2  # 66 字 > 36 → 段内二次切分
    # 全部 cue 时间落在窗口 [1.0, 9.0] 内（段边界=硬边界）
    assert all(1.0 <= c.start < c.end <= 9.0 for c in cues)
    ts = [c.start for c in cues]
    assert ts == sorted(ts)


def test_cues_monotonic_and_cover_translations():
    segs = [WindowSegment(1, 0.0, 2.0, "第一段译文内容。"),
            WindowSegment(2, 2.2, 4.0, "第二段。"),
            WindowSegment(3, 4.2, 6.0, "第三段结尾。")]
    cues, _ = cues_from_windows(segs, 8.0, SegmentConfig())
    ts = [c.start for c in cues]
    assert ts == sorted(ts)
    joined = "".join(c.original_text for c in cues)
    for text in ("第一段译文内容。", "第二段。", "第三段结尾。"):
        assert text in joined  # 译文原样进入字幕（原文切片）
    # 段间时间天然不重叠：前段 end ≤ 后段 start
    for a, b in zip(cues, cues[1:]):
        assert a.end <= b.start + 1e-9


def test_cues_clamp_window_end_to_media_duration():
    # v2 窗口源自原视频 ASR，合成后配音成片可能短几十毫秒——窗口结束
    # 必须夹到媒体时长（spec §10：自动修复须记录前后值）
    segs = [WindowSegment(1, 0.0, 2.0, "正常段。"),
            WindowSegment(2, 40.0, 51.670, "末段越界。")]
    cues, issues = cues_from_windows(segs, 51.614, SegmentConfig())
    assert cues[-1].end == pytest.approx(51.614)   # 夹到媒体时长
    assert cues[-1].end > cues[-1].start           # 仍有效
    clamps = [i for i in issues if i.code == "WINDOW_END_CLAMPED"]
    assert clamps and "51.670" in clamps[0].message and "51.614" in clamps[0].message


def test_window_fully_outside_media_skipped():
    segs = [WindowSegment(1, 0.0, 2.0, "有效段。"),
            WindowSegment(2, 60.0, 70.0, "完全越界段。")]
    cues, issues = cues_from_windows(segs, 50.0, SegmentConfig())
    assert all("有效段" in c.original_text for c in cues)  # 只剩有效段
    assert any(i.code == "WINDOW_OUT_OF_MEDIA" for i in issues)


def test_clamp_keeps_in_range_windows_untouched():
    segs = [WindowSegment(1, 0.0, 2.0, "段。")]
    cues, issues = cues_from_windows(segs, 10.0, SegmentConfig())
    assert cues[-1].end == pytest.approx(2.0)
    assert not [i for i in issues if i.code == "WINDOW_END_CLAMPED"]


def test_cues_use_injected_span_fn_real_times():
    """span_fn 注入（配音强制对齐）：cue 时间来自注入 span，而非比例估算。"""
    from app.core.script_normalizer import normalize
    from app.models.alignment import CharSpan

    text = "大家好，缓存是高速数据存储层。"
    win = WindowSegment(1, 10.0, 20.0, text)

    def real_span_fn(w):
        norm = normalize(w.text)
        n = len(norm.normalized)
        spans = []
        for i in range(n):
            o0, o1 = norm.orig_range_of(i, i + 1)
            # 真实对齐：全部字符集中在 12.0-14.0s（与比例分布完全不同）
            spans.append(CharSpan(orig_start=o0, orig_end=o1,
                                  t0=12.0 + 2.0 * (i / n),
                                  t1=12.0 + 2.0 * ((i + 1) / n),
                                  method="mms_ctc", estimated=False))
        return norm, spans

    cues, issues = cues_from_windows([win], 100.0, SegmentConfig(),
                                     span_fn=real_span_fn)
    assert cues
    assert all(12.0 - 1e-6 <= c.start for c in cues)
    assert all(c.end <= 14.0 + 1e-6 for c in cues)
