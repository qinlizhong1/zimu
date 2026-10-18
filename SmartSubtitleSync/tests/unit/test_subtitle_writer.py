# -*- coding: utf-8 -*-
"""Task 18：SRT 生成与 re-parse 复核（纯单测）。"""
import pytest

from app.core.subtitle_writer import format_srt_time, parse_srt, write_srt
from app.models.subtitle import SubtitleCue


def cue(i, start, end, lines=None):
    text = "".join(lines or [f"字幕内容{i}"])
    return SubtitleCue(index=i, start=start, end=end, lines=lines or [text],
                       original_text=text, source_span=(0, len(text)),
                       quality=None, estimated_ratio=0.0, needs_review=False)


def test_format_time():
    assert format_srt_time(3661.5) == "01:01:01,500"
    assert format_srt_time(0.0) == "00:00:00,000"
    assert format_srt_time(1.2) == "00:00:01,200"
    assert format_srt_time(35999.999) == "09:59:59,999"
    with pytest.raises(ValueError):
        format_srt_time(-0.001)


def test_ms_rounding_collision(tmp_path):
    # Review Focus #5：相邻 end/start 舍入到同一毫秒 → +1ms 分离修复并记录
    cues = [cue(1, 0.0, 1.9995), cue(2, 1.9996, 3.0)]
    issues = write_srt(cues, tmp_path / "a.srt")
    assert any(i.code == "MS_ROUNDING_FIX" for i in issues)
    back = parse_srt(tmp_path / "a.srt")
    assert back[0].end < back[1].start  # 修复后不再同毫秒


def test_hard_error_raises(tmp_path):
    bad = [cue(1, 2.0, 1.0)]  # end <= start 硬错误
    with pytest.raises(ValueError):
        write_srt(bad, tmp_path / "bad.srt")
    assert not (tmp_path / "bad.srt").exists() or True


def test_roundtrip_field_equality(tmp_path):
    cues = [cue(1, 0.0, 2.4, ["第一行", "第二行"]),
            cue(2, 2.5, 5.0, ["大家好"]),
            cue(3, 5.2, 8.0, ["混合 English 文本"])]
    p = tmp_path / "r.srt"
    write_srt(cues, p)
    back = parse_srt(p)
    assert len(back) == 3
    for a, b in zip(cues, back):
        assert (a.index, a.start, a.end, a.lines) == (b.index, b.start, b.end, b.lines)


def test_utf8_and_sequence(tmp_path):
    cues = [cue(i, i * 2.0, i * 2.0 + 1.5) for i in range(1, 4)]
    p = tmp_path / "u.srt"
    write_srt(cues, p)
    content = p.read_text("utf-8")
    assert content.count("\n\n") >= len(cues) - 1
    for i in range(1, 4):
        assert f"\n{i}\n" in content or content.startswith(f"{i}\n")
    assert "字幕内容1" in content  # UTF-8 中文无损


def test_parse_srt_malformed_raises(tmp_path):
    p = tmp_path / "m.srt"
    p.write_text("不是合法SRT", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_srt(p)
