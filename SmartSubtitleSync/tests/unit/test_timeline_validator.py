# -*- coding: utf-8 -*-
import pytest

from app.core.timeline_validator import auto_fix_ms_rounding, validate
from app.models.subtitle import SubtitleCue


def cue(i, s, e, text="x"):
    return SubtitleCue(i, s, e, [text], text, (0, 1), None, 0.0, False)


def test_normal_cues_pass():
    r = validate([cue(1, 0.0, 2.0), cue(2, 2.0, 4.5)], 10.0)
    assert not r.errors and not r.warnings


def test_reversed_time_is_error():
    r = validate([cue(1, 3.0, 2.0)], 10.0)
    assert any(i.code == "END_LTE_START" and i.severity == "error" for i in r.errors)


def test_negative_time_is_error():
    r = validate([cue(1, -0.5, 2.0)], 10.0)
    assert any(i.code == "NEGATIVE" for i in r.errors)


def test_out_of_range_is_error():
    r = validate([cue(1, 9.5, 11.0)], 10.0)
    assert any(i.code == "OUT_OF_RANGE" for i in r.errors)


def test_out_of_range_by_end_only():
    r = validate([cue(1, 9.0, 10.5)], 10.0)
    assert any(i.code == "OUT_OF_RANGE" for i in r.errors)


def test_reversed_order_is_error():
    r = validate([cue(1, 5.0, 6.0), cue(2, 2.0, 3.0)], 10.0)
    assert any(i.code == "REVERSED_ORDER" for i in r.errors)


def test_illegal_overlap_is_error():
    r = validate([cue(1, 0.0, 3.0), cue(2, 2.0, 4.0)], 10.0)
    assert any(i.code == "ILLEGAL_OVERLAP" and i.severity == "error" for i in r.errors)


def test_tolerant_overlap_is_warning_not_error():
    r = validate([cue(1, 0.0, 2.02), cue(2, 2.0, 3.0)], 10.0)
    assert not r.errors
    assert any(i.code == "TOLERANT_OVERLAP" and i.severity == "warning" for i in r.warnings)


def test_too_short_is_warning():
    r = validate([cue(1, 0.0, 0.3)], 10.0)
    assert any(i.code == "TOO_SHORT" for i in r.warnings)


def test_too_long_is_warning():
    r = validate([cue(1, 0.0, 7.0)], 10.0)
    assert any(i.code == "TOO_LONG" for i in r.warnings)


def test_long_gap_is_warning():
    r = validate([cue(1, 0.0, 1.0), cue(2, 9.0, 10.0)], 10.0)
    assert any(i.code == "LONG_GAP" for i in r.warnings)


def test_issue_has_locating_info():
    r = validate([cue(7, 3.0, 2.0, "坏字幕")], 10.0)
    err = r.errors[0]
    assert err.cue_index == 7
    assert "坏字幕" in err.message or "7" in err.message


def test_auto_fix_ms_rounding_records_fix():
    # 0.9995 -> 1000ms, 1.0004 -> 1000ms：舍入后 end == next start 冲突
    cues = [cue(1, 0.0, 1.9995), cue(2, 1.9996, 3.0)]
    r = validate(cues, 10.0)
    assert any(i.code == "MS_ROUNDING_RISK" for i in r.warnings)
    fixed = auto_fix_ms_rounding(cues, r)
    # 修复后：前一条结束严格早于后一条开始（毫秒粒度）
    assert round(fixed[0].end * 1000) <= round(fixed[1].start * 1000)
    assert fixed[0].end < fixed[1].start
    assert any(f["code"] == "MS_ROUNDING_FIX" for f in r.fixes)
    assert any(f["before"] == 1.9995 for f in r.fixes)


def test_auto_fix_does_not_touch_normal_cues():
    cues = [cue(1, 0.0, 1.5), cue(2, 1.6, 3.0)]
    r = validate(cues, 10.0)
    fixed = auto_fix_ms_rounding(cues, r)
    assert r.fixes == []
    assert (fixed[0].end, fixed[1].start) == (1.5, 1.6)


def test_out_of_range_tolerates_ms_quantization():
    # SRT 毫秒量化：结束时间 round 到毫秒可越过原始时长零点几毫秒
    # （如 51.416667 → 51.417），非真实超界
    from app.models.subtitle import SubtitleCue

    c = SubtitleCue(1, 0.0, 51.417, ["就能构建出像 Cha"], "就能构建出像 Cha",
                    (0, 10), None, 0.0, False)
    rep = validate([c], media_duration=51.416667)
    assert not [i for i in rep.errors if i.code == "OUT_OF_RANGE"]
    # 真实超界（>1ms 容差）仍报错
    rep2 = validate([c], media_duration=51.0)
    assert any(i.code == "OUT_OF_RANGE" for i in rep2.errors)
