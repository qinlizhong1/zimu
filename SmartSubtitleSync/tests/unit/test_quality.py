# -*- coding: utf-8 -*-
import pytest

from app.core.quality import evaluate, locate_bad_segments, passes_global
from app.models.alignment import CharSpan, RawScore


def span(i, t0=None, t1=None, needs_review=False, score=-0.5):
    return CharSpan(orig_start=i, orig_end=i + 1, t0=t0, t1=t1,
                    raw_score=RawScore("mms_ctc", "ctc_seg_avg_logprob", score, {}),
                    method="mms_ctc", needs_review=needs_review,
                    review_reason="test" if needs_review else None)


def test_coverage_numerator_denominator():
    spans = [span(i, 0.1 * i, 0.1 * i + 0.08) for i in range(8)] + [span(8, needs_review=True)]
    qr = evaluate(spans, normalized_len=10, audio_duration=5.0, engine="mms_ctc",
                  thresholds={})
    assert qr.metrics["count_aligned_chars"] == 8
    assert qr.metrics["count_total_chars"] == 10
    assert qr.metrics["ratio_coverage"] == pytest.approx(0.8)
    assert qr.metrics["ratio_unmatched"] == pytest.approx(0.2)


def test_silence_gap_metric():
    spans = [span(0, 0.0, 1.0), span(1, 15.0, 16.0)]
    qr = evaluate(spans, normalized_len=2, audio_duration=20.0, engine="mms_ctc",
                  thresholds={})
    assert qr.metrics["count_time_gaps"] == 1
    assert qr.metrics["seconds_time_gaps"] == pytest.approx(14.0)


def test_reversed_timestamps_counted():
    spans = [span(0, 5.0, 6.0), span(1, 1.0, 2.0), span(2, 7.0, 8.0)]
    qr = evaluate(spans, normalized_len=3, audio_duration=10.0, engine="whisper_dp",
                  thresholds={})
    assert qr.metrics["count_reversed"] == 1


def test_head_tail_coverage():
    # 首字符 3s 才开始（首部静音 3s），末字符 18s 结束（尾部静音 2s）
    spans = [span(0, 3.0, 4.0), span(1, 10.0, 11.0), span(2, 17.0, 18.0)]
    qr = evaluate(spans, normalized_len=3, audio_duration=20.0, engine="mms_ctc",
                  thresholds={})
    assert qr.metrics["seconds_head_silence"] == pytest.approx(3.0)
    assert qr.metrics["seconds_tail_silence"] == pytest.approx(2.0)


def test_local_issues_flag_time_jump():
    # 第 2 句起始时间突跳 > 30s
    spans = ([span(i, 0.2 * i, 0.2 * i + 0.1) for i in range(10)]
             + [span(10 + i, 40.0 + 0.2 * i, 40.0 + 0.2 * i + 0.1) for i in range(10)])
    qr = evaluate(spans, normalized_len=20, audio_duration=45.0, engine="mms_ctc",
                  thresholds={})
    assert any(li["code"] == "TIME_JUMP" for li in qr.local_issues)


def test_global_pass_uses_thresholds():
    # 10 个已对齐字符 / 总 11 → 覆盖率 ≈ 0.909
    spans = [span(i, 0.1 * i, 0.1 * i + 0.08) for i in range(10)]
    qr = evaluate(spans, normalized_len=11, audio_duration=2.0, engine="mms_ctc",
                  thresholds={})
    th = {"min_global_coverage": 0.9, "max_review_ratio": 0.2, "max_reversed": 0}
    assert passes_global(qr, th) is True
    th_bad = {"min_global_coverage": 0.99, "max_review_ratio": 0.2, "max_reversed": 0}
    assert passes_global(qr, th_bad) is False


def test_global_pass_does_not_mask_local():
    # 95% 对齐良好 + 1 个严重局部时间跳跃 → 全局达标但 local_issues 非空
    spans = [span(i, 0.2 * i, 0.2 * i + 0.1) for i in range(19)]
    spans.append(span(19, 60.0, 60.1))
    qr = evaluate(spans, normalized_len=20, audio_duration=62.0, engine="mms_ctc",
                  thresholds={})
    th = {"min_global_coverage": 0.9, "max_review_ratio": 0.2, "max_reversed": 0}
    assert passes_global(qr, th) is True
    assert qr.local_issues  # 局部问题不被全局分掩盖


def test_locate_bad_segments_returns_ranges():
    spans = [span(i, 0.2 * i, 0.2 * i + 0.1) for i in range(19)]
    spans.append(span(19, 60.0, 60.1))
    qr = evaluate(spans, normalized_len=20, audio_duration=62.0, engine="mms_ctc",
                  thresholds={})
    bad = locate_bad_segments(qr)
    assert bad and all(isinstance(r, tuple) and len(r) == 2 for r in bad)
    assert any(19 in range(s, e) for s, e in bad)


def test_data_origin_recorded():
    spans = [span(0, 0.0, 1.0)]
    qr = evaluate(spans, normalized_len=1, audio_duration=1.0, engine="mms_ctc",
                  thresholds={})
    assert qr.metrics["data_origin"] in ("synthetic", "real")
    assert qr.metrics["engine"] == "mms_ctc"
