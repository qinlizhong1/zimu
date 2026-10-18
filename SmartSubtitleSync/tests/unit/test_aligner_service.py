# -*- coding: utf-8 -*-
"""Task 16：对齐服务八状态机（fake 注入，无模型依赖）。"""
import threading

import pytest

from app.core.aligner_service import _merge_cross_engine, run_alignment
from app.core.speech_recognizer import AsrResult, AsrSegment, AsrToken
from app.models.alignment import AlignmentResult, CharSpan, RawScore
from app.utils.config import AppConfig, QualityThresholds

SCRIPT = "大家好今天介绍计算机缓存"


def make_cfg(mms_th=None, whisper_th=None, retry_limit=2):
    return AppConfig(
        quality_thresholds=QualityThresholds(
            mms=mms_th or {"min_global_coverage": 0.9, "max_review_ratio": 0.2,
                           "max_reversed": 0},
            whisper=whisper_th or {"min_global_coverage": 0.85,
                                   "max_review_ratio": 0.25, "max_reversed": 0}),
        aligner={"local_retry_limit": retry_limit})


def spans_good(norm_len=12, engine="mms_ctc", score=None):
    return [CharSpan(i, i + 1, i * 0.2, (i + 1) * 0.2,
                     raw_score=RawScore(engine, "fake", score or -1.0),
                     method=engine) for i in range(norm_len)]


def spans_bad(norm_len=12):
    spans = []
    for i in range(norm_len):
        t = (i * 0.2, (i + 1) * 0.2) if i < 4 else (None, None)
        spans.append(CharSpan(i, i + 1, t[0], t[1], method="mms_ctc"))
    return spans


def res(spans, engine="mms_ctc", status="PRIMARY_RUNNING"):
    return AlignmentResult(spans=spans, engine=engine, status=status,
                           quality={"ratio_coverage": 0.0})


class Seq:
    """按序返回结果（Exception 实例则抛出）的可计数 fake。"""

    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        r = self.results[min(self.calls - 1, len(self.results) - 1)]
        if isinstance(r, Exception):
            raise r
        return r


FAKE_ASR = AsrResult(segments=[AsrSegment("x", 0.0, 1.0, [AsrToken("x", 0.0, 1.0)])],
                     language="zh", model_name="fake")


def test_primary_ok_no_fallback(tmp_path):
    fake_mms = Seq([res(spans_good())])
    fake_wh = Seq([FAKE_ASR])
    out = run_alignment(tmp_path / "a.wav", SCRIPT, make_cfg(),
                        threading.Event(), mms_aligner=fake_mms,
                        whisper_recognizer=fake_wh)
    assert out.status == "PRIMARY_OK"
    assert fake_mms.calls == 1
    assert fake_wh.calls == 0
    assert out.meta["state_history"][-1]["to"] == "PRIMARY_OK"


def test_local_retry_then_fallback(tmp_path):
    bad = res(spans_bad())
    fake_mms = Seq([bad, res(spans_bad()), res(spans_bad())])
    fake_dp = Seq([res(spans_good(engine="whisper_dp"),
                       engine="whisper_dp", status="FALLBACK_PARTIAL")])
    out = run_alignment(tmp_path / "a.wav", SCRIPT, make_cfg(),
                        threading.Event(), mms_aligner=fake_mms,
                        whisper_recognizer=Seq([FAKE_ASR]), dp_aligner=fake_dp)
    assert out.status == "FALLBACK_PARTIAL"
    hist = out.meta["state_history"]
    assert any(h["to"] == "FALLBACK_RUNNING" for h in hist)
    assert hist[-1]["to"] == "FALLBACK_PARTIAL"
    retries = [h for h in hist if h["to"] == "PRIMARY_LOCAL_RETRY"]
    assert len(retries) == 2
    # 合并后备用 span 全部带时间
    assert all(s.t0 is not None for s in out.spans)


def test_local_retry_limit_respected(tmp_path):
    bad = res(spans_bad())
    fake_mms = Seq([bad, res(spans_bad()), res(spans_bad()), res(spans_bad())])
    fake_dp = Seq([res(spans_good(engine="whisper_dp"), engine="whisper_dp")])
    out = run_alignment(tmp_path / "a.wav", SCRIPT, make_cfg(retry_limit=1),
                        threading.Event(), mms_aligner=fake_mms,
                        whisper_recognizer=Seq([FAKE_ASR]), dp_aligner=fake_dp)
    retries = [h for h in out.meta["state_history"]
               if h["to"] == "PRIMARY_LOCAL_RETRY"]
    assert len(retries) == 1
    assert fake_mms.calls == 2  # 初次 + 1 次重试


def test_cancel_stops_before_new_stage(tmp_path):
    cancel = threading.Event()
    cancel.set()
    fake_mms = Seq([res(spans_good())])
    out = run_alignment(tmp_path / "a.wav", SCRIPT, make_cfg(), cancel,
                        mms_aligner=fake_mms, whisper_recognizer=Seq([FAKE_ASR]))
    assert out.status == "CANCELLED"
    assert fake_mms.calls == 0
    assert out.meta["state_history"][0]["to"] == "CANCELLED"


def test_primary_exception_falls_back(tmp_path):
    fake_mms = Seq([RuntimeError("mms broken")])
    fake_dp = Seq([res(spans_good(engine="whisper_dp"), engine="whisper_dp")])
    out = run_alignment(tmp_path / "a.wav", SCRIPT, make_cfg(),
                        threading.Event(), mms_aligner=fake_mms,
                        whisper_recognizer=Seq([FAKE_ASR]), dp_aligner=fake_dp)
    assert out.status == "FALLBACK_PARTIAL"
    assert any(h["to"] == "FALLBACK_RUNNING" and "mms broken" in h["reason"]
               for h in out.meta["state_history"])
    # 主引擎异常 → 不做跨引擎合并，直接用备用
    assert all(s.method == "whisper_dp" for s in out.spans)


def test_both_fail_task_failed(tmp_path):
    fake_mms = Seq([RuntimeError("mms broken")])
    out = run_alignment(tmp_path / "a.wav", SCRIPT, make_cfg(),
                        threading.Event(), mms_aligner=fake_mms,
                        whisper_recognizer=Seq([RuntimeError("asr broken")]))
    assert out.status == "TASK_FAILED"
    assert out.meta["state_history"][-1]["to"] == "TASK_FAILED"


def test_cross_engine_merge_conflict_marks_review():
    p = CharSpan(0, 10, 0.0, 5.0, method="mms_ctc")
    f = CharSpan(5, 15, 6.0, 9.0, method="whisper_dp", estimated=True,
                 estimate_strategy="char-proportional")
    merged = _merge_cross_engine([p], [f], [(12, 20)])
    assert len(merged) == 2
    assert all(s.needs_review for s in merged)
    assert all(s.review_reason == "cross_engine_conflict" for s in merged)


def test_thresholds_not_compared_across_engines(tmp_path):
    # mms 阈值不可能达标（覆盖率>1）→ 降级；备用分数量纲不同（0.9 vs -500）
    # 但只与 whisper 自身阈值比较 → 备用照常完成
    cfg = make_cfg(mms_th={"min_global_coverage": 1.5,
                           "max_review_ratio": 0.2, "max_reversed": 0})
    mms_spans = [CharSpan(i, i + 1, i * 0.2, (i + 1) * 0.2,
                          raw_score=RawScore("mms_ctc", "ctc_seg_avg_logprob",
                                             -500.0),
                          method="mms_ctc") for i in range(12)]
    fb_spans = [CharSpan(i, i + 1, i * 0.2, (i + 1) * 0.2,
                         raw_score=RawScore("whisper", "dp_op", 0.9),
                         method="whisper_dp", estimated=True,
                         estimate_strategy="char-proportional")
                for i in range(12)]
    fake_dp = Seq([res(fb_spans, engine="whisper_dp")])
    out = run_alignment(tmp_path / "a.wav", SCRIPT, cfg, threading.Event(),
                        mms_aligner=Seq([res(mms_spans)]),
                        whisper_recognizer=Seq([FAKE_ASR]), dp_aligner=fake_dp)
    assert out.status == "FALLBACK_PARTIAL"
    assert all(s.t0 is not None for s in out.spans)
