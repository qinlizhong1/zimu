# -*- coding: utf-8 -*-
"""Task 15：备用引擎字符级 banded DP（纯单测，fixture 手工构造 AsrResult）。"""
import random
import threading
import time

import pytest

from app.core.script_normalizer import normalize
from app.core.speech_recognizer import AsrResult, AsrSegment, AsrToken
from app.core.text_aligner import align_script_to_asr, banded_dp, build_anchor_candidates

DEFAULT_TH = {"band": 40, "min_match_rate": 0.6}


def make_asr(tokens_spec):
    toks = [AsrToken(t, a, b) for t, a, b in tokens_spec]
    text = "".join(t.text for t in toks)
    seg = AsrSegment(text=text, t0=toks[0].t0 if toks else 0.0,
                     t1=toks[-1].t1 if toks else 0.0, tokens=toks)
    return AsrResult(segments=[seg], language="zh", model_name="fixture",
                     params={}, elapsed=0.0, raw_text=text)


def align_fixture(script, tokens_spec, th=None):
    return align_script_to_asr(normalize(script), make_asr(tokens_spec),
                               th or DEFAULT_TH, threading.Event())


def spans_of(res, norm, sub):
    i = norm.normalized.find(sub)
    assert i >= 0, f"{sub} 不在规范化文本中"
    return res.spans[i:i + len(sub)]


def test_banded_dp_basic_ops():
    ops = banded_dp("abc", "abc", band=2, start_pair=(0, 0), end_pair=(3, 3))
    assert sum(1 for op in ops if op[0] == "match") == 3
    ops2 = banded_dp("abcd", "abd", band=2, start_pair=(0, 0), end_pair=(4, 3))
    kinds = [op[0] for op in ops2]
    assert kinds.count("gap_norm") == 1  # 讲稿多出的 c
    assert kinds.count("match") == 3


def test_band_complexity_bounded():
    rng = random.Random(7)
    a = "".join(rng.choice("abcdefg") for _ in range(5000))
    b = "".join(rng.choice("abcdefg") for _ in range(5000))
    t0 = time.monotonic()
    ops = banded_dp(a, b, band=200, start_pair=(0, 0), end_pair=(5000, 5000))
    elapsed = time.monotonic() - t0
    assert ops, "应产出操作序列"
    assert elapsed < 5.0, f"banded DP 退化：{elapsed:.1f}s"


def test_anchor_candidates_generated():
    norm = normalize("第一句内容。第二句内容。第三句内容。")
    asr = make_asr([("第一句内容", 0.0, 1.0), ("第二句内容", 1.2, 2.2),
                    ("第三句内容", 2.4, 3.4)])
    cands = build_anchor_candidates(norm, asr)
    assert cands, "候选锚点非空"
    poss = [(c.norm_pos, c.asr_pos) for c in cands]
    assert (0, 0) in poss  # 首哨兵


def test_dp_match_with_one_error():
    # ASR 漏一个字(今) + 错一个字(存→寸)仍正确对齐
    res = align_fixture("大家好今天介绍计算机缓存",
                        [("大家", 0.0, 0.4), ("好", 0.4, 0.6), ("天", 0.6, 0.8),
                         ("介绍", 0.8, 1.4), ("计算机", 1.4, 2.2),
                         ("缓寸", 2.2, 2.6)])
    aligned = [s for s in res.spans if s.t0 is not None]
    assert len(aligned) >= 10, f"仅 {len(aligned)} 字对齐"
    ts = [s.t0 for s in aligned]
    assert ts == sorted(ts)


def test_missing_segment_no_fake_timestamp():
    # Review Focus #3：讲稿中段未读 → 无伪时间戳
    res = align_fixture("第一段内容。第二段完全没读。第三段内容。",
                        [("第一段内容", 0.0, 1.0), ("第三段内容", 2.0, 3.0)])
    norm = normalize("第一段内容。第二段完全没读。第三段内容。")
    mid = spans_of(res, norm, "第二段完全没读")
    assert all(s.t0 is None and s.needs_review for s in mid)
    first = spans_of(res, norm, "第一段内容")
    assert all(s.t0 is not None for s in first)
    third = spans_of(res, norm, "第三段内容")
    assert all(s.t0 is not None for s in third)


def test_interpolation_marked_estimated():
    res = align_fixture("缓存", [("缓存", 1.0, 2.0)])
    for s in res.spans:
        if s.t0 is not None:
            assert s.estimated
            assert s.estimate_strategy == "char-proportional"
    ts = [s.t0 for s in res.spans if s.t0 is not None]
    assert ts and all(1.0 <= t <= 2.0 for t in ts)
    ctx = res.spans[0].raw_score.context
    assert ctx["token_t0"] == 1.0 and ctx["token_t1"] == 2.0


def test_anchor_conflict_expands_band_then_review():
    # 极小带宽 + 窗内文本长度悬殊 → 扩带宽重试 → 仍失败 → needs_review
    res = align_fixture("abcdefghijklmnopqrst",
                        [("abc", 0.0, 0.3), ("xyzxyzxyzxyz", 0.3, 1.5)],
                        th={"band": 2, "min_match_rate": 0.9})
    unaligned = [s for s in res.spans if s.t0 is None]
    assert unaligned, "应有未对齐字符"
    assert all(s.needs_review for s in unaligned)
    win = res.meta["dp_windows"][0]
    assert win["retries"] >= 1  # 扩带宽重试发生过
    assert win["attempts"][0]["band"] < win["attempts"][-1]["band"]
