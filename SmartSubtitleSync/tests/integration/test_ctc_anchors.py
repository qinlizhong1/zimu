# -*- coding: utf-8 -*-
"""Task 13：锚点两段式对齐。快速部分验证锚点信任检查与分段规划，
slow+model 部分验证长音频 anchored 路线的内存受限对齐。"""
import subprocess
import threading
import types

import pytest

from app.core.ctc_aligner import AnchorResult, plan_segments, trust_anchors

TH = {
    "min_score": -1.5,
    "min_speed": 0.5,
    "max_speed": 12.0,
    "max_gap_seconds": 30.0,
}


def test_anchor_repetition_rejected():
    # Review Focus #4：重复句锚点时间几乎重叠（第二句漂移到第一句时间）
    bad = [AnchorResult(token_idx=10, t0=10.0, t1=12.0, score=-0.1),
           AnchorResult(token_idx=300, t0=10.5, t1=12.2, score=-5.0)]
    kept = trust_anchors(bad, fps=50.0, thresholds=TH)
    assert len(kept) < 2
    assert kept == [bad[0]]


def test_anchor_monotonic_and_speed_checked():
    # 时间倒序 → 拒绝后者
    rev = [AnchorResult(10, 10.0, 12.0, -0.1),
           AnchorResult(300, 5.0, 6.0, -0.1)]
    assert len(trust_anchors(rev, 50.0, TH)) == 1

    # 速度超上限（290 token / 0.5s）→ 拒绝
    fast = [AnchorResult(10, 10.0, 12.0, -0.1),
            AnchorResult(300, 12.5, 13.0, -0.1)]
    assert len(trust_anchors(fast, 50.0, TH)) == 1

    # 速度低于下限（2 token / 50s = 0.04 字/s）→ 拒绝
    slow_pair = [AnchorResult(10, 10.0, 12.0, -0.1),
                 AnchorResult(12, 60.0, 62.0, -0.1)]
    assert len(trust_anchors(slow_pair, 50.0, TH)) == 1

    # 正常速度与间隔 → 全保留
    ok = [AnchorResult(10, 10.0, 12.0, -0.1),
          AnchorResult(200, 35.0, 37.0, -0.1)]
    assert len(trust_anchors(ok, 50.0, TH)) == 2


def test_anchor_unexplainable_hole_rejected():
    # 音频覆盖：块间文本无法解释的空洞（5 token / 48s 空洞）
    holey = [AnchorResult(10, 10.0, 12.0, -0.1),
             AnchorResult(15, 60.0, 62.0, -0.1)]
    assert len(trust_anchors(holey, 50.0, TH)) == 1


def test_sparse_anchor_spacing_not_rejected():
    # 稀疏锚点按设计间隔 ~180s，不应被音频覆盖检查误杀
    sparse = [AnchorResult(0, 1.0, 5.0, -0.5),
              AnchorResult(800, 176.0, 180.0, -0.5),
              AnchorResult(1600, 351.0, 355.0, -0.5)]
    assert len(trust_anchors(sparse, 50.0, TH)) == 3


def test_first_last_segments_covered():
    segs = plan_segments(anchors=[AnchorResult(100, 20.0, 22.0, -0.2)],
                         audio_end=120.0, n_tokens=500)
    assert segs[0].audio_range[0] == 0.0
    assert segs[-1].audio_range[1] == 120.0
    # token 全覆盖、无缝隙无重叠
    assert segs[0].tok_range[0] == 0
    assert segs[-1].tok_range[1] == 500
    for a, b in zip(segs, segs[1:]):
        assert a.tok_range[1] == b.tok_range[0]
        assert a.audio_range[1] <= b.audio_range[0] + 1e-9


def test_select_anchor_sentence_spacing():
    from app.core.ctc_aligner import select_anchor_sentences
    from app.core.script_normalizer import normalize

    unit = "大家好，今天介绍计算机缓存的三个层次。"
    text = unit * 40  # 40 句 × 20 字
    norm = normalize(text)
    anchors = select_anchor_sentences(norm, target_span_seconds=60.0)
    # 首句必为锚点；锚点单调；平均间隔 ≈ 60s/5.7s ≈ 10 句
    assert anchors[0] == 0
    assert anchors == sorted(anchors)
    assert len(anchors) >= 3
    starts = [i for i, ch in enumerate(norm.normalized) if ch == "大"]
    idx = [starts.index(a) for a in anchors]
    assert all(b - a >= 5 for a, b in zip(idx, idx[1:]))


@pytest.mark.model
@pytest.mark.slow
def test_long_audio_anchored_memory_bounded(tmp_path, monkeypatch):
    """~7 分钟 TTS：预算受限 → anchored 路线；分段 DP 内存小于整段估算。"""
    import soundfile as sf

    from app.core import ctc_aligner
    from app.core.ctc_aligner import align_mms
    from app.core.romanizer import build_chain

    base = [
        "大家好，今天介绍计算机缓存的三个层次。",
        "第一层是寄存器，速度最快但容量最小。",
        "第二层是高速缓存，平衡速度与容量。",
        "第三层是主内存，容量大但延迟高。",
        "缓存命中率高时，系统性能显著提升。",
        "缓存失效会导致处理器空转等待。",
        "写穿透策略保证数据立即落盘。",
        "写回策略延迟写入提升吞吐量。",
        "队列过长说明消费速度不足。",
        "队列过短说明生产速度受限。",
        "缓存预热可以消除冷启动延迟。",
        "缓存穿透需要布隆过滤器防御。",
        "雪崩效应要求过期时间打散。",
        "热点键需要本地缓存兜底。",
        "一致性哈希减少扩容迁移量。",
        "最终一致适用于多数业务场景。",
    ]
    text = "".join(base) * 6  # 96 句 ≈ 1500 字 ≈ 7 分钟语音

    parts = tmp_path / "concat.txt"
    lines = []
    for r in range(6):
        for s in base:
            stem = f"u{base.index(s)}"
            if r == 0:
                aiff = tmp_path / f"{stem}.aiff"
                wav = tmp_path / f"{stem}.wav"
                if not wav.exists():
                    try:
                        subprocess.run(["say", "-v", "Tingting", "-o", str(aiff), s],
                                       check=True, capture_output=True, timeout=60)
                    except Exception as e:
                        pytest.skip(f"say/Tingting 不可用: {e}")
                    subprocess.run(["ffmpeg", "-y", "-i", str(aiff), "-ac", "1",
                                    "-ar", "16000", str(wav)],
                                   check=True, capture_output=True)
            lines.append(f"file '{wav.name}'")
    silence = tmp_path / "sil.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                    "anullsrc=r=16000:cl=mono", "-t", "0.4", str(silence)],
                   check=True, capture_output=True)
    withsil = []
    for l in lines:
        withsil.append(l)
        withsil.append(f"file '{silence.name}'")
    parts.write_text("\n".join(withsil), encoding="utf-8")
    full = tmp_path / "full.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i",
                    str(parts), "-c", "copy", str(full)],
                   check=True, capture_output=True)
    info = sf.info(str(full))
    audio_dur = info.frames / info.samplerate
    assert audio_dur >= 240, f"音频仅 {audio_dur:.0f}s，不足以触发 anchored"

    # 限制可用内存 → 整段估算超预算 → anchored（模拟小内存机器）
    avail = 200 << 20
    monkeypatch.setattr(ctc_aligner.psutil, "virtual_memory",
                        lambda: types.SimpleNamespace(available=avail))

    result = align_mms(full, build_chain(text), threading.Event())
    budget = avail * 0.5
    assert result.meta["route"] == "anchored"
    assert result.meta["mem_est_bytes"] > budget  # 整段确实放不下
    segs = result.meta["anchor_segments"]
    assert segs, "应有分段记录"
    assert all(s["mem_est_bytes"] < result.meta["mem_est_bytes"] for s in segs)

    aligned = [s for s in result.spans if s.t0 is not None and not s.needs_review]
    assert len(aligned) >= len(result.spans) * 0.5
    ts = [s.t0 for s in aligned]
    assert ts == sorted(ts)  # 全局单调
    assert all(0 <= s.t0 < s.t1 <= audio_dur + 0.1 for s in aligned)
    assert result.quality["ratio_coverage"] > 0.5
    assert all(not s.estimated for s in result.spans)
