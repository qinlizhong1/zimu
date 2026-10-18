"""质量指标（spec §14.4 指标定义表，可复现）。

每项指标同时输出原始计数（count_* / seconds_*）与比例（ratio_*）。
指标定义（分子/分母/范围）：
- 文本覆盖率 = 已对齐有效字符数 / 规范化后保留字符总数（全局+句级）
- 未匹配比例 = 未获得可靠时间戳字符数 / 有效字符总数
- needs_review 比例 = needs_review 字符数 / 有效字符数（字符口径；cue 口径由上层再算）
- 异常静音 = 相邻已对齐字符间隙 > 10s 的区间数与总秒数
- 时间空洞 = 无任何对齐覆盖的音频区间（首尾静音单列）
- 时间戳跳跃 = 相邻字符起始突跳 > 30s（句级局部指标）
"""
from dataclasses import dataclass, field

from app.models.alignment import CharSpan

SILENCE_GAP_SEC = 10.0
TIME_JUMP_SEC = 30.0


@dataclass
class QualityReport:
    metrics: dict = field(default_factory=dict)
    local_issues: list[dict] = field(default_factory=list)


def evaluate(spans: list[CharSpan], normalized_len: int, audio_duration: float,
             engine: str, thresholds: dict,
             data_origin: str = "synthetic") -> QualityReport:
    m: dict = {"engine": engine, "data_origin": data_origin}
    aligned = [s for s in spans if s.t0 is not None and s.t1 is not None
               and not s.needs_review]
    m["count_total_chars"] = normalized_len
    m["count_aligned_chars"] = len(aligned)
    m["count_unmatched_chars"] = normalized_len - len(aligned)
    m["count_review_chars"] = sum(1 for s in spans if s.needs_review)
    m["ratio_coverage"] = (len(aligned) / normalized_len) if normalized_len else 0.0
    m["ratio_unmatched"] = (m["count_unmatched_chars"] / normalized_len
                            if normalized_len else 0.0)
    m["ratio_needs_review"] = (m["count_review_chars"] / normalized_len
                               if normalized_len else 0.0)

    # 时间倒序（相邻已对齐字符 t0 递减）
    times = [(s.t0, s.t1) for s in aligned]
    m["count_reversed"] = sum(1 for (a0, _), (b0, _) in zip(times, times[1:])
                              if b0 < a0 - 1e-9)

    # 异常静音 / 时间空洞（相邻已对齐字符间隙）
    gap_count, gap_seconds = 0, 0.0
    for (a0, a1), (b0, _b1) in zip(times, times[1:]):
        gap = b0 - a1
        if gap >= SILENCE_GAP_SEC:
            gap_count += 1
            gap_seconds += gap
    m["count_time_gaps"] = gap_count
    m["seconds_time_gaps"] = round(gap_seconds, 3)

    # 首尾覆盖
    m["seconds_head_silence"] = round(times[0][0], 3) if times else audio_duration
    m["seconds_tail_silence"] = (round(audio_duration - times[-1][1], 3)
                                 if times else audio_duration)

    # raw_score 分布（未校准，非概率）
    scores = [s.raw_score.value for s in aligned if s.raw_score is not None]
    if scores:
        m["score_mean"] = round(sum(scores) / len(scores), 4)
        m["score_min"] = round(min(scores), 4)
    m["count_estimated_chars"] = sum(1 for s in spans if s.estimated)
    m["ratio_estimated"] = (m["count_estimated_chars"] / normalized_len
                            if normalized_len else 0.0)

    # 局部指标：时间跳跃（相邻字符 t0 突跳）
    local: list[dict] = []
    for idx, ((a0, _a1), (b0, _b1)) in enumerate(zip(times, times[1:])):
        if b0 - a0 > TIME_JUMP_SEC:
            char = aligned[idx + 1]
            local.append({"code": "TIME_JUMP", "orig_start": char.orig_start,
                          "orig_end": char.orig_end,
                          "detail": f"t0 从 {a0:.2f}s 跳到 {b0:.2f}s"})
    # 局部覆盖率：按 20 字符窗口
    WIN = 20
    for w_start in range(0, normalized_len, WIN):
        w_end = min(w_start + WIN, normalized_len)
        in_win = [s for s in spans if s.orig_start >= w_start and s.orig_end <= w_end]
        ok = [s for s in in_win if s.t0 is not None and not s.needs_review]
        if in_win and len(ok) / len(in_win) < 0.5:
            local.append({"code": "LOW_LOCAL_COVERAGE", "orig_start": w_start,
                          "orig_end": w_end,
                          "detail": f"窗口覆盖率 {len(ok)}/{len(in_win)}"})
    return QualityReport(metrics=m, local_issues=local)


def passes_global(qr: QualityReport, thresholds: dict) -> bool:
    m = qr.metrics
    if m["ratio_coverage"] < thresholds.get("min_global_coverage", 0.9):
        return False
    if m["ratio_needs_review"] > thresholds.get("max_review_ratio", 0.2):
        return False
    if m["count_reversed"] > thresholds.get("max_reversed", 0):
        return False
    return True


def locate_bad_segments(qr: QualityReport) -> list[tuple[int, int]]:
    """低质量局部片段的原文范围，供局部重对齐。"""
    ranges: list[tuple[int, int]] = []
    for li in qr.local_issues:
        if li["code"] in ("TIME_JUMP", "LOW_LOCAL_COVERAGE"):
            rng = (li["orig_start"], li["orig_end"])
            if not any(r[0] <= rng[1] and rng[0] <= r[1] for r in ranges):
                ranges.append(rng)
    return ranges
