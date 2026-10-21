"""独立时间轴验证器（spec §10）。

硬错误：NEGATIVE / END_LTE_START / OUT_OF_RANGE / REVERSED_ORDER / ILLEGAL_OVERLAP
警告：TOLERANT_OVERLAP（同源容差 <50ms）/ TOO_SHORT / TOO_LONG / LONG_GAP /
      MS_ROUNDING_RISK（毫秒舍入近邻冲突）

不静默修改数据；自动修复（仅毫秒舍入 +1ms 类）必须记录前后值。
"""
from dataclasses import dataclass, field

from app.models.subtitle import SubtitleCue

TOLERANT_OVERLAP_SEC = 0.05  # 同源容差重叠上限
DEFAULT_MIN_DURATION = 0.8
DEFAULT_MAX_DURATION = 6.0
DEFAULT_LONG_GAP = 8.0


@dataclass
class Issue:
    code: str
    severity: str  # "error" | "warning"
    cue_index: int | None
    message: str


@dataclass
class ValidationReport:
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    fixes: list[dict] = field(default_factory=list)  # {code, cue, before, after}


def _ms(t: float) -> int:
    return round(t * 1000)


def validate(cues: list[SubtitleCue], media_duration: float,
             min_duration: float = DEFAULT_MIN_DURATION,
             max_duration: float = DEFAULT_MAX_DURATION,
             long_gap: float = DEFAULT_LONG_GAP) -> ValidationReport:
    rep = ValidationReport()
    for c in cues:
        preview = c.lines[0][:10] if c.lines else ""
        if c.start < 0 or c.end < 0:
            rep.errors.append(Issue("NEGATIVE", "error", c.index,
                                    f"字幕 {c.index}「{preview}」存在负时间"))
        if c.end <= c.start:
            rep.errors.append(Issue("END_LTE_START", "error", c.index,
                                    f"字幕 {c.index}「{preview}」结束 ≤ 开始"
                                    f"（{c.start:.3f} → {c.end:.3f}）"))
        # SRT 时间为毫秒量化，round 可使结束时间越过原始时长零点几毫秒
        # （如 51.416667 → 51.417）：容差取毫秒半步+浮点噪声
        if c.end > media_duration + 0.0011:
            rep.errors.append(Issue("OUT_OF_RANGE", "error", c.index,
                                    f"字幕 {c.index}「{preview}」结束 {c.end:.3f}s "
                                    f"超出媒体时长 {media_duration:.3f}s"))
        dur = c.end - c.start
        if dur < min_duration:
            rep.warnings.append(Issue("TOO_SHORT", "warning", c.index,
                                      f"字幕 {c.index} 时长 {dur:.2f}s < 最短 {min_duration}s"))
        elif dur > max_duration:
            rep.warnings.append(Issue("TOO_LONG", "warning", c.index,
                                      f"字幕 {c.index} 时长 {dur:.2f}s > 最长 {max_duration}s"))

    for a, b in zip(cues, cues[1:]):
        if b.start < a.start and a.end > b.start:
            rep.errors.append(Issue("REVERSED_ORDER", "error", b.index,
                                    f"字幕 {b.index} 开始早于字幕 {a.index}"))
        overlap = a.end - b.start
        if overlap > TOLERANT_OVERLAP_SEC:
            rep.errors.append(Issue("ILLEGAL_OVERLAP", "error", a.index,
                                    f"字幕 {a.index} 与 {b.index} 重叠 {overlap:.3f}s"))
        elif overlap > 0:
            rep.warnings.append(Issue("TOLERANT_OVERLAP", "warning", a.index,
                                      f"字幕 {a.index} 与 {b.index} 容差内重叠 "
                                      f"{overlap * 1000:.0f}ms"))
        gap = b.start - a.end
        if gap >= long_gap:
            rep.warnings.append(Issue("LONG_GAP", "warning", a.index,
                                      f"字幕 {a.index} 与 {b.index} 之间空隙 {gap:.2f}s"))
        if _ms(a.end) >= _ms(b.start) and a.end < b.start:
            rep.warnings.append(Issue("MS_ROUNDING_RISK", "warning", a.index,
                                      f"毫秒舍入冲突：{a.end:.4f}s 与 {b.start:.4f}s "
                                      f"舍入后同为 {_ms(b.start)}ms"))
    return rep


def auto_fix_ms_rounding(cues: list[SubtitleCue],
                         report: ValidationReport) -> list[SubtitleCue]:
    """毫秒舍入近邻冲突修复：end 回退 1ms 并记录。其他问题不动。"""
    for a, b in zip(cues, cues[1:]):
        if a.end <= b.start and _ms(a.end) >= _ms(b.start):
            before = a.end
            a.end = (_ms(b.start) - 1) / 1000.0
            report.fixes.append({"code": "MS_ROUNDING_FIX", "cue": a.index,
                                 "before": before, "after": a.end})
    return cues
