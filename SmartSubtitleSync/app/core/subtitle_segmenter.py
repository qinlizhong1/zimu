"""语义+时间感知字幕切分（spec §9）。

断点优先级：句末标点 > 逗号/分号 > 语音停顿(>pause_break) > 超长强制切。
约束服务于可读性、不凌驾真实时间戳：超宽放行+警告，过短不拉长+警告，
超长优先在停顿/标点再切、无断点时字符边界强切+警告。
未对齐字符（标点/漏读）拼入相邻 cue 文本并保留 needs_review 语义。
"""
import re
from dataclasses import dataclass, field

from app.core.timeline_validator import Issue
from app.models.subtitle import SubtitleCue

_SENT_END = "。！？"
_CLAUSE_END = "，；、,;"
_DEFAULT_UNBREAKABLE = {"GPU", "CPU", "GB", "MB", "KB", "TB", "GHz", "MHz",
                        "RAM", "SSD", "API", "HTTP", "URL", "JSON", "Redis",
                        "MySQL", "Python", "毫秒", "微秒", "纳秒", "分钟",
                        "小时", "千米", "厘米"}
_ASCII_TOKEN = re.compile(r"[0-9A-Za-z][0-9A-Za-z.\-/]*"
                          r"(?:[ ][0-9A-Za-z][0-9A-Za-z.\-/]*)*")


@dataclass
class SegmentConfig:
    max_chars_per_line: int = 18
    max_lines: int = 2
    min_duration: float = 0.8
    max_duration: float = 6.0
    pause_break: float = 0.4
    unbreakable: set[str] = field(default_factory=lambda: set(_DEFAULT_UNBREAKABLE))


def _atoms(spans, original: str):
    """CharSpan → 时间原子；无时间戳 span 文本拼入前原子（无前则拼后原子）。"""
    timed = []
    for s in spans:
        if s.t0 is not None and s.t1 is not None:
            timed.append({
                "text": original[s.orig_start:s.orig_end],
                "t0": s.t0, "t1": s.t1,
                "estimated": s.estimated, "review": s.needs_review,
                "orig": (s.orig_start, s.orig_end),
                "score": s.raw_score.value if s.raw_score else None,
                "chars": s.orig_end - s.orig_start,
            })
        elif timed:
            timed[-1]["text"] += original[s.orig_start:s.orig_end]
            timed[-1]["orig"] = (timed[-1]["orig"][0], s.orig_end)
            timed[-1]["review"] = timed[-1]["review"] or s.needs_review
        else:
            timed.append({
                "text": original[s.orig_start:s.orig_end], "t0": None,
                "t1": None, "estimated": s.estimated, "review": s.needs_review,
                "orig": (s.orig_start, s.orig_end),
                "score": None, "chars": s.orig_end - s.orig_start,
                "_lead": True,
            })
    # 开头无时间的悬挂原子并入第一个有时间的原子
    if timed and timed[0].get("_lead"):
        lead = timed.pop(0)
        if timed:
            timed[0]["text"] = lead["text"] + timed[0]["text"]
            timed[0]["orig"] = (lead["orig"][0], timed[0]["orig"][1])
    return [a for a in timed if a["t0"] is not None]


def _text_units(text: str, unbreakable: set[str]) -> list[str]:
    """行折叠单元：ASCII 连续串（含数字+空格+单位）整体，其余逐字符。"""
    units = []
    i = 0
    n = len(text)
    while i < n:
        m = _ASCII_TOKEN.match(text, i)
        if m:
            units.append(m.group())
            i = m.end()
        else:
            units.append(text[i])
            i += 1
    return units


def _wrap(text: str, cfg: SegmentConfig) -> tuple[list[str], bool]:
    """折行（≤max_lines 行，每行 ≤max_chars_per_line）；超宽返回 (lines, True)。"""
    units = _text_units(text, cfg.unbreakable)
    lines: list[str] = []
    cur = ""
    overwide = False
    for u in units:
        if len(cur) + len(u) > cfg.max_chars_per_line and cur:
            lines.append(cur)
            cur = ""
            if len(lines) == cfg.max_lines:
                break
        if len(u) > cfg.max_chars_per_line:
            overwide = True
        cur += u
    if cur or not lines:
        lines.append(cur)
    while len(lines) > cfg.max_lines:  # 溢出行并入末行并放行
        tail = lines.pop()
        overwide = True
        lines[-1] += tail
    return [l for l in lines], overwide


def _flush(group, index, cfg, next_start, issues) -> SubtitleCue:
    text = "".join(a["text"] for a in group)
    lines, overwide = _wrap(text, cfg)
    # 行尾空白在 SRT 块级 strip 下回读不一致（re-parse 校验会拒绝），
    # 显示文本规范化：去行尾空白（不触碰时间戳）
    lines = [l.rstrip() for l in lines]
    start = group[0]["t0"]
    end = group[-1]["t1"]
    if next_start is not None:
        end = min(end, next_start)
    total_chars = sum(a["chars"] for a in group)
    est_chars = sum(a["chars"] for a in group if a["estimated"])
    scores = [a["score"] for a in group if a["score"] is not None]
    cue = SubtitleCue(
        index=index, start=start, end=end, lines=lines,
        original_text=text,
        source_span=(group[0]["orig"][0], group[-1]["orig"][1]),
        quality=(sum(scores) / len(scores)) if scores else None,
        estimated_ratio=(est_chars / total_chars) if total_chars else 0.0,
        needs_review=any(a["review"] for a in group),
    )
    if overwide:
        issues.append(Issue("OVERWIDE", "warning", index,
                            f"cue {index} 含超宽不可拆分内容（{len(max(lines, key=len))} 字符），放行不破坏时间戳"))
    if end - start < cfg.min_duration:
        issues.append(Issue("TOO_SHORT", "warning", index,
                            f"cue {index} 时长 {end - start:.2f}s < {cfg.min_duration}s，不拉长时间戳"))
    return cue


def _split_oversized(group, cfg, issues, start_index):
    """超 max_chars/max_duration 的组在软断点/最大停顿/中点二次切分。"""
    max_chars = cfg.max_chars_per_line * cfg.max_lines
    total_chars = sum(a["chars"] for a in group)
    duration = group[-1]["t1"] - group[0]["t0"]
    if total_chars <= max_chars and duration <= cfg.max_duration:
        return [group]

    # 候选切点：子句标点结尾 > 组内最大停顿 > 最平衡字符中点
    best = None
    for k in range(1, len(group)):
        left_chars = sum(a["chars"] for a in group[:k])
        right_chars = total_chars - left_chars
        if left_chars < 4 or right_chars < 4:
            continue
        a, b = group[k - 1], group[k]
        clause = a["text"].rstrip().endswith(tuple(_CLAUSE_END))
        key = (2 if clause else 1, round(b["t0"] - a["t1"], 3),
               -abs(left_chars - right_chars))
        if best is None or key > best[0]:
            best = (key, k)
    if best is None:  # 无合法切点（组太小）→ 整组放行
        return [group]
    k = best[1]
    left, right = group[:k], group[k:]
    forced = (total_chars > max_chars or duration > cfg.max_duration)
    if forced:
        issues.append(Issue("FORCED_BREAK", "warning", start_index,
                            f"超长文本强制二次切分（{total_chars} 字符/{duration:.1f}s）"))
    return _split_oversized(left, cfg, issues, start_index) + \
        _split_oversized(right, cfg, issues, start_index)


def segment(spans, norm, audio_duration: float, cfg: SegmentConfig):
    """CharSpan → (SubtitleCue 列表, Issue 列表)。"""
    atoms = _atoms(spans, norm.original)
    issues: list[Issue] = []
    if not atoms:
        issues.append(Issue("NO_TIMED_CHARS", "warning", None,
                            "没有任何字符获得时间戳，无法切分"))
        return [], issues

    groups: list[list[dict]] = [[atoms[0]]]
    for a, b in zip(atoms, atoms[1:]):
        hard = a["text"].rstrip().endswith(tuple(_SENT_END))
        clause = a["text"].rstrip().endswith(tuple(_CLAUSE_END))
        pause = b["t0"] - a["t1"] > cfg.pause_break
        if hard or clause or pause:
            groups.append([b])
        else:
            groups[-1].append(b)

    split_groups: list[list[dict]] = []
    for g in groups:
        split_groups.extend(_split_oversized(g, cfg, issues, len(split_groups) + 1))

    cues: list[SubtitleCue] = []
    for i, g in enumerate(split_groups):
        next_start = split_groups[i + 1][0]["t0"] if i + 1 < len(split_groups) else None
        cues.append(_flush(g, i + 1, cfg, next_start, issues))
    return cues, issues
