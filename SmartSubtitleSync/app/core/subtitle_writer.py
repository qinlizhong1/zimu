"""SRT 生成与复核（spec §10）。

写前 validate（硬错误 raise，不静默）；毫秒舍入近邻冲突 auto_fix +1ms
分离并记录；写出后 re-parse：(a) 再执行时间轴验证，(b) 逐字段比对，
仅允许毫秒舍入量级（≤1ms）差异。UTF-8、序号从 1 连续。
"""
import re
from pathlib import Path

from app.core.timeline_validator import (Issue, auto_fix_ms_rounding,
                                         validate)
from app.models.subtitle import SubtitleCue

_TIME_RE = re.compile(
    r"^(\d{2,}):(\d{2}):(\d{2})[,.](\d{3}) --> (\d{2,}):(\d{2}):(\d{2})[,.](\d{3})$")


def format_srt_time(t: float) -> str:
    if t < 0:
        raise ValueError(f"负时间戳不可格式化: {t}")
    ms = round(t * 1000)
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _parse_time(srt_time: str) -> float:
    m = re.fullmatch(r"(\d{2,}):(\d{2}):(\d{2})[,.](\d{3})", srt_time.strip())
    if not m:
        raise ValueError(f"非法 SRT 时间: {srt_time!r}")
    h, mi, s, ms = (int(g) for g in m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000.0


def parse_srt(path: Path) -> list[SubtitleCue]:
    """解析 SRT → SubtitleCue（source_span 等编辑器字段以占位值填充）。"""
    content = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")
    cues: list[SubtitleCue] = []
    blocks = [b for b in re.split(r"\n\s*\n", content.strip()) if b.strip()]
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 2 or not lines[0].strip().isdigit():
            raise ValueError(f"非法 SRT 块: {block[:50]!r}")
        m = _TIME_RE.match(lines[1].strip())
        if not m:
            raise ValueError(f"非法时间行: {lines[1]!r}")
        start = _parse_time(lines[1].split("-->")[0])
        end = _parse_time(lines[1].split("-->")[1])
        text_lines = [l for l in lines[2:] if l.strip() != ""]
        text = "\n".join(text_lines) if text_lines else ""
        cues.append(SubtitleCue(
            index=int(lines[0].strip()), start=start, end=end,
            lines=text_lines, original_text=text, source_span=(0, len(text)),
            quality=None, estimated_ratio=0.0, needs_review=False))
    if not cues:
        raise ValueError("SRT 无有效字幕块")
    return cues


def write_srt(cues: list[SubtitleCue], path: Path,
              media_duration: float = float("inf")) -> list[Issue]:
    """写出 SRT 并复核。返回警告/修复 Issue；硬错误 raise 不写文件。"""
    if not cues:
        raise ValueError("无字幕可写出")

    rep = validate(cues, media_duration)
    if rep.errors:
        raise ValueError("时间轴硬错误，拒绝写出: "
                         + "; ".join(e.message for e in rep.errors))
    auto_fix_ms_rounding(cues, rep)

    parts: list[str] = []
    for c in cues:
        parts.append(f"{c.index}\n"
                     f"{format_srt_time(c.start)} --> {format_srt_time(c.end)}\n"
                     + "\n".join(c.lines) + "\n")
    Path(path).write_text("\n".join(parts), encoding="utf-8")

    # re-parse 复核：字段一致（允许毫秒舍入差）+ 二次时间轴验证
    back = parse_srt(path)
    if len(back) != len(cues):
        raise RuntimeError(f"re-parse 数量不一致: {len(cues)} → {len(back)}")
    for a, b in zip(cues, back):
        if a.index != b.index or a.lines != b.lines:
            raise RuntimeError(f"cue {a.index} re-parse 内容不一致")
        if abs(a.start - b.start) > 0.0011 or abs(a.end - b.end) > 0.0011:
            raise RuntimeError(
                f"cue {a.index} re-parse 时间差异超毫秒舍入量级: "
                f"({a.start:.4f},{a.end:.4f}) → ({b.start:.4f},{b.end:.4f})")
    rep2 = validate(back, media_duration)
    if rep2.errors:
        raise RuntimeError("re-parse 后出现硬错误: "
                           + "; ".join(e.message for e in rep2.errors))

    issues = list(rep2.warnings)
    for f in rep.fixes:
        issues.append(Issue(f["code"], "warning", f["cue"],
                            f"cue {f['cue']} 毫秒舍入冲突修复 "
                            f"{f['before']:.4f}s → {f['after']:.4f}s"))
    return issues
