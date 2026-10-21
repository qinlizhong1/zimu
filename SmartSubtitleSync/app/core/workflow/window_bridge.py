"""步骤③桥接：v2 配音窗口（<stem>_zh.json）→ 切分器输入（设计 §6.2）。

时间语义：窗口 [t0,t1] 是配音事实；段内字符时间按窗口比例分布
（estimated=True + window-char-proportional），段边界为硬边界——
段首 cue 恰起于 t0、段尾 cue 恰止于 t1，段间天然不重叠。
"""
import json
from dataclasses import dataclass
from pathlib import Path

from app.core.script_normalizer import normalize
from app.core.subtitle_segmenter import SegmentConfig, segment
from app.core.timeline_validator import Issue
from app.core.workflow.v2_runner import WorkflowError
from app.models.alignment import CharSpan
from app.models.subtitle import SubtitleCue


@dataclass
class WindowSegment:
    index: int
    t0: float
    t1: float
    text: str  # 定稿译文


def load_window_segments(zh_json: Path) -> list[WindowSegment]:
    """读 <stem>_zh.json；窗口倒序/重叠 → WorkflowError（不静默）。"""
    rows = json.loads(Path(zh_json).read_text(encoding="utf-8"))
    segs = [WindowSegment(int(r["index"]), float(r["start"]), float(r["end"]),
                          r.get("translation") or "")
            for r in rows]
    segs.sort(key=lambda s: s.t0)
    for a, b in zip(segs, segs[1:]):
        if b.t0 < a.t1 or b.t1 <= b.t0 or a.t1 <= a.t0:
            raise WorkflowError(
                f"配音窗口时间倒序/重叠（段 {a.index} [{a.t0:.2f},{a.t1:.2f}] "
                f"与段 {b.index} [{b.t0:.2f},{b.t1:.2f}]），请检查 _zh.json")
    return segs


def _window_spans(win: WindowSegment):
    """段内逐字 CharSpan：时间按窗口比例分布（推导时间，显式标记）。"""
    norm = normalize(win.text)
    n = len(norm.normalized)
    dur = win.t1 - win.t0
    spans = []
    for i in range(n):
        o0, o1 = norm.orig_range_of(i, i + 1)
        spans.append(CharSpan(
            orig_start=o0, orig_end=o1,
            t0=win.t0 + dur * (i / n if n else 0),
            t1=win.t0 + dur * ((i + 1) / n if n else 0),
            method="tts_window", estimated=True,
            estimate_strategy="window-char-proportional"))
    return norm, spans


def cues_from_windows(windows: list[WindowSegment], audio_duration: float,
                      cfg: SegmentConfig,
                      span_fn=None) -> tuple[list[SubtitleCue], list[Issue]]:
    """逐段切分（段边界=硬断点），拼接重编号；空译文段跳过并记 Issue。

    span_fn(win) -> (norm, spans) 可注入真实对齐 span（配音强制对齐）；
    默认 _window_spans 比例估算。窗口结束统一夹到媒体时长（配音成片
    可能比 ASR 窗口短几十毫秒），clamp 留痕（spec §10：自动修复记录
    前后值）；夹后无效的窗口跳过。
    """
    cues: list[SubtitleCue] = []
    issues: list[Issue] = []
    for win in windows:
        if audio_duration > 0 and win.t1 > audio_duration:
            if win.t0 >= audio_duration:
                issues.append(Issue(
                    "WINDOW_OUT_OF_MEDIA", "warning", None,
                    f"段 {win.index} 窗口 [{win.t0:.3f},{win.t1:.3f}]s 完全"
                    f"超出媒体时长 {audio_duration:.3f}s，已跳过"))
                continue
            issues.append(Issue(
                "WINDOW_END_CLAMPED", "warning", None,
                f"段 {win.index} 窗口结束 {win.t1:.3f}s → "
                f"{audio_duration:.3f}s（媒体时长）"))
            win = WindowSegment(win.index, win.t0, audio_duration, win.text)
        if not win.text.strip():
            issues.append(Issue("EMPTY_TRANSLATION", "warning", None,
                                f"段 {win.index} 译文为空，已跳过（不伪造字幕）"))
            continue
        norm, spans = span_fn(win) if span_fn is not None else _window_spans(win)
        if not spans:
            continue
        seg_cues, seg_issues = segment(spans, norm, audio_duration, cfg)
        cues.extend(seg_cues)
        issues.extend(seg_issues)
    for i, c in enumerate(cues, start=1):
        c.index = i
    return cues, issues
