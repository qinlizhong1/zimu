"""ASR 结果净化：对抗 Whisper 结尾"重复幻觉"与超媒体时长的时间戳。

确定性规则（发生在分段/翻译之前）：
1. 起点超出音频实际时长的行 → 丢弃（幻觉行常把时间戳伸出视频外）；
2. 终点超出音频时长的行 → 截到音频时长；截后不足 0.1s 的丢弃；
3. 归一化文本相同的相邻行 → 只保留第一处（结尾音乐/静音上的重复幻觉）。
"""
from __future__ import annotations

import re
import wave
from pathlib import Path

from video_translator.models.segment import RawSegment

_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def _norm(text: str) -> str:
    """小写 + 去标点空白，用于相邻行重复判定。"""
    return _NON_WORD.sub("", text.casefold())


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate() or 1)


def sanitize_segments(raw_segments: list[RawSegment],
                      audio_duration: float) -> tuple[list[RawSegment], dict]:
    """返回 (净化后段列表, 统计)。audio_duration<=0 时原样返回。

    超时长的行：截断后剩余不足原跨度 30% 或不足 0.1s → 视为幻觉整行丢弃；
    否则保留并截到音频时长（真实尾句只稍微越过媒体时长）。
    """
    stats = {"dropped_out_of_range": 0, "clamped": 0, "folded_duplicates": 0}
    if audio_duration <= 0:
        return raw_segments, stats

    out: list[RawSegment] = []
    for seg in raw_segments:
        if seg.start >= audio_duration - 0.05:
            stats["dropped_out_of_range"] += 1
            continue
        if seg.end > audio_duration:
            remain = audio_duration - seg.start
            if remain < 0.1 or remain < 0.3 * (seg.end - seg.start):
                stats["dropped_out_of_range"] += 1
                continue
            seg = seg.model_copy(update={"end": round(audio_duration, 3)})
            stats["clamped"] += 1
        if out and _norm(seg.text) == _norm(out[-1].text) and _norm(seg.text):
            stats["folded_duplicates"] += 1
            continue
        out.append(seg)
    return out, stats
