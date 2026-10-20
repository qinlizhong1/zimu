from pathlib import Path
from video_translator.models.segment import SubtitleSegment


def parse_srt(path: Path) -> list[SubtitleSegment]:
    text = path.read_text(encoding="utf-8")
    blocks = text.strip().split("\n\n")
    segments = []
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        index = int(lines[0])
        times = lines[1].split(" --> ")
        start = _parse_srt_time(times[0])
        end = _parse_srt_time(times[1])
        text_content = "\n".join(lines[2:])
        segments.append(SubtitleSegment(index=index - 1, start=start, end=end, text=text_content))
    return segments


def export_srt(segments: list[SubtitleSegment], path: Path) -> None:
    lines = []
    for seg in segments:
        lines.append(str(seg.index + 1))
        lines.append(f"{_format_srt_time(seg.start)} --> {_format_srt_time(seg.end)}")
        lines.append(seg.translated_text or seg.text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _parse_srt_time(t: str) -> float:
    h, m, rest = t.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def _format_srt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
