"""Detect hardcoded subtitles by sampling frames and OCR-ing the bottom band.

Fail-safe by design: any error (missing OCR engine, failed frame extraction,
unreadable video) yields has_subtitles=False, so the compose pipeline falls
back to its current behavior.
"""
import asyncio
import json
import statistics
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from loguru import logger


@dataclass(frozen=True)
class SubtitleDetectionResult:
    has_subtitles: bool
    bbox: tuple[int, int, int, int] | None  # x, y, w, h in frame coordinates
    sampled_frames: int
    frames_with_text: int


def aggregate_frames(
    frame_boxes: list[list[tuple[int, int, int, int]]],
    frame_w: int,
    band_top_y: int,
    threshold: float = 0.6,
) -> SubtitleDetectionResult:
    """Aggregate per-frame OCR word boxes (band-local coords) into a detection.

    A word box qualifies as subtitle text if its horizontal center falls in the
    central 60% of the frame — rejects corner watermarks and channel logos.
    """
    qualifying: list[tuple[int, int, int, int]] = []
    frames_with_text = 0
    for boxes in frame_boxes:
        centered = [
            b for b in boxes
            if 0.2 * frame_w <= b[0] + b[2] / 2 <= 0.8 * frame_w
        ]
        if centered:
            frames_with_text += 1
            x0 = min(b[0] for b in centered)
            y0 = min(b[1] for b in centered)
            x1 = max(b[0] + b[2] for b in centered)
            y1 = max(b[1] + b[3] for b in centered)
            qualifying.append((x0, y0, x1 - x0, y1 - y0))

    total = len(frame_boxes)
    has = total > 0 and frames_with_text / total >= threshold
    if not has or not qualifying:
        return SubtitleDetectionResult(False, None, total, frames_with_text)

    bbox = tuple(int(statistics.median(c)) for c in zip(*qualifying))
    return SubtitleDetectionResult(
        True, (bbox[0], band_top_y + bbox[1], bbox[2], bbox[3]), total, frames_with_text,
    )


def merge_time_windows(segments, pad: float = 0.4, merge_gap: float = 0.8):
    """Build padded, merged (start, end) windows from subtitle segments."""
    intervals = sorted(
        (s.start - pad, s.end + pad) for s in segments if s.end > s.start
    )
    merged: list[list[float]] = []
    for start, end in intervals:
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def build_delogo_filter(
    bbox: tuple[int, int, int, int],
    windows: list[tuple[float, float]],
    pad: int = 6,
    frame_w: int | None = None,
    frame_h: int | None = None,
) -> str:
    """Build a delogo filter chain fragment covering the given time windows."""
    if not windows:
        return ""
    x, y, w, h = bbox[0] - pad, bbox[1] - pad, bbox[2] + 2 * pad, bbox[3] + 2 * pad
    if frame_w is not None and frame_h is not None:
        x = max(1, x)
        y = max(1, y)
        w = min(w, frame_w - 2 - x)
        h = min(h, frame_h - 2 - y)
    # av_expr 不支持 >= 中缀比较符，必须用 gte() 函数式（1429 多窗口崩溃根因）
    times = "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in windows)
    enable = times if len(windows) == 1 else f"gte({times},1)"
    return f"delogo=x={x}:y={y}:w={w}:h={h}:enable='{enable}'"


def save_cache(path: Path, result: SubtitleDetectionResult) -> None:
    path.write_text(json.dumps({
        "has_subtitles": result.has_subtitles,
        "bbox": list(result.bbox) if result.bbox else None,
        "sampled_frames": result.sampled_frames,
        "frames_with_text": result.frames_with_text,
    }), encoding="utf-8")


def load_cache(path: Path) -> SubtitleDetectionResult | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return SubtitleDetectionResult(
            has_subtitles=data["has_subtitles"],
            bbox=tuple(data["bbox"]) if data["bbox"] else None,
            sampled_frames=data["sampled_frames"],
            frames_with_text=data["frames_with_text"],
        )
    except Exception:
        return None


def _sample_times(segments, max_frames: int) -> list[float]:
    if not segments:
        return []
    n = min(max_frames, len(segments))
    step = len(segments) / n
    return [
        (segments[int(i * step)].start + segments[int(i * step)].end) / 2
        for i in range(n)
    ]


def _ocr_band_boxes(png: Path) -> list[tuple[int, int, int, int]]:
    import pytesseract
    from PIL import Image

    img = Image.open(png)
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config="--psm 6")
    boxes = []
    for text, conf, x, y, w, h in zip(
        data["text"], data["conf"], data["left"], data["top"], data["width"], data["height"],
    ):
        if text.strip() and int(conf) >= 60:
            boxes.append((x, y, w, h))
    return boxes


async def detect_hard_subtitles(
    ffmpeg: str,
    video: Path,
    segments,
    cache_path: Path | None = None,
    max_frames: int = 10,
    band_ratio: float = 0.2,
    threshold: float = 0.6,
) -> SubtitleDetectionResult:
    """Sample frames at segment midpoints, OCR the bottom band, decide."""
    if cache_path is not None:
        cached = load_cache(cache_path)
        if cached is not None:
            logger.info(f"Subtitle detection cached: has_subtitles={cached.has_subtitles}")
            return cached

    no_subs = SubtitleDetectionResult(False, None, 0, 0)
    times = _sample_times(segments, max_frames)
    if not times:
        return no_subs

    frame_w, frame_h = await probe_size(ffmpeg, video)
    if frame_w is None:
        return no_subs
    band_h = int(frame_h * band_ratio)
    band_top = frame_h - band_h

    frame_boxes: list[list[tuple[int, int, int, int]]] = []
    with tempfile.TemporaryDirectory(prefix="subdetect_") as tmp:
        png = Path(tmp) / "frame.png"
        for t in times:
            png.unlink(missing_ok=True)
            cmd = [
                ffmpeg, "-ss", f"{t:.2f}", "-i", str(video),
                "-vf", f"crop=iw:{band_h}:0:{band_top}",
                "-frames:v", "1", "-y", str(png),
            ]
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            await proc.communicate()
            if proc.returncode != 0 or not png.exists():
                frame_boxes.append([])
                continue
            try:
                frame_boxes.append(_ocr_band_boxes(png))
            except Exception as e:
                logger.warning(f"OCR failed on frame at {t:.1f}s: {e}")
                frame_boxes.append([])

    result = aggregate_frames(frame_boxes, frame_w, band_top, threshold)
    logger.info(
        f"Subtitle detection: {result.frames_with_text}/{result.sampled_frames} frames "
        f"with text → has_subtitles={result.has_subtitles}, bbox={result.bbox}"
    )
    if cache_path is not None:
        save_cache(cache_path, result)
    return result


async def probe_size(ffmpeg: str, video: Path) -> tuple[int | None, int | None]:
    ffprobe = Path(ffmpeg).parent / "ffprobe"
    try:
        proc = await asyncio.create_subprocess_exec(
            str(ffprobe), "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        out, _ = await proc.communicate()
        w, h = out.decode().strip().split(",")
        return int(w), int(h)
    except Exception as e:
        logger.warning(f"ffprobe failed: {e}")
        return None, None
