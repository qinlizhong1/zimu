"""PIL-based hard subtitle burner. No libass required — works with any FFmpeg."""
import subprocess
from pathlib import Path
from loguru import logger


# Font paths for Chinese text rendering (macOS)
_FONT_CANDIDATES = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]


def _find_font() -> str | None:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            return path
    return None


async def burn_subtitles_pil(
    ffmpeg: str,
    video: Path,
    segments,
    tts_audio: Path | None,
    output: Path,
) -> None:
    """Generate hard subtitles using PIL + FFmpeg overlay (no libass needed)."""
    from PIL import Image, ImageDraw, ImageFont

    font_path = _find_font()
    if font_path is None:
        raise RuntimeError("No Chinese font found. Install a CJK font or reinstall FFmpeg with libass.")

    # Get video dimensions via ffprobe
    width, height = await _get_video_size(ffmpeg, video)
    if width == 0:
        width, height = 1920, 1080

    logger.info(f"  Rendering {len(segments)} subtitle images ({width}x{height})")

    # Generate PNG per segment
    png_dir = output.parent / "_subtitle_pngs"
    png_dir.mkdir(exist_ok=True)

    font_size = max(28, int(height * 0.045))
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:
        font = ImageFont.load_default()

    png_paths = []
    for seg in segments:
        text = seg.translated_text or seg.text
        png_path = png_dir / f"sub_{seg.index:04d}.png"
        _render_subtitle_image(text, width, font, font_path, png_path)
        png_paths.append((seg, png_path))

    # Build FFmpeg filter complex
    filter_parts = []
    current_label = "0:v"
    next_label_idx = 0

    for i, (seg, png_path) in enumerate(png_paths):
        sub_label = f"s{next_label_idx}"
        next_label_idx += 1
        tmp_label = f"tmp{next_label_idx}"

        filter_parts.append(
            f"movie={png_path}[{sub_label}];"
            f"[{current_label}][{sub_label}]"
            f"overlay=(main_w-overlay_w)/2:main_h-overlay_h-60"
            f":enable='between(t\\,{seg.start}\\,{seg.end})'"
            f"[{tmp_label}]"
        )
        current_label = tmp_label

    vf = ";".join(filter_parts)

    # Build command
    if tts_audio and tts_audio.exists():
        # Replace original audio entirely with TTS Chinese audio
        cmd = [
            ffmpeg,
            "-i", str(video),
            "-i", str(tts_audio),
            "-filter_complex", vf,
            "-map", f"[{current_label}]",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-c:a", "aac",
            "-shortest",
            "-y", str(output),
        ]
    else:
        cmd = [
            ffmpeg,
            "-i", str(video),
            "-filter_complex", vf,
            "-map", f"[{current_label}]",
            "-c:v", "libx264",
            "-c:a", "aac",
            "-y", str(output),
        ]

    logger.info(f"  Running FFmpeg with {len(png_paths)} overlay(s)...")
    proc = await _run_async(cmd)
    _, stderr = await proc.communicate()

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg hard-sub failed: {stderr.decode()[-500:]}")

    # Cleanup temp PNGs (keep for debugging if fails)
    import shutil
    shutil.rmtree(png_dir, ignore_errors=True)


def _render_subtitle_image(
    text: str, video_width: int, font, font_path: str, output_path: Path,
) -> None:
    from PIL import Image, ImageDraw

    max_text_width = int(video_width * 0.80)
    wrapped = _wrap_text(text, font, max_text_width)
    line_count = len(wrapped)

    line_height = int(font.size * 1.4)
    padding_v = 14
    padding_h = 20
    text_block_width = min(
        int(max(draw_text_length(line, font) for line in wrapped)) + padding_h * 2,
        max_text_width + padding_h * 2,
    )

    img_width = video_width
    img_height = line_count * line_height + padding_v * 2

    img = Image.new("RGBA", (img_width, img_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Semi-transparent dark background bar spanning full width
    draw.rectangle(
        [(0, 0), (img_width, img_height)],
        fill=(0, 0, 0, 160),
    )

    # Draw text with outline shadow
    for i, line in enumerate(wrapped):
        y = padding_v + i * line_height
        x = (img_width - draw.textlength(line, font=font)) / 2

        # Shadow/outline (multiple passes for smooth edge)
        for dx, dy in [(-2, -2), (2, -2), (-2, 2), (2, 2), (-1, 0), (1, 0), (0, -1), (0, 1)]:
            draw.text((x + dx, y + dy), line, font=font, fill=(0, 0, 0, 220))

        # Main text: white
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255))

    img.save(str(output_path), "PNG")


def draw_text_length(text: str, font) -> float:
    """Get text length in pixels, with font compatibility fallback."""
    try:
        return font.getlength(text)
    except AttributeError:
        return font.getsize(text)[0]


def _wrap_text(text: str, font, max_width: int) -> list[str]:
    """Wrap text to fit within max_width pixels."""
    lines = []
    current = ""
    for char in text:
        test = current + char
        w = draw_text_length(test, font)
        if w > max_width and current:
            lines.append(current)
            current = char
        else:
            current = test
    if current:
        lines.append(current)
    return lines or [text]


async def _get_video_size(ffmpeg: str, video: Path) -> tuple[int, int]:
    """Get video width and height via ffprobe."""
    proc = await _run_async([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0",
        str(video),
    ])
    stdout, _ = await proc.communicate()
    parts = stdout.decode().strip().split(",")
    if len(parts) == 2:
        return int(parts[0]), int(parts[1])
    return 0, 0


async def _run_async(cmd: list[str]):
    return await __import__("asyncio").create_subprocess_exec(
        *cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
