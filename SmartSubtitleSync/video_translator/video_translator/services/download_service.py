from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from loguru import logger
from video_translator.utils.retry import async_retry


SUPPORTED_PLATFORMS = ["youtube", "bilibili", "twitter", "tiktok"]

_PLATFORM_ALIASES = {
    "youtube": ["youtube.com", "youtu.be"],
    "bilibili": ["bilibili.com"],
    "twitter": ["twitter.com", "x.com"],
    "tiktok": ["tiktok.com"],
}


def clean_url(url: str) -> str:
    """Remove backslash escapes from shell-copied URLs."""
    return url.replace("\\", "")


def detect_platform(url: str) -> str | None:
    url_lower = url.lower()
    for platform, domains in _PLATFORM_ALIASES.items():
        for domain in domains:
            if domain in url_lower:
                return platform
    return None


@async_retry(max_retries=3, base_delay=2.0, max_delay=30.0,
             retry_on=(OSError, IOError, ConnectionError, TimeoutError))
async def download_video(
    url: str,
    output_dir: Path,
    format_: str = "mp4",
    progress_callback: callable | None = None,
) -> dict:
    """Download a video from a supported platform using yt-dlp.

    Returns dict with keys: path, title, duration, platform
    """
    url = clean_url(url)

    platform = detect_platform(url)
    if platform is None:
        raise ValueError(
            f"Unsupported platform in URL: {url}. "
            f"Supported: {', '.join(SUPPORTED_PLATFORMS)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    def _progress_hook(d: dict) -> None:
        if progress_callback and d["status"] == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate", 0)
            downloaded = d.get("downloaded_bytes", 0)
            if total > 0:
                progress_callback(downloaded / total)

    ydl_opts = {
        "outtmpl": str(output_dir / "%(title)s.%(ext)s"),
        "merge_output_format": format_,
        "progress_hooks": [_progress_hook],
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "cookiesfrombrowser": ("chrome",),
        "js_runtimes": {"node": {}},
        "remote_components": ["ejs:github"],
    }

    logger.info(f"Downloading from {platform}: {url}")
    result = await asyncio.to_thread(_sync_download, url, ydl_opts, output_dir)

    logger.info(
        f"Download complete: {result['title']} "
        f"({result['duration']:.0f}s, {platform})"
    )
    return result


def _sync_download(url: str, ydl_opts: dict, output_dir: Path) -> dict:
    import yt_dlp

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    # yt-dlp may return a playlist; extract first entry if so
    if "entries" in info:
        entries = info["entries"]
        if not entries:
            raise RuntimeError("Playlist is empty — no video found")
        info = entries[0]

    # Use yt-dlp's own filename resolution
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        path = Path(ydl.prepare_filename(info))

    # Fallback: find newest file in output_dir
    if not path.exists():
        candidates = sorted(
            output_dir.iterdir(),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            path = candidates[0]
        else:
            raise RuntimeError(f"No file created in {output_dir} after download")

    # Rename to input.mp4
    target = output_dir / "input.mp4"
    if path != target:
        if target.exists():
            target.unlink()
        path.rename(target)
        path = target

    return {
        "path": path,
        "title": info.get("title", "unknown"),
        "duration": info.get("duration", 0),
        "platform": info.get("extractor_key", "unknown"),
    }
