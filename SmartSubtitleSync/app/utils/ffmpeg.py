"""ffmpeg/ffprobe 可执行解析。

PATH 里有就维持裸名（与历史行为一致，兼容故障注入测试）；PATH 缺失
（如 GUI 从 Finder/Dock 启动）时用配置 ffmpeg.bin 兜底——本机约定
ffmpeg-full（含 libass），常规 brew ffmpeg 不含。
"""
import shutil
from pathlib import Path

from app.utils.config import load_config


def _configured_bin() -> str:
    try:
        return str(load_config().ffmpeg.get("bin", "") or "")
    except Exception:  # noqa: BLE001 配置读不了按未配置处理
        return ""


def ffmpeg_bin() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    p = _configured_bin()
    if p and Path(p).exists():
        return p
    return "ffmpeg"


def ffprobe_bin() -> str:
    if shutil.which("ffprobe"):
        return "ffprobe"
    p = _configured_bin()
    if p:
        probe = Path(p).parent / "ffprobe"
        if probe.exists():
            return str(probe)
    return "ffprobe"
