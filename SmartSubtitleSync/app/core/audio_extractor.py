"""音频提取与临时目录管理（spec §6.1）。

外部程序一律 subprocess 参数列表；中文/空格/特殊字符路径安全。
"""
import subprocess
from pathlib import Path

from app.utils.ffmpeg import ffmpeg_bin


class ExtractError(Exception):
    ...


class TempWorkspace:
    """任务临时目录：正常退出 / 异常 / 取消都清理，keep 清单内文件保留。"""

    def __init__(self, base: Path, keep: tuple[str, ...] = ()):
        self.base = Path(base)
        self.keep = set(keep)

    def __enter__(self) -> Path:
        self.base.mkdir(parents=True, exist_ok=True)
        return self.base

    def __exit__(self, exc_type, exc, tb) -> None:
        for p in sorted(self.base.rglob("*"), reverse=True):
            if p.is_file() and p.name in self.keep:
                continue
            try:
                if p.is_file() or p.is_symlink():
                    p.unlink()
                elif p.is_dir():
                    p.rmdir()
            except OSError:
                pass
        try:
            self.base.rmdir()
        except OSError:
            pass


def extract_wav(video: Path, out_wav: Path, audio_index: int = 0) -> Path:
    """提取 16kHz 单声道 WAV 并校验基本属性。"""
    video, out_wav = Path(video), Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin(), "-y", "-i", str(video),
           "-vn", "-map", f"0:a:{audio_index}",
           "-ac", "1", "-ar", "16000", "-f", "wav", str(out_wav)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise ExtractError(f"音频提取失败({proc.returncode}): {proc.stderr[-400:]}")
    import soundfile as sf

    info = sf.info(str(out_wav))
    if info.samplerate != 16000 or info.channels != 1:
        raise ExtractError(f"输出音频不符合预期: sr={info.samplerate} "
                           f"ch={info.channels}")
    if info.frames / info.samplerate < 0.1:
        raise ExtractError(f"输出音频过短: {info.frames} 帧")
    return out_wav
