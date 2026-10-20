import subprocess
from pathlib import Path


def build_extract_audio_cmd(
    ffmpeg_path: str, video_path: Path, output_path: Path, sample_rate: int = 16000
) -> list[str]:
    return [
        ffmpeg_path, "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", str(sample_rate), "-ac", "1",
        "-y", str(output_path),
    ]


def build_burn_subtitle_cmd(
    ffmpeg_path: str, video_path: Path, subtitle_path: Path,
    output_path: Path, codec: str = "h264",
) -> list[str]:
    codec_map = {"h264": "libx264", "h265": "libx265"}
    return [
        ffmpeg_path, "-i", str(video_path),
        "-vf", f"subtitles={subtitle_path}",
        "-c:v", codec_map.get(codec, "libx264"),
        "-c:a", "aac", "-y", str(output_path),
    ]


def build_compose_cmd(
    ffmpeg_path: str, video_path: Path, audio_paths: list[Path],
    output_path: Path, codec: str = "h264",
) -> list[str]:
    cmd = [ffmpeg_path]
    cmd.extend(["-i", str(video_path)])
    for ap in audio_paths:
        cmd.extend(["-i", str(ap)])
    cmd.extend(["-map", "0:v:0"])
    for i in range(len(audio_paths)):
        cmd.extend(["-map", f"{i+1}:a:0"])
    codec_map = {"h264": "libx264", "h265": "libx265"}
    cmd.extend(["-c:v", codec_map.get(codec, "libx264"), "-c:a", "aac"])
    cmd.extend(["-shortest", "-y", str(output_path)])
    return cmd


def extract_audio_duration(audio_path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
        capture_output=True, text=True,
    )
    return float(result.stdout.strip())
