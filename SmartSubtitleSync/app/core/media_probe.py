"""媒体探测（spec §4 media_probe / §6.1 分级判断）。"""
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from app.core.timeline_validator import Issue
from app.utils.ffmpeg import ffprobe_bin


@dataclass
class VideoInfo:
    container_duration: float
    audio_duration: float
    video_duration: float
    width: int
    height: int
    fps: float
    audio_streams: int
    probe_raw: dict = field(default_factory=dict)


class ProbeError(Exception):
    ...


def probe(path: Path) -> VideoInfo:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"视频不存在: {path}")
    cmd = [ffprobe_bin(), "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise ProbeError(f"ffprobe 失败({proc.returncode}): {proc.stderr[:300]}")
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video = [s for s in streams if s.get("codec_type") == "video"]

    def dur(s):
        if "duration" in s:
            return float(s["duration"])
        tags = s.get("tags", {})
        return float(tags.get("DURATION", 0).rstrip("0123456789:") or 0) if tags else 0.0

    v0 = video[0] if video else {}
    num, den = (v0.get("r_frame_rate", "0/1").split("/") + ["1"])[:2]
    fps = float(num) / float(den) if float(den) else 0.0
    return VideoInfo(
        container_duration=float(data.get("format", {}).get("duration", 0.0)),
        audio_duration=dur(audio[0]) if audio else 0.0,
        video_duration=dur(v0) if v0 else 0.0,
        width=int(v0.get("width", 0)), height=int(v0.get("height", 0)),
        fps=fps, audio_streams=len(audio), probe_raw=data,
    )


# 音视频时长差异的分级阈值（秒）
HARD_DIFF_SEC = 10.0   # 超过此值且无法解释 → 警告 + 诊断（仍允许继续，由上层决策）
LEGAL_DIFF_SEC = 1.0   # 常见合法差异（片尾黑屏等）→ 仅提示


def check_audio_video(info: VideoInfo) -> list[Issue]:
    issues: list[Issue] = []
    if info.audio_streams == 0:
        issues.append(Issue("NO_AUDIO_STREAM", "error", None,
                            "视频没有音轨，无法进行语音对齐"))
        return issues
    if info.audio_duration <= 0.1:
        issues.append(Issue("BAD_AUDIO_DURATION", "error", None,
                            f"音频流时长异常: {info.audio_duration}s"))
        return issues
    diff = info.video_duration - info.audio_duration
    if abs(diff) >= HARD_DIFF_SEC:
        issues.append(Issue(
            "AV_DURATION_DIFF", "warning", None,
            f"音视频时长差异 {diff:.2f}s（容器 {info.container_duration:.2f}s / "
            f"音频 {info.audio_duration:.2f}s / 视频 {info.video_duration:.2f}s）。"
            "可能时间轴损坏或内容异常，请人工确认对齐结果"))
    elif abs(diff) >= LEGAL_DIFF_SEC:
        issues.append(Issue(
            "AV_DURATION_DIFF", "warning", None,
            f"音视频时长差异 {diff:.2f}s（常见于片尾黑屏），继续处理"))
    return issues
