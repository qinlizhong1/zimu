from pathlib import Path
from video_translator.utils.ffmpeg_utils import (
    build_extract_audio_cmd, build_burn_subtitle_cmd, build_compose_cmd,
)


class TestFFmpegUtils:
    def test_extract_audio_cmd(self):
        cmd = build_extract_audio_cmd(
            "/opt/homebrew/bin/ffmpeg",
            Path("/tmp/video.mp4"),
            Path("/tmp/audio.wav"),
        )
        assert cmd[0] == "/opt/homebrew/bin/ffmpeg"
        assert "-vn" in cmd
        assert str(Path("/tmp/video.mp4")) in cmd

    def test_burn_subtitle_cmd(self):
        cmd = build_burn_subtitle_cmd(
            "/opt/homebrew/bin/ffmpeg",
            Path("/tmp/video.mp4"),
            Path("/tmp/sub.srt"),
            Path("/tmp/out.mp4"),
        )
        assert "-c:v" in cmd

    def test_compose_cmd(self):
        cmd = build_compose_cmd(
            "/opt/homebrew/bin/ffmpeg",
            Path("/tmp/video.mp4"),
            [Path("/tmp/tts_0.wav"), Path("/tmp/tts_1.wav")],
            Path("/tmp/out.mp4"),
        )
        assert "-map" in cmd
        assert "-shortest" in cmd
