from pathlib import Path

from video_translator.services.pipeline_runner import (
    _default_band_bbox,
    _replace_audio_cmd,
)


class TestReplaceAudioCmd:
    VIDEO = Path("/tmp/video.mp4")
    TTS = Path("/tmp/tts.wav")
    OUT = Path("/tmp/out.mp4")
    FF = "/opt/homebrew/bin/ffmpeg"

    def test_without_filter_has_no_vf(self):
        cmd = _replace_audio_cmd(self.FF, self.VIDEO, self.TTS, self.OUT, video_filters="")
        assert "-vf" not in cmd
        assert "-map" in cmd and "1:a:0" in cmd

    def test_with_filter_includes_vf(self):
        vf = "delogo=x=100:y=800:w=600:h=80:enable='between(t,0.000,5.000)'"
        cmd = _replace_audio_cmd(self.FF, self.VIDEO, self.TTS, self.OUT, video_filters=vf)
        i = cmd.index("-vf")
        assert cmd[i + 1] == vf
        assert "-map" in cmd and "1:a:0" in cmd

    def test_no_tts_audio_single_input(self):
        cmd = _replace_audio_cmd(self.FF, self.VIDEO, None, self.OUT, video_filters="")
        assert str(self.TTS) not in cmd
        assert "1:a:0" not in cmd


class TestDefaultBandBBox:
    def test_1080p_band(self):
        # Centered 80% width strip near the bottom of the frame
        assert _default_band_bbox(1920, 1080) == (192, 951, 1536, 108)

    def test_bbox_stays_inside_frame(self):
        for w, h in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]:
            x, y, bw, bh = _default_band_bbox(w, h)
            assert 1 <= x and 1 <= y
            assert x + bw <= w - 2
            assert y + bh <= h - 2
