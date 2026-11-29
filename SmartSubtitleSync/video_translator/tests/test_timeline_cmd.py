"""TTS 时间线 ffmpeg 命令构建：静音基底必须参与 amix（防 -shortest 截尾）。"""
from pathlib import Path

from video_translator.models.audio import TTSResult
from video_translator.models.segment import SubtitleSegment
from video_translator.services.pipeline_runner import _build_timeline_cmd


def _mk():
    segments = [
        SubtitleSegment(index=0, start=0.0, end=5.0, text="a"),
        SubtitleSegment(index=1, start=5.0, end=12.5, text="b"),
    ]
    tts = [
        TTSResult(segment_index=0, audio_path=Path("/tmp/edge_tts_0000.mp3"),
                  duration=4.0, engine="edge-tts"),
        TTSResult(segment_index=1, audio_path=Path("/tmp/edge_tts_0001.mp3"),
                  duration=6.0, engine="edge-tts"),
    ]
    return segments, tts


def _filter_complex(cmd):
    return cmd[cmd.index("-filter_complex") + 1]


class TestBuildTimelineCmd:
    def test_silence_base_mixed_into_amix(self):
        segments, tts = _mk()
        cmd = _build_timeline_cmd("ffmpeg", segments, tts, Path("/tmp/out.wav"))
        fc = _filter_complex(cmd)
        # 基底 [0:a] 必须参与 amix，否则时间线止于最后一段配音、-shortest 截掉片尾
        assert "[0:a]" in fc.split("amix")[0]
        assert "amix=inputs=3" in fc  # 基底 + 2 条 TTS

    def test_anullsrc_pads_full_duration(self):
        segments, tts = _mk()
        cmd = _build_timeline_cmd("ffmpeg", segments, tts, Path("/tmp/out.wav"))
        # anullsrc 时长 = 最大段尾 + 60，给整片垫底
        assert "anullsrc=r=16000:cl=mono:d=72.5" in " ".join(cmd)

    def test_no_tts_returns_none(self):
        segments, _ = _mk()
        assert _build_timeline_cmd("ffmpeg", segments, [], Path("/tmp/out.wav")) is None

    def test_orphan_tts_skipped_and_input_indices_renumbered(self):
        segments, tts = _mk()
        orphan = TTSResult(segment_index=99, audio_path=Path("/tmp/orphan.mp3"),
                           duration=1.0, engine="edge-tts")
        cmd = _build_timeline_cmd("ffmpeg", segments, [orphan] + tts, Path("/tmp/out.wav"))
        assert str(Path("/tmp/orphan.mp3")) not in " ".join(cmd)
        fc = _filter_complex(cmd)
        assert "[1:a]" in fc and "[2:a]" in fc
        assert cmd.count("-i") == 3  # anullsrc + 2 条有效 TTS
