from pathlib import Path
from unittest.mock import patch, AsyncMock, MagicMock
import pytest
from video_translator.core.tts.edge_tts import EdgeTTSEngine
from video_translator.models.segment import SubtitleSegment


class TestEdgeTTSEngine:
    @pytest.fixture
    def engine(self):
        return EdgeTTSEngine(data_dir=Path("/tmp/test_tts"))

    def test_default_voice(self):
        engine = EdgeTTSEngine()
        assert engine.voice == "zh-CN-XiaoxiaoNeural"

    def test_custom_voice(self):
        engine = EdgeTTSEngine(voice="zh-CN-YunxiNeural")
        assert engine.voice == "zh-CN-YunxiNeural"

    def test_speed_to_rate(self):
        engine = EdgeTTSEngine()
        assert engine._speed_to_rate(1.0) == "+0%"
        assert engine._speed_to_rate(1.2) == "+20%"
        assert engine._speed_to_rate(0.8) == "-20%"
        assert engine._speed_to_rate(1.5) == "+50%"

    def test_pitch_to_hz(self):
        engine = EdgeTTSEngine()
        assert engine._pitch_to_hz(0.0) == "+0Hz"
        assert engine._pitch_to_hz(10.0) == "+10Hz"
        assert engine._pitch_to_hz(-5.0) == "-5Hz"

    @pytest.mark.asyncio
    async def test_empty_segments(self, engine):
        result = await engine.synthesize([])
        assert result == []

    @pytest.mark.asyncio
    async def test_synthesize_single_segment(self, engine):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Hello", translated_text="你好"),
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ), patch.object(engine, "_get_duration", return_value=3.5):
            result = await engine.synthesize(segments)

        assert len(result) == 1
        assert result[0].segment_index == 0
        assert result[0].duration == 3.5
        assert result[0].engine == "edge-tts"

    @pytest.mark.asyncio
    async def test_synthesize_uses_translated_text(self, engine):
        segments = [
            SubtitleSegment(
                index=0, start=0.0, end=5.0,
                text="Hello", translated_text="你好世界",
            ),
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ) as mock_comm_cls, patch.object(engine, "_get_duration", return_value=2.0):
            await engine.synthesize(segments)

        # Verify the Chinese text is passed directly (no SSML wrapping)
        call_args = mock_comm_cls.call_args.kwargs
        assert call_args["text"] == "你好世界"

    @pytest.mark.asyncio
    async def test_synthesize_falls_back_to_original_text(self, engine):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Hello"),  # no translation
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ) as mock_comm_cls, patch.object(engine, "_get_duration", return_value=2.0):
            await engine.synthesize(segments)

        call_args = mock_comm_cls.call_args.kwargs
        assert call_args["text"] == "Hello"

    @pytest.mark.asyncio
    async def test_synthesize_with_speed_and_pitch(self, engine):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Test", translated_text="测试"),
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ) as mock_comm_cls, patch.object(engine, "_get_duration", return_value=2.0):
            await engine.synthesize(segments, speed=1.2, pitch=5.0)

        call_args = mock_comm_cls.call_args.kwargs
        assert call_args["rate"] == "+20%"
        assert call_args["pitch"] == "+5Hz"

    @pytest.mark.asyncio
    async def test_synthesize_multiple_segments(self, engine):
        segments = [
            SubtitleSegment(index=i, start=float(i*5), end=float(i*5+4), text=f"Seg{i}", translated_text=f"段落{i}")
            for i in range(3)
        ]

        mock_communicate = AsyncMock()
        mock_communicate.return_value.save = AsyncMock()

        with patch(
            "edge_tts.Communicate",
            return_value=mock_communicate,
        ), patch.object(engine, "_get_duration", return_value=3.0):
            result = await engine.synthesize(segments)

        assert len(result) == 3
        assert [r.segment_index for r in result] == [0, 1, 2]
        assert all(r.engine == "edge-tts" for r in result)
