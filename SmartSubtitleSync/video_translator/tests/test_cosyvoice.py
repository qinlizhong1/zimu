from pathlib import Path
from unittest.mock import patch, AsyncMock, MagicMock
import pytest
from video_translator.core.tts.cosyvoice import (
    CosyVoiceEngine, CosyVoiceUnavailable, _check_conda_env,
)
from video_translator.core.tts.base import TTSEngine
from video_translator.models.segment import SubtitleSegment
from video_translator.models.audio import TTSResult


class MockFallbackEngine(TTSEngine):
    def __init__(self):
        self.called_with = None

    async def synthesize(self, segments, voice="default", speed=1.0, pitch=0.0):
        self.called_with = {"segments": segments, "voice": voice, "speed": speed, "pitch": pitch}
        return [
            TTSResult(
                segment_index=seg.index,
                audio_path=Path(f"/tmp/fallback_{seg.index}.wav"),
                duration=2.0,
                engine="mock-fallback",
            )
            for seg in segments
        ]


class TestCheckCondaEnv:
    def test_no_conda(self):
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert _check_conda_env("nonexistent") is False

    def test_conda_available(self):
        mock = MagicMock()
        mock.returncode = 0
        with patch("subprocess.run", return_value=mock):
            assert _check_conda_env("cosyvoice") is True


class TestCosyVoiceEngine:
    @pytest.fixture
    def engine(self):
        return CosyVoiceEngine(model_path="/tmp/fake_model", conda_env="test_env")

    def test_model_path_expansion(self):
        engine = CosyVoiceEngine(model_path="~/test_models/cosyvoice")
        assert engine._model_path.endswith("test_models/cosyvoice")

    @pytest.mark.asyncio
    async def test_empty_segments(self):
        engine = CosyVoiceEngine()
        result = await engine.synthesize([])
        assert result == []

    @pytest.mark.asyncio
    async def test_model_not_found_falls_back(self, engine):
        fallback = MockFallbackEngine()
        engine.fallback = fallback

        with patch.object(Path, "exists", return_value=False):
            result = await engine.synthesize([
                SubtitleSegment(index=0, start=0.0, end=5.0, text="Test", translated_text="测试"),
            ])

        assert fallback.called_with is not None
        assert result[0].engine == "mock-fallback"

    @pytest.mark.asyncio
    async def test_raises_without_fallback(self, engine):
        with patch.object(Path, "exists", return_value=False):
            with pytest.raises(CosyVoiceUnavailable):
                await engine.synthesize([
                    SubtitleSegment(index=0, start=0.0, end=5.0, text="Test", translated_text="测试"),
                ])

    @pytest.mark.asyncio
    async def test_synthesize_via_subprocess(self, engine):
        """Test full synthesis via mocked subprocess (conda)."""
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Test", translated_text="测试内容"),
        ]

        with patch.object(Path, "exists", return_value=True), \
             patch.object(engine, "_check_available", return_value=True), \
             patch.object(engine, "_get_duration", return_value=4.2):

            # Mock subprocess
            mock_proc = AsyncMock()
            mock_proc.returncode = 0
            mock_proc.communicate = AsyncMock(return_value=(
                b'COSYVOICE_DONE [{"index": 0, "output": "/tmp/test.wav"}]',
                b"",
            ))
            mock_proc.stdout = None
            mock_proc.stderr = None

            with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
                result = await engine.synthesize(segments)

        assert len(result) == 1
        assert result[0].engine == "cosyvoice"
        assert result[0].duration == 4.2

    @pytest.mark.asyncio
    async def test_subprocess_failure_falls_back(self, engine):
        """Test that subprocess failure triggers fallback."""
        fallback = MockFallbackEngine()
        engine.fallback = fallback

        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Test", translated_text="测试"),
        ]

        with patch.object(Path, "exists", return_value=True), \
             patch.object(engine, "_check_available", return_value=True):

            mock_proc = AsyncMock()
            mock_proc.returncode = 1
            mock_proc.communicate = AsyncMock(return_value=(b"", b"error"))
            mock_proc.stdout = None
            mock_proc.stderr = None

            with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
                result = await engine.synthesize(segments)

        assert fallback.called_with is not None
        assert result[0].engine == "mock-fallback"
