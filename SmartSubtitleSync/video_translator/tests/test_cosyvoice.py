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


class TestReferenceAudioGeneration:
    """参考音频必须在事件循环内直 await（asyncio.run 嵌套循环必抛 RuntimeError → 永远回退 edge）。"""

    @pytest.fixture
    def engine(self):
        return CosyVoiceEngine(model_path="/tmp/fake_model", conda_env="test_env")

    @pytest.mark.asyncio
    async def test_reference_audio_awaited_in_loop(self, engine):
        saved = {}

        class FakeCommunicate:
            def __init__(self, text, voice):
                saved["text"] = text

            async def save(self, out):
                saved["save_awaited"] = True

        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="T", translated_text="测试"),
        ]
        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.communicate = AsyncMock(return_value=(
            b'COSYVOICE_DONE [{"index": 0, "output": "/tmp/test.wav"}]', b""))
        mock_proc.stdout = None
        mock_proc.stderr = None

        def _exists(self):
            return "prompt_ref" not in str(self)

        with patch.object(engine, "_check_available", return_value=True), \
             patch.object(Path, "exists", new=_exists), \
             patch("edge_tts.Communicate", FakeCommunicate), \
             patch("asyncio.create_subprocess_exec", return_value=mock_proc), \
             patch.object(engine, "_get_duration", return_value=4.0):
            result = await engine.synthesize(segments)

        assert saved.get("save_awaited") is True  # asyncio.run 版本下协程从未真正执行
        assert result[0].engine == "cosyvoice"
        assert result[0].adjusted_dur == 4.0  # cosyvoice 也必须记 adjusted_dur（Flag 才不空白）

    @pytest.mark.asyncio
    async def test_reference_audio_failure_falls_back(self, engine):
        fallback = MockFallbackEngine()
        engine.fallback = fallback

        class BoomCommunicate:
            def __init__(self, text, voice):
                pass

            async def save(self, out):
                raise RuntimeError("edge-tts down")

        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="T", translated_text="测试"),
        ]
        mock_proc = AsyncMock()
        mock_proc.returncode = 1
        mock_proc.communicate = AsyncMock(return_value=(b"", b"err"))
        mock_proc.stdout = None
        mock_proc.stderr = None

        with patch.object(engine, "_check_available", return_value=True), \
             patch.object(Path, "exists", return_value=False), \
             patch("edge_tts.Communicate", BoomCommunicate), \
             patch("asyncio.create_subprocess_exec", return_value=mock_proc):
            result = await engine.synthesize(segments)

        assert fallback.called_with is not None
        assert result[0].engine == "mock-fallback"

    @pytest.mark.asyncio
    async def test_missing_output_skipped(self, engine):
        """子进程漏掉某段输出时：跳过该段，不得把 Path('.') 当音频路径塞进结果。"""
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="T0", translated_text="测试零"),
            SubtitleSegment(index=1, start=5.0, end=10.0, text="T1", translated_text="测试一"),
        ]
        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.communicate = AsyncMock(return_value=(
            b'COSYVOICE_DONE [{"index": 0, "output": "/tmp/test.wav"}]', b""))
        mock_proc.stdout = None
        mock_proc.stderr = None

        with patch.object(Path, "exists", return_value=True), \
             patch.object(engine, "_check_available", return_value=True), \
             patch("asyncio.create_subprocess_exec", return_value=mock_proc), \
             patch.object(engine, "_get_duration", return_value=4.0):
            result = await engine.synthesize(segments)

        assert [r.segment_index for r in result] == [0]
        assert str(result[0].audio_path) != "."
