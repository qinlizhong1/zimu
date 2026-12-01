from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest
from video_translator.core.asr.faster_whisper import FasterWhisperEngine


class TestFasterWhisperEngine:
    def test_default_model_name(self):
        engine = FasterWhisperEngine()
        assert engine.model_name == "large-v3-turbo"

    def test_custom_model_name(self):
        engine = FasterWhisperEngine(model_size="large-v3")
        assert engine.model_name == "large-v3"

    def test_model_not_loaded_on_init(self):
        engine = FasterWhisperEngine()
        assert engine._model is None

    @pytest.mark.asyncio
    async def test_transcribe_loads_model_once(self):
        engine = FasterWhisperEngine()

        mock_model = MagicMock()
        mock_segment = MagicMock()
        mock_segment.start = 0.0
        mock_segment.end = 2.5
        mock_segment.text = "  Hello world  "
        mock_segment.avg_logprob = -0.5
        mock_model.transcribe.return_value = (
            [mock_segment],
            MagicMock(language="en", language_probability=0.98),
        )

        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ) as mock_whisper_cls:
            result = await engine.transcribe(Path("/tmp/test.wav"))

        # Model should be created only once
        assert mock_whisper_cls.call_count == 1

        # Check result
        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 2.5
        assert result[0].text == "Hello world"
        # math.exp(-0.5) ≈ 0.607
        assert abs(result[0].confidence - 0.607) < 0.01

        # Second call should reuse cached model
        await engine.transcribe(Path("/tmp/test2.wav"))
        assert mock_whisper_cls.call_count == 1  # still 1

    @pytest.mark.asyncio
    async def test_transcribe_passes_language(self):
        engine = FasterWhisperEngine()

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            [],
            MagicMock(language="ja", language_probability=0.95),
        )

        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ):
            await engine.transcribe(Path("/tmp/test.wav"), language="ja")

        call_kwargs = mock_model.transcribe.call_args.kwargs
        assert call_kwargs["language"] == "ja"

    @pytest.mark.asyncio
    async def test_transcribe_multiple_segments(self):
        engine = FasterWhisperEngine()

        mock_segments = []
        for i in range(3):
            seg = MagicMock()
            seg.start = float(i * 5)
            seg.end = float(i * 5 + 4.5)
            seg.text = f"Sentence {i}."
            seg.avg_logprob = -0.3 - i * 0.1
            mock_segments.append(seg)

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            mock_segments,
            MagicMock(language="en", language_probability=0.99),
        )

        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ):
            result = await engine.transcribe(Path("/tmp/test.wav"))

        assert len(result) == 3
        assert result[0].start == 0.0
        assert result[1].start == 5.0
        assert result[2].start == 10.0
        assert result[2].text == "Sentence 2."

    @pytest.mark.asyncio
    async def test_transcribe_skips_degenerate_segments(self):
        """零/负时长行（VAD 边界偶发）必须丢弃，不得让 RawSegment 校验崩整轮。"""
        engine = FasterWhisperEngine()

        def _seg(start, end, text):
            s = MagicMock()
            s.start, s.end, s.text, s.avg_logprob = start, end, text, -0.4
            return s

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            [_seg(0.0, 2.5, " ok "),
             _seg(2.5, 2.5, " zero-dur "),
             _seg(3.0, 2.9, " negative "),
             _seg(4.0, 6.0, " ok2 ")],
            MagicMock(language="en", language_probability=0.99),
        )

        with patch("faster_whisper.WhisperModel", return_value=mock_model):
            result = await engine.transcribe(Path("/tmp/test.wav"))

        assert [r.text for r in result] == ["ok", "ok2"]

    @pytest.mark.asyncio
    async def test_transcribe_empty_audio(self):
        engine = FasterWhisperEngine()

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            [],
            MagicMock(language="en", language_probability=0.0),
        )

        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ):
            result = await engine.transcribe(Path("/tmp/empty.wav"))

        assert result == []

    @pytest.mark.asyncio
    async def test_transcribe_disables_condition_on_previous_text(self):
        """重复幻觉上游根因：condition_on_previous_text 默认 True 必须显式关。"""
        engine = FasterWhisperEngine()
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            [], MagicMock(language="en", language_probability=0.9))
        with patch("faster_whisper.WhisperModel", return_value=mock_model):
            await engine.transcribe(Path("/tmp/test.wav"))
        kw = mock_model.transcribe.call_args.kwargs
        assert kw["condition_on_previous_text"] is False
