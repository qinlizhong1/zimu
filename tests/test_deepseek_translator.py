import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from video_translator.core.translator.deepseek import (
    DeepSeekTranslator,
    _build_segments_text,
    _parse_response,
    SYSTEM_PROMPT,
)
from video_translator.models.segment import SubtitleSegment


class TestBuildSegmentsText:
    def test_basic(self):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Hello"),
            SubtitleSegment(index=1, start=5.0, end=10.0, text="World"),
        ]
        text = _build_segments_text(segments)
        assert "[0] Hello" in text
        assert "[1] World" in text

    def test_empty(self):
        assert _build_segments_text([]) == ""


class TestParseResponse:
    def test_basic(self):
        text = "[0] 你好\n[1] 世界\n[2] 大家好"
        result = _parse_response(text, 3)
        assert result == ["你好", "世界", "大家好"]

    def test_extra_text_ignored(self):
        text = "Here are translations:\n[0] 你好\n[1] 世界"
        result = _parse_response(text, 2)
        assert result == ["你好", "世界"]

    def test_count_mismatch_fallback(self):
        text = "你好\n世界"
        result = _parse_response(text, 2)
        assert len(result) == 2

    def test_missing_segments_padded(self):
        text = "[0] Only one"
        result = _parse_response(text, 3)
        assert len(result) == 3
        assert result[0] == "Only one"
        assert result[1] == ""
        assert result[2] == ""

    def test_multiline_translation(self):
        text = "[0] Line one\ncontinues here\n[1] Second segment"
        result = _parse_response(text, 2)
        assert result[0] == "Line one\ncontinues here"
        assert result[1] == "Second segment"


class TestDeepSeekTranslator:
    @pytest.fixture
    def translator(self):
        return DeepSeekTranslator(api_key="sk-test")

    @pytest.fixture
    def segments(self):
        return [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Hello everyone"),
            SubtitleSegment(index=1, start=5.0, end=10.0, text="Welcome to the show"),
        ]

    @pytest.mark.asyncio
    async def test_translate_batch(self, translator, segments):
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="[0] 大家好\n[1] 欢迎收看节目"))
        ]

        with patch.object(translator.client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_response
            result = await translator.translate_batch(segments)

        assert len(result) == 2
        assert result[0].translated_text == "大家好"
        assert result[1].translated_text == "欢迎收看节目"

    @pytest.mark.asyncio
    async def test_empty_segments(self, translator):
        result = await translator.translate_batch([])
        assert result == []

    @pytest.mark.asyncio
    async def test_locked_segments_preserved(self, translator):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Auto", locked=False),
            SubtitleSegment(index=1, start=5.0, end=10.0, text="Locked", locked=True, translated_text="手动翻译"),
        ]

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="[0] 自动翻译\n[1] 新翻译"))
        ]

        with patch.object(translator.client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_response
            result = await translator.translate_batch(segments)

        assert result[0].translated_text == "自动翻译"
        assert result[1].translated_text == "手动翻译"  # locked, unchanged

    @pytest.mark.asyncio
    async def test_system_prompt_includes_rules(self, translator, segments):
        """Verify the system prompt contains key identity and translation rules."""
        assert "中英技术翻译专家" in SYSTEM_PROMPT
        assert "准确性优先" in SYSTEM_PROMPT
        assert "翻译腔" in SYSTEM_PROMPT

    @pytest.mark.asyncio
    async def test_api_call_uses_correct_params(self, translator, segments):
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="[0] A\n[1] B"))
        ]

        with patch.object(translator.client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_response
            await translator.translate_batch(segments)

            call_kwargs = mock_create.call_args.kwargs
            assert call_kwargs["model"] == "deepseek-chat"
            assert call_kwargs["temperature"] == 0.3
            assert call_kwargs["max_tokens"] == 4096
            assert len(call_kwargs["messages"]) == 2
            assert call_kwargs["messages"][0]["role"] == "system"
