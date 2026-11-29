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


class TestBatchingAndCompleteness:
    """分批请求 + 缺段重试/报错（截断/漏译不得静默）。"""

    @pytest.fixture
    def translator(self):
        return DeepSeekTranslator(api_key="sk-test", batch_size=2)

    @staticmethod
    def _segments(n):
        return [
            SubtitleSegment(index=i, start=float(i * 5), end=float(i * 5 + 5),
                            text=f"Text {i}")
            for i in range(n)
        ]

    @pytest.mark.asyncio
    async def test_splits_into_batches_and_keeps_order(self, translator):
        import re as _re

        segs = self._segments(5)

        async def fake_create(**kwargs):
            body = kwargs["messages"][1]["content"]
            pairs = _re.findall(r"\[(\d+)\] Text (\d+)", body)
            global_idxs = [int(g) for _, g in pairs]
            content = "\n".join(f"[{i}] 译文{g}" for i, g in enumerate(global_idxs))
            resp = MagicMock()
            resp.choices = [MagicMock(message=MagicMock(content=content))]
            return resp

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)) as mock_create:
            result = await translator.translate_batch(segs)

        assert [s.translated_text for s in result] == [f"译文{i}" for i in range(5)]
        assert mock_create.await_count == 3  # 2+2+1

    @pytest.mark.asyncio
    async def test_incomplete_recovers_on_retry(self, translator):
        segs = self._segments(2)
        bad = MagicMock()
        bad.choices = [MagicMock(message=MagicMock(content="[0] 只有我"))]
        good = MagicMock()
        good.choices = [MagicMock(message=MagicMock(content="[0] 甲\n[1] 乙"))]

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=[bad, good])) as mock_create:
            result = await translator.translate_batch(segs)

        assert [s.translated_text for s in result] == ["甲", "乙"]
        assert mock_create.await_count == 2

    @pytest.mark.asyncio
    async def test_missing_translation_retried_then_raises(self, translator):
        segs = self._segments(2)
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content="[0] 只有我"))]

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(return_value=resp)) as mock_create:
            with pytest.raises(RuntimeError, match="\\[1\\]"):
                await translator.translate_batch(segs)

        assert mock_create.await_count == 2  # 首次 + 重试一次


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
