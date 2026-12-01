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


class TestNoLengthLimit:
    """长度预算已移除（实测压缩伤质量）：长译文直接接受、单次调用、无预算标注。"""

    @pytest.mark.asyncio
    async def test_long_translation_accepted_without_retry(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False)
        seg = SubtitleSegment(index=0, start=0.0, end=10.0, text="Hello world")
        prompts = []

        def resp(content):
            r = MagicMock()
            r.choices = [MagicMock(message=MagicMock(content=content))]
            return r

        async def fake_create(**kwargs):
            prompts.append(kwargs["messages"][1]["content"])
            return resp("[0] " + "长" * 120)

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)) as mc:
            await translator.translate_batch([seg])

        assert mc.await_count == 1            # 超长不再触发压缩重译
        assert len(seg.translated_text) == 120
        assert "over_budget_final" not in translator.stats
        assert "(≤" not in prompts[0]         # prompt 不带字数标注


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
        return DeepSeekTranslator(api_key="sk-test", batch_size=2, review=False)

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
        return DeepSeekTranslator(api_key="sk-test", review=False)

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


class TestGlossaryAndContext:
    """术语表 + 视频标题 + 跨批尾衔接进 prompt。"""

    @pytest.mark.asyncio
    async def test_glossary_and_title_in_prompt(self):
        translator = DeepSeekTranslator(api_key="sk-test")
        seg = SubtitleSegment(index=0, start=0.0, end=10.0, text="The page table maps pages.")
        prompts = []

        def resp(content):
            r = MagicMock()
            r.choices = [MagicMock(message=MagicMock(content=content))]
            return r

        async def fake_create(**kwargs):
            prompts.append(kwargs["messages"][1]["content"])
            return resp("[0] 页表把页映射起来")

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch(
                [seg], glossary={"page table": "页表"}, video_title="操作系统公开课")

        assert "page table → 页表" in prompts[0]
        assert "操作系统公开课" in prompts[0]

    @pytest.mark.asyncio
    async def test_recent_pairs_carried_to_next_batch(self):
        translator = DeepSeekTranslator(api_key="sk-test", batch_size=3, review=False)
        segs = [SubtitleSegment(index=i, start=float(i * 10), end=float(i * 10 + 10),
                                text=f"Text {i}") for i in range(7)]
        prompts = []

        def resp(content):
            r = MagicMock()
            r.choices = [MagicMock(message=MagicMock(content=content))]
            return r

        async def fake_create(**kwargs):
            body = kwargs["messages"][1]["content"]
            prompts.append(body)
            import re as _re
            idxs = [int(g) for _, g in _re.findall(r"\[(\d+)\] Text (\d+)", body)]
            return resp("\n".join(f"[{i}] 译文{g}" for i, g in enumerate(idxs)))

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch(segs)

        assert len(prompts) == 3  # 3+3+1
        # 第二批 prompt 带第一批末尾 2 段的原文/译文对（衔接用），不带首批首段
        assert "Text 1" in prompts[1] and "译文1" in prompts[1]
        assert "Text 2" in prompts[1] and "译文2" in prompts[1]
        assert "Text 0" not in prompts[1]

    def test_load_glossary_reads_yaml(self, tmp_path):
        from video_translator.core.translator.deepseek import load_glossary
        p = tmp_path / "glossary.yaml"
        p.write_text("page table: 页表\ncache line: 缓存行\n", encoding="utf-8")
        assert load_glossary(p) == {"page table": "页表", "cache line": "缓存行"}

    def test_load_glossary_missing_file_empty(self, tmp_path):
        from video_translator.core.translator.deepseek import load_glossary
        assert load_glossary(tmp_path / "nope.yaml") == {}


class TestReviewPass:
    """两遍审校：稀疏修订应用、失败保原译、可配置关闭。"""

    @staticmethod
    def _resp(content):
        r = MagicMock()
        r.choices = [MagicMock(message=MagicMock(content=content))]
        return r

    @pytest.mark.asyncio
    async def test_review_revisions_applied_sparse(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=True)
        segs = [
            SubtitleSegment(index=0, start=0.0, end=10.0, text="Hello"),
            SubtitleSegment(index=1, start=10.0, end=20.0, text="World"),
        ]
        prompts = []

        async def fake_create(**kwargs):
            prompts.append(kwargs["messages"][1]["content"])
            if len(prompts) == 1:
                return self._resp("[0] 你好\n[1] 世界")
            return self._resp('[{"i": 1, "t": "世间万物（修订）"}]')

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)) as mc:
            await translator.translate_batch(segs)

        assert mc.await_count == 2  # 翻译 + 审校
        assert segs[0].translated_text == "你好"      # 未列出 → 保持
        assert segs[1].translated_text == "世间万物（修订）"
        assert translator.stats["review_changed"] == 1
        assert "审校" in prompts[1] or "修订" in prompts[1]

    @pytest.mark.asyncio
    async def test_review_failure_keeps_originals(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=True)
        segs = [SubtitleSegment(index=0, start=0.0, end=10.0, text="Hello")]

        async def fake_create(**kwargs):
            if "messages" in kwargs and len(kwargs["messages"]) == 2:
                # 第二次（审校）抛错：保原译不阻断
                if getattr(fake_create, "calls", 0) == 1:
                    raise RuntimeError("api down")
                fake_create.calls = 1
                return self._resp("[0] 你好")
            return self._resp("[0] 你好")

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch(segs)

        assert segs[0].translated_text == "你好"

    @pytest.mark.asyncio
    async def test_review_disabled_single_call(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False)
        segs = [SubtitleSegment(index=0, start=0.0, end=10.0, text="Hello")]

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(return_value=self._resp("[0] 你好"))) as mc:
            await translator.translate_batch(segs)

        assert mc.await_count == 1


class TestReviewRobustness:
    """审校遍可观测性与逐项防御。"""

    @staticmethod
    def _resp(content):
        r = MagicMock()
        r.choices = [MagicMock(message=MagicMock(content=content))]
        return r

    @pytest.mark.asyncio
    async def test_review_stats_attempted_and_success(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=True)
        segs = [SubtitleSegment(index=0, start=0.0, end=10.0, text="Hello")]
        calls = {"n": 0}

        async def fake_create(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return self._resp("[0] 你好")
            return self._resp("[]")  # 审校：无需修改

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch(segs)

        assert translator.stats["review_changed"] == 0
        assert translator.stats["review_attempted"] is True
        assert translator.stats["review_error"] == ""

    @pytest.mark.asyncio
    async def test_review_failure_records_error(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=True)
        segs = [SubtitleSegment(index=0, start=0.0, end=10.0, text="Hello")]
        calls = {"n": 0}

        async def fake_create(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return self._resp("[0] 你好")
            raise RuntimeError("api down")

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch(segs)

        assert segs[0].translated_text == "你好"      # 保原译
        assert translator.stats["review_attempted"] is True
        assert "api down" in translator.stats["review_error"]

    @pytest.mark.asyncio
    async def test_review_disabled_not_attempted(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False)
        segs = [SubtitleSegment(index=0, start=0.0, end=10.0, text="Hello")]
        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(return_value=self._resp("[0] 你好"))):
            await translator.translate_batch(segs)
        assert translator.stats["review_attempted"] is False

    @pytest.mark.asyncio
    async def test_review_non_dict_items_skipped(self):
        """数组里混入非 dict 项：跳过该项，有效修订不整体丢弃。"""
        translator = DeepSeekTranslator(api_key="sk-test", review=True)
        segs = [
            SubtitleSegment(index=0, start=0.0, end=10.0, text="Hello"),
            SubtitleSegment(index=1, start=10.0, end=20.0, text="World"),
        ]
        calls = {"n": 0}

        async def fake_create(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return self._resp("[0] 你好\n[1] 世界")
            return self._resp('[{"i": 0, "t": "修订零"}, "garbage"]')

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch(segs)

        assert segs[0].translated_text == "修订零"      # 有效修订仍生效
        assert segs[1].translated_text == "世界"
        assert translator.stats["review_changed"] == 1


class TestTranslationHygiene:
    """P1-2/P1-3：markdown 禁令与剥离、审校扩权（错别字/语域/一致性）。"""

    def test_system_prompt_bans_markdown(self):
        assert "markdown" in SYSTEM_PROMPT and "emoji" in SYSTEM_PROMPT

    def test_review_prompt_covers_typos_and_register(self):
        from video_translator.core.translator.deepseek import REVIEW_SYSTEM_PROMPT
        assert "错别字" in REVIEW_SYSTEM_PROMPT
        assert "口播" in REVIEW_SYSTEM_PROMPT
        assert "人名" in REVIEW_SYSTEM_PROMPT

    def test_strip_markdown(self):
        from video_translator.core.translator.deepseek import strip_markdown
        assert strip_markdown("用 `claude mcp` 命令") == "用 claude mcp 命令"
        assert strip_markdown("**重点**内容") == "重点内容"
        assert strip_markdown('<div class="x">内容</div>') == "内容"
        assert strip_markdown("## 标题行\n正文") == "标题行\n正文"
        assert strip_markdown("x < 5 且 3*4") == "x < 5 且 3*4"  # 合法符号不误伤

    @pytest.mark.asyncio
    async def test_translation_output_stripped(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False)
        seg = SubtitleSegment(index=0, start=0.0, end=10.0, text="run echo")
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content="[0] 用 `echo` 命令"))]
        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(return_value=resp)):
            await translator.translate_batch([seg])
        assert seg.translated_text == "用 echo 命令"

    @pytest.mark.asyncio
    async def test_translation_locked_segment_not_stripped(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False)
        seg = SubtitleSegment(index=0, start=0.0, end=10.0, text="x",
                              locked=True, translated_text="**保留**")
        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(return_value=self._resp("[0] 翻译"))) as mc:
            await translator.translate_batch([seg])
        assert mc.await_count == 0  # 全 locked 批零请求（TM 种子也不用送）
        assert seg.translated_text == "**保留**"          # 人工定稿不动

    @pytest.mark.asyncio
    async def test_review_can_fix_register(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=True)
        seg = SubtitleSegment(index=0, start=0.0, end=10.0, text="However it fails")
        calls = {"n": 0}

        async def fake_create(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return self._resp("[0] 然而，这里有问题")
            return self._resp('[{"i": 0, "t": "但这里有问题"}]')

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch([seg])
        assert seg.translated_text == "但这里有问题"
        assert translator.stats["review_changed"] == 1

    @staticmethod
    def _resp(content):
        r = MagicMock()
        r.choices = [MagicMock(message=MagicMock(content=content))]
        return r


class TestRegisterRules:
    """P1-1：生成侧口播语域规则进 SYSTEM_PROMPT。"""

    def test_system_prompt_has_register_rules(self):
        for kw in ("口播", "承前省略", "段首连接词", "口癖"):
            assert kw in SYSTEM_PROMPT, kw


class TestSemanticBatching:
    """语义分批：段间 gap 大于阈值且批已达最小规模时切批。"""

    @pytest.mark.asyncio
    async def test_gap_splits_batches(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False,
                                        batch_size=10, semantic_gap=1.5)
        # 5 段连续（gap 0.2）+ 第 6 段 gap 5s：达到最小批规模后按话题切批
        segs = [SubtitleSegment(index=k, start=k * 10.2, end=k * 10.2 + 10,
                                text=f"S{k}") for k in range(5)]
        segs.append(SubtitleSegment(index=5, start=56.0, end=66.0, text="NEW"))
        prompts = []

        async def fake_create(**kwargs):
            body = kwargs["messages"][1]["content"]
            prompts.append(body)
            import re as _re
            lines = [ln for ln in body.splitlines() if ln.startswith("[")]
            return self._r("\n".join(
                f"[{i}] 译{i}" for i in range(len(lines))))

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch(segs)
        assert len(prompts) == 2
        assert "S4" in prompts[0] and "NEW" not in prompts[0]
        assert "NEW" in prompts[1]

    @staticmethod
    def _r(content):
        r = MagicMock()
        r.choices = [MagicMock(message=MagicMock(content=content))]
        return r


class TestTranslationMemory:
    """翻译记忆：同英文句复用译文，只翻一次。"""

    @pytest.mark.asyncio
    async def test_duplicate_text_single_call(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False,
                                        batch_size=2, semantic_gap=None)
        segs = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Same sentence here"),
            SubtitleSegment(index=1, start=10.0, end=15.0, text="Other text"),
            SubtitleSegment(index=2, start=20.0, end=25.0, text="Same sentence here"),
        ]
        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(return_value=self._r2(
                              "[0] 同句译零\n[1] 别句译一"))) as mc:
            await translator.translate_batch(segs)
        assert mc.await_count == 1                   # 重复句未二次请求
        assert segs[0].translated_text == segs[2].translated_text == "同句译零"
        assert translator.stats["tm_reused"] == 1

    @staticmethod
    def _r2(content):
        r = MagicMock()
        r.choices = [MagicMock(message=MagicMock(content=content))]
        return r


class TestAccuracyGates:
    """三闸门：术语遵从（自动重译）、数字保真（标记）。"""

    @pytest.mark.asyncio
    async def test_glossary_violation_triggers_retry(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False,
                                        batch_size=10, semantic_gap=None)
        seg = SubtitleSegment(index=0, start=0.0, end=10.0,
                              text="The page table maps pages.")
        calls = {"n": 0}

        async def fake_create(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return self._r3("[0] 页面表格把页映射起来")   # 未用术语
            return self._r3('[{"i": 0, "t": "页表把页映射起来"}]')  # 重译合规

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch(
                [seg], glossary={"page table": "页表"})
        assert seg.translated_text == "页表把页映射起来"
        assert translator.stats["glossary_fixed"] == 1
        assert translator.stats["glossary_violations"] == []

    @pytest.mark.asyncio
    async def test_glossary_keep_english_no_retry(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False,
                                        batch_size=10, semantic_gap=None)
        seg = SubtitleSegment(index=0, start=0.0, end=10.0,
                              text="The TLB caches translations.")
        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(return_value=self._r3("[0] TLB 缓存翻译"))) as mc:
            await translator.translate_batch([seg], glossary={"TLB": "TLB"})
        assert mc.await_count == 1                   # 合规不重译
        assert translator.stats["glossary_fixed"] == 0

    def test_number_fidelity_flag(self):
        from video_translator.core.translator.deepseek import _number_issues
        seg_ok = SubtitleSegment(index=0, start=0, end=5,
                                 text="16 threads and 256 MB",
                                 translated_text="十六个线程和 256 MB")
        assert _number_issues(seg_ok) == []          # 值形 + ASCII 均可
        seg_year = SubtitleSegment(index=0, start=0, end=5,
                                   text="since 1999",
                                   translated_text="自一九九九年以来")   # 位形
        assert _number_issues(seg_year) == []
        seg_bad = SubtitleSegment(index=0, start=0, end=5,
                                  text="16 threads and 256 MB",
                                  translated_text="十六个线程")          # 256 缺失
        assert _number_issues(seg_bad) == ["256"]

    @staticmethod
    def _r3(content):
        r = MagicMock()
        r.choices = [MagicMock(message=MagicMock(content=content))]
        return r


class TestStripMarkdownSafety:
    """HTML 剥离不得吞掉中文比较表达式（a<b 且 c>d 类）。"""

    def test_chinese_comparison_not_eaten(self):
        from video_translator.core.translator.deepseek import strip_markdown
        assert strip_markdown("a<b 且 c>d") == "a<b 且 c>d"
        assert strip_markdown("当 i<n 时 j>m") == "当 i<n 时 j>m"
        assert strip_markdown("如果 x<y 那么 z>w") == "如果 x<y 那么 z>w"

    def test_real_html_still_stripped(self):
        from video_translator.core.translator.deepseek import strip_markdown
        assert strip_markdown('<div class="x">内容</div>') == "内容"
        assert strip_markdown("<b>粗体</b>") == "粗体"
        assert strip_markdown("<br/>换行") == "换行"


class TestGlossaryWordBoundary:
    """术语闸门匹配加词边界：swap 不命中 swapped、exec 不命中 execution。"""

    @pytest.mark.asyncio
    async def test_swap_not_matched_in_swapped(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False,
                                        batch_size=10, semantic_gap=None)
        seg = SubtitleSegment(index=0, start=0.0, end=5.0,
                              text="The pages were swapped out to disk")
        calls = {"n": 0}

        async def fake(**kw):
            calls["n"] += 1
            r = MagicMock()
            r.choices = [MagicMock(message=MagicMock(content="[0] 页面被换出到磁盘"))]
            return r

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake)):
            await translator.translate_batch([seg], glossary={"swap": "swap"})
        assert calls["n"] == 1                       # 不触发重译
        assert seg.translated_text == "页面被换出到磁盘"
        assert translator.stats["glossary_fixed"] == 0

    @pytest.mark.asyncio
    async def test_exec_not_matched_in_execution(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False,
                                        batch_size=10, semantic_gap=None)
        seg = SubtitleSegment(index=0, start=0.0, end=5.0,
                              text="The execution pipeline has three stages")
        calls = {"n": 0}

        async def fake(**kw):
            calls["n"] += 1
            r = MagicMock()
            r.choices = [MagicMock(message=MagicMock(content="[0] 执行流水线有三个阶段"))]
            return r

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake)):
            await translator.translate_batch([seg], glossary={"exec": "exec"})
        assert calls["n"] == 1
        assert seg.translated_text == "执行流水线有三个阶段"

    @pytest.mark.asyncio
    async def test_standalone_swap_still_enforced(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False,
                                        batch_size=10, semantic_gap=None)
        seg = SubtitleSegment(index=0, start=0.0, end=5.0,
                              text="We use swap space on disk")
        calls = {"n": 0}

        async def fake(**kw):
            calls["n"] += 1
            if calls["n"] == 1:
                r = MagicMock()
                r.choices = [MagicMock(message=MagicMock(content="[0] 我们在磁盘上使用交换空间"))]
                return r
            r = MagicMock()
            r.choices = [MagicMock(message=MagicMock(content='[{"i":0,"t":"我们在磁盘上使用 swap 空间"}]'))]
            return r

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake)):
            await translator.translate_batch([seg], glossary={"swap": "swap"})
        assert calls["n"] == 2                       # 独立 "swap" 词仍触发重译
        assert translator.stats["glossary_fixed"] == 1


class TestTMBatchInternal:
    """TM 批内复用：同批中重复句不重复送翻。"""

    @pytest.mark.asyncio
    async def test_mid_batch_duplicate_reused(self):
        translator = DeepSeekTranslator(api_key="sk-test", review=False,
                                        batch_size=10, semantic_gap=None)
        segs = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Hello world"),
            SubtitleSegment(index=1, start=5.2, end=10.0, text="Repeat me here"),
            SubtitleSegment(index=2, start=10.5, end=15.0, text="Unique content"),
            SubtitleSegment(index=3, start=15.2, end=20.0, text="Repeat me here"),  # 批内重复
            SubtitleSegment(index=4, start=20.5, end=25.0, text="Last segment"),
        ]
        prompts = []

        async def fake_create(**kwargs):
            body = kwargs["messages"][1]["content"]
            prompts.append(body)
            n = sum(1 for ln in body.splitlines() if ln.startswith("["))
            return self._tmr("\n".join(f"[{i}] 译{i}" for i in range(n)))

        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(side_effect=fake_create)):
            await translator.translate_batch(segs)

        # 重复句只送翻一次
        n_in_prompt = prompts[0].count("Repeat me here")
        assert n_in_prompt == 1, f"重复句在 prompt 中出现 {n_in_prompt} 次（应为 1）"
        # 两段的译文一致（来自同一翻译）
        assert segs[1].translated_text == segs[3].translated_text
        assert translator.stats["tm_reused"] == 1

    @pytest.mark.asyncio
    async def test_locked_seed_cross_batch(self):
        """locked 定稿作种子，后续同文本段（含批内）复用。"""
        translator = DeepSeekTranslator(api_key="sk-test", review=False,
                                        batch_size=10, semantic_gap=None)
        segs = [
            SubtitleSegment(index=0, start=0.0, end=5.0,
                            text="Locked sentence", locked=True,
                            translated_text="人工定稿"),
            SubtitleSegment(index=1, start=5.2, end=10.0, text="Normal"),
            SubtitleSegment(index=2, start=10.5, end=15.0, text="Locked sentence"),
        ]
        with patch.object(translator.client.chat.completions, "create",
                          new=AsyncMock(return_value=self._tmr("[0] 正常翻译"))) as mc:
            await translator.translate_batch(segs)
        assert segs[2].translated_text == "人工定稿"
        assert mc.await_count == 1                    # 只翻了 Normal

    @staticmethod
    def _tmr(content):
        r = MagicMock()
        r.choices = [MagicMock(message=MagicMock(content=content))]
        return r
