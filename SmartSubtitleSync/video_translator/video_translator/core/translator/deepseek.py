import json
import re
from openai import AsyncOpenAI
from video_translator.core.translator.base import Translator
from video_translator.models.segment import SubtitleSegment
from video_translator.utils.retry import async_retry
from loguru import logger


SYSTEM_PROMPT = """你是一名专业的中英技术翻译专家，擅长将计算机科学、软件开发、系统设计、AI 和技术教程内容翻译成自然流畅的中文。

## 翻译要求
1. 准确性优先，不遗漏、不增添、不改变原意。
2. 技术术语使用行业通用译法，并保持全文一致。
3. 代码、命令、文件名、API、类名、函数名保持原样，不翻译。
4. 在保证准确的前提下，使用符合中文表达习惯的语言，避免生硬直译和翻译腔。
5. 长句可以适当拆分，提高可读性，但不得改变原文逻辑关系。
6. 原文是讲课风格时，翻译成自然的中文讲课风格；原文是技术文档时，保持技术文档风格。
7. 输出仅包含翻译结果，不要添加任何解释、总结或说明。

## 翻译示例
仔细学习以下示例，体会翻译质量标准：

**示例 1 — 自然表达，避免翻译腔：**
原文：  "The file allocation table serves as the glue that chains the blocks of a file together."
❌ 差： 文件分配表充当将文件块链接在一起的粘合剂。              ← 逐字硬译，生硬
✅ 好： 文件分配表就像粘合剂，把各个数据块串联起来。          ← 比喻自然，流畅

**示例 2 — 拆分长句，用短句制造停顿：**
原文：  "I would first consult this root directory table and it would tell me that there is indeed a directory named foo and give me the starting block of that file."
❌ 差： 我首先会查阅这个根目录表，它会告诉我确实有一个名为foo的目录并给出该文件的起始块。  ← 一口气到底
✅ 好： 首先查阅根目录表。它会告诉我确实存在名为 foo 的目录，并给出该文件的起始块。      ← 断句自然

**示例 3 — 零基础友好，口语化：**
原文：  "So no prior knowledge required. We'll cover everything from the absolute basics."
❌ 差： 所以不需要任何先验知识。我们将从绝对基础开始覆盖所有内容。  ← 教科书语气
✅ 好： 零基础也能看懂。我们会从最基础的概念讲起。                  ← 亲切自然

**示例 4 — 术语简洁清晰：**
原文：  "To summarize then, the FAT, or file allocation table, serves as the glue that chains the blocks of a file together."
❌ 差： 总结一下，FAT或称文件分配表，充当了将文件块链接在一起的粘合剂。  ← 啰嗦
✅ 好： 总结：FAT（文件分配表）就像粘合剂，将文件块串联在一起。        ← 紧凑清晰

## 输出格式
返回 JSON 数组，不要包含任何 JSON 之外的文字。
格式：[{"i": 0, "t": "中文翻译"}, {"i": 1, "t": "下一句翻译"}]"""

USER_PROMPT_TEMPLATE = """请将以下 {count} 段英文字幕翻译为中文。

## 要求
- 必须返回恰好 {count} 条翻译，不多不少。缺少任何一段都是严重错误。
- 特别注意最后一段（index {last_index}），不要跳过或截断。最后一段和第一段同样重要。
- 只返回 JSON 数组，不要包含其他文字。

## 字幕
{segments}"""


def _build_segments_text(segments: list[SubtitleSegment]) -> str:
    lines = []
    for i, seg in enumerate(segments):
        lines.append(f"[{i}] {seg.text}")
    return "\n".join(lines)


def _parse_response(text: str, count: int) -> list[str]:
    """Parse translation response into ordered list of translated texts.
    Supports JSON format [{"i": 0, "t": "..."}] and legacy [N] text format.
    """
    # Try JSON format first
    try:
        # Extract JSON array from response (may have markdown fences or extra text)
        json_match = re.search(r'\[.*\]', text.strip(), re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                result = [""] * count
                for item in data:
                    idx = item.get("i", item.get("index", -1))
                    t = item.get("t", item.get("translation", ""))
                    if 0 <= idx < count:
                        result[idx] = t
                if any(result):
                    return result
    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    # Fallback: legacy [N] text format
    pattern = re.compile(r"\[(\d+)\]\s*(.+?)(?=\[\d+\]|\Z)", re.DOTALL)
    matches = pattern.findall(text)

    if len(matches) == count:
        return [m[1].strip() for m in matches]

    logger.warning(
        f"Expected {count} translations, got {len(matches)}. "
        f"Falling back to line-based parsing."
    )
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    translations = []
    for line in lines:
        m = re.match(r"^\[(\d+)\]\s*(.+)", line)
        if m:
            translations.append(m.group(2).strip())
        elif translations:
            translations[-1] += " " + line
    if len(translations) == count:
        return translations
    if len(translations) == 0:
        translations = lines[:count]
    while len(translations) < count:
        translations.append("")
    return translations[:count]


class DeepSeekTranslator(Translator):
    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        temperature: float = 0.3,
        max_tokens: int = 4096,
        batch_size: int = 20,
    ) -> None:
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.batch_size = batch_size

    @async_retry(max_retries=3, base_delay=1.0, max_delay=60.0, retry_on=(Exception,))
    async def _call_api(self, user_prompt: str) -> str:
        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    async def _translate_one_batch(self, batch: list[SubtitleSegment]) -> list[str]:
        """Translate one batch; retry once on missing translations, then fail loudly."""
        count = len(batch)
        prompt = USER_PROMPT_TEMPLATE.format(
            count=count, last_index=count - 1, segments=_build_segments_text(batch),
        )
        missing: list[int] = []
        for attempt in range(2):
            response_text = await self._call_api(prompt)
            translations = _parse_response(response_text, count)
            missing = [
                seg.index for seg, t in zip(batch, translations)
                if not t.strip() and seg.text.strip()
            ]
            if not missing:
                return translations
            logger.warning(
                f"Batch incomplete: missing translations for segments {missing} "
                f"(attempt {attempt + 1}/2)"
            )
        raise RuntimeError(
            f"DeepSeek 翻译不完整：段 {missing} 缺少译文（重试后仍缺失），"
            f"疑似响应截断或模型漏译"
        )

    async def translate_batch(
        self,
        segments: list[SubtitleSegment],
        source_lang: str = "en",
        target_lang: str = "zh",
        glossary: dict | None = None,
    ) -> list[SubtitleSegment]:
        if not segments:
            return segments

        logger.info(f"Translating {len(segments)} segments via DeepSeek ({self.model})")

        translations: list[str] = []
        for start in range(0, len(segments), self.batch_size):
            batch = segments[start:start + self.batch_size]
            translations.extend(await self._translate_one_batch(batch))

        for seg, translation in zip(segments, translations):
            if not seg.locked:
                seg.translated_text = translation

        logger.info(f"Translation complete: {len(segments)} segments")
        return segments
