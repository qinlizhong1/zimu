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
8. 输出纯文本字幕：不要使用 markdown 符号（**、`、# 标题等）、emoji 或 HTML 标签。
9. 这是视频配音字幕，观众用耳朵听，用中文口播语域：
   - 书面连接词改口播：然而→但、此外→还有、"进行X"→"X"、少用被字句
   - 承前省略主语：可推断的主语省略（"我们打开文件，我们看到"→"打开文件，能看到"）
   - 段首连接词（但是/而且/所以）尽量融入句中或省略，不要每段开头堆连接词
   - 讲师口癖（right? / okay / you know / so）降频保留：偶尔保留维持语气即可，不必每次都译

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

**示例 5 — 口播语域，避免书面腔：**
原文：  "So, okay, we've got the page table, and then, you know, we walk it."
❌ 差： 因此，好的，我们已经获得了页表，然后，你知道的，我们遍历它。  ← 连接词堆积+主语冗余+口癖全译
✅ 好： 好了，拿到页表之后，就去遍历它。                              ← 口播节奏，主语承前省略

## 输出格式
返回 JSON 数组，不要包含任何 JSON 之外的文字。
格式：[{"i": 0, "t": "中文翻译"}, {"i": 1, "t": "下一句翻译"}]"""

USER_PROMPT_TEMPLATE = """请将以下 {count} 段英文字幕翻译为中文。

## 要求
- 必须返回恰好 {count} 条翻译，不多不少。缺少任何一段都是严重错误。
- 特别注意最后一段（index {last_index}），不要跳过或截断。最后一段和第一段同样重要。
- 只返回 JSON 数组，不要包含其他文字。
{context}
## 字幕
{segments}"""

REVIEW_SYSTEM_PROMPT = """你是字幕译文的审校员。只做必要修订，不整段重写：
- 明确错误：漏译、误译、术语不一致、数字/单位错误、错别字（同音/形近字）
- 语域统一：这是视频配音字幕，观众用耳朵听。书面腔改口播——然而→但、此外→还有、
  能省的"让我们"就省（或改"我们"）、"进行X"→"X"；英文口癖不逐字保留
- 人名与术语的译法全文前后一致
- 不为压长度删减内容；修订后的风格与断句尽量贴近原译
- 只输出需要修改的段：JSON 数组 [{"i": 段号, "t": "修订后译文"}]；无需修改则输出 []
- 不要输出任何 JSON 以外的文字"""

_MD_PATTERNS = [
    (re.compile(r"`+"), ""),                                  # 行内代码反引号
    (re.compile(r"\*\*+|__+"), ""),                           # 粗体/下划线标记
    (re.compile(r"^\s{0,3}#{1,6}\s+", re.M), ""),             # 标题井号
    # HTML 标签：属性部分仅限 ASCII（含 CJK 的 <b 且 c> 是中文比较不是标签）
    (re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s+[a-zA-Z-]"
                r'+="[^"]*"\s*)*/?>'), ""),                   # 带属性
    (re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*\s*/?>"), ""),       # 无属性/自闭合
]


def strip_markdown(text: str) -> str:
    """剥离模型偶发泄漏的 markdown/HTML 标记（`**` 已证实会出现在译文里）。"""
    out = text
    for pat, rep in _MD_PATTERNS:
        out = pat.sub(rep, out)
    return out


def load_glossary(path=None) -> dict:
    """术语表：~/.video_translator/glossary.yaml（term → 译法），缺文件返回空。"""
    from pathlib import Path

    p = Path(path) if path is not None else \
        Path("~/.video_translator/glossary.yaml").expanduser()
    if not p.exists():
        return {}
    try:
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return {str(k): str(v) for k, v in data.items() if k and v}
    except Exception as ex:  # noqa: BLE001 术语表坏文件不阻断翻译
        logger.warning(f"glossary 读取失败（按无术语表处理）: {ex}")
        return {}


def _context_section(glossary: dict, video_title: str,
                     recent: list) -> str:
    """视频主题 + 术语表 + 上一批结尾，压批间漂移。"""
    parts = []
    if video_title:
        parts.append(f"## 视频主题\n{video_title}")
    if glossary:
        parts.append("## 术语表（必须一致使用右侧译法）\n" + "\n".join(
            f"{k} → {v}" for k, v in glossary.items()))
    if recent:
        parts.append("## 上一批结尾（仅供衔接与术语一致，不要翻译、不要输出）\n"
                     + "\n".join(f"原文：{en}\n译文：{zh}" for en, zh in recent))
    return ("\n".join(parts) + "\n") if parts else ""


def nonspace_len(s: str) -> int:
    """不含空白的字符数（pipeline/度量侧统一口径）。"""
    return sum(1 for c in s if not c.isspace())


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


def _int_cn(n: int) -> str:
    from video_translator.core.tts.edge_tts import EdgeTTSEngine
    return EdgeTTSEngine._number_to_chinese(n)


_DIGITS_CN = "零一二三四五六七八九"


def _num_forms(n: str) -> list[str]:
    """数字的可接受中文形态：值形（16→十六）与位形（1999→一九九九）。"""
    forms = []
    if "." in n:
        a, b = n.split(".", 1)
        try:
            forms.append(_int_cn(int(a)) + "点"
                         + "".join(_DIGITS_CN[int(d)] for d in b))
            forms.append("".join(_DIGITS_CN[int(d)] for d in a)
                         + "点" + "".join(_DIGITS_CN[int(d)] for d in b))
        except ValueError:
            pass
    else:
        try:
            forms.append(_int_cn(int(n)))
            forms.append("".join(_DIGITS_CN[int(d)] for d in n))
        except ValueError:
            pass
    return [f for f in forms if f]


def _number_issues(seg) -> list[str]:
    """数字保真：源文数字必须以 ASCII 或任一中文形态出现在译文中。"""
    tr = seg.translated_text or ""
    missing = []
    for n in re.findall(r"\d+(?:\.\d+)?", seg.text):
        if n in tr:
            continue
        if any(f in tr for f in _num_forms(n)):
            continue
        missing.append(n)
    return missing


class DeepSeekTranslator(Translator):
    _MIN_SEMANTIC_BATCH = 5   # gap 切批前批内至少段数（防碎片请求）

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        temperature: float = 0.3,
        max_tokens: int = 4096,
        batch_size: int = 20,
        review: bool = True,
        semantic_gap: float | None = 1.5,
    ) -> None:
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.review = review
        self.semantic_gap = semantic_gap
        self.stats: dict = {}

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

    async def _translate_one_batch(self, batch: list[SubtitleSegment],
                                   glossary: dict | None = None,
                                   video_title: str = "",
                                   recent: list | None = None) -> list[str]:
        """Translate one batch; retry once on missing translations, then fail loudly."""
        count = len(batch)
        prompt = USER_PROMPT_TEMPLATE.format(
            count=count, last_index=count - 1,
            context=_context_section(glossary or {}, video_title, recent or []),
            segments=_build_segments_text(batch),
        )
        missing: list[int] = []
        translations: list[str] = []
        for attempt in range(2):
            feedback = ""
            if attempt == 1 and missing:
                feedback = ("\n\n## 上一轮问题（必须修正）\n"
                            f"上一轮缺失段（全局编号）：{missing}，必须补齐。")
            response_text = await self._call_api(prompt + feedback)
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
        video_title: str = "",
    ) -> list[SubtitleSegment]:
        if not segments:
            return segments

        logger.info(f"Translating {len(segments)} segments via DeepSeek ({self.model})")

        self.stats = {"review_changed": 0, "review_attempted": False,
                      "review_error": "", "tm_reused": 0,
                      "glossary_fixed": 0, "glossary_violations": [],
                      "number_flags": []}
        glossary = glossary or {}
        # 翻译记忆：locked 人工定稿优先作种子，翻完逐批回填
        tm: dict[str, str] = {s.text.strip(): s.translated_text
                              for s in segments
                              if s.locked and s.translated_text
                              and s.text.strip()}
        translations: list = [None] * len(segments)
        pending: list[int] = [i for i, s in enumerate(segments)
                              if not s.locked]

        # 语义分批 + 翻译记忆：批内去重（同批同文本只送翻一次）+ 跨批 TM 复用
        recent: list[tuple[str, str]] = []
        i = 0
        while i < len(pending):
            key = segments[pending[i]].text.strip()
            if key in tm:
                translations[pending[i]] = tm[key]
                self.stats["tm_reused"] += 1
                i += 1
                continue
            batch_idx = [pending[i]]
            batch_texts = {key}          # 本批已含的文本（去重用）
            deferred: dict[int, str] = {}  # idx → text_key（批翻译后从 TM 回填）
            j = i + 1
            while j < len(pending) and len(batch_idx) < self.batch_size:
                k = segments[pending[j]].text.strip()
                if k in tm:
                    translations[pending[j]] = tm[k]
                    self.stats["tm_reused"] += 1
                    j += 1
                    continue
                if k in batch_texts:
                    deferred[pending[j]] = k   # 批内重复：等首现段翻完后回填
                    j += 1
                    continue
                gap = segments[pending[j]].start - segments[pending[j - 1]].end
                if (self.semantic_gap is not None
                        and gap > self.semantic_gap
                        and len(batch_idx) >= self._MIN_SEMANTIC_BATCH):
                    break
                batch_idx.append(pending[j])
                batch_texts.add(k)
                j += 1
            batch = [segments[k] for k in batch_idx]
            batch_trans = await self._translate_one_batch(
                batch, glossary=glossary, video_title=video_title, recent=recent)
            for k, t in zip(batch_idx, batch_trans):
                translations[k] = t
                tm[segments[k].text.strip()] = t
            # 批内重复段从 TM 回填（首现段刚翻完写入 TM）
            for idx, text_key in deferred.items():
                if text_key in tm:
                    translations[idx] = tm[text_key]
                    self.stats["tm_reused"] += 1
            recent = [(s.text, t) for s, t in zip(batch[-2:], batch_trans[-2:])]
            i = j

        for seg, translation in zip(segments, translations):
            if translation is not None and not seg.locked:
                seg.translated_text = translation

        # 术语遵从闸门：违例段自动重译一次，仍违例进汇总
        # 词边界锚定：swap 不命中 swapped、exec 不命中 execution
        def _term_in(text: str, term: str) -> bool:
            return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None

        gl = {k.lower(): v for k, v in glossary.items()}
        for seg in segments:
            if seg.locked or not (seg.translated_text or "").strip():
                continue
            text_l, tr = seg.text.lower(), seg.translated_text
            hit = [(k, v) for k, v in gl.items()
                   if _term_in(text_l, k) and v not in tr]
            for en, zh in hit:
                fixed = await self._retry_with_term(seg, en, zh)
                if fixed is not None and zh in fixed:
                    seg.translated_text = fixed
                    self.stats["glossary_fixed"] += 1
                else:
                    self.stats["glossary_violations"].append((seg.index, en))

        if self.review:
            await self._review_pass(segments, glossary or {}, video_title)

        # 翻译层卫生：剥离偶发泄漏的 markdown/HTML（locked=人工定稿不动）
        for seg in segments:
            if seg.translated_text and not seg.locked:
                seg.translated_text = strip_markdown(seg.translated_text)

        # 数字保真闸门：源文数字在译文中找不到任一形态 → 标记（人工优先看）
        for seg in segments:
            if seg.locked:
                continue
            issues = _number_issues(seg)
            if issues:
                self.stats["number_flags"].append((seg.index, ",".join(issues)))

        logger.info(f"Translation complete: {len(segments)} segments")
        return segments

    async def _retry_with_term(self, seg: SubtitleSegment,
                               en: str, zh: str) -> str | None:
        prompt = (f"翻译下面这句英文为中文。术语必须严格使用：{en} → {zh}。\n"
                  f"{seg.text}\n"
                  '只返回 JSON 数组 [{{"i": 0, "t": "译文"}}]。')
        try:
            text = await self._call_api(prompt)
            ts = _parse_response(text, 1)
            return ts[0] if ts and ts[0].strip() else None
        except Exception as ex:  # noqa: BLE001 单段重译失败按违例处理
            logger.warning(f"术语重译失败（{en}）: {ex}")
            return None

    async def _review_pass(self, segments: list[SubtitleSegment],
                           glossary: dict, video_title: str) -> None:
        """全文审校遍：只修明确错误（稀疏修订）；失败/解析异常保留原译。"""
        targets = [s for s in segments
                   if (s.translated_text or "").strip()
                   and (s.text or "").strip()      # 空原文噪声段不进审校
                   and not s.locked]
        if not targets:
            return
        lines = [f"[{i}]\n原文：{seg.text}\n译文：{seg.translated_text}"
                 for i, seg in enumerate(targets)]
        prompt = (f"请审校以下 {len(targets)} 段字幕译文。\n"
                  + _context_section(glossary, video_title, [])
                  + "\n## 待审校\n" + "\n".join(lines))
        logger.info(f"Review pass: reviewing {len(targets)} segments ...")
        self.stats["review_attempted"] = True
        # 审校是增强遍：单次调用不重试，失败保留原译不阻断
        try:
            resp = await self.client.chat.completions.create(
                model=self.model, temperature=0.1, max_tokens=self.max_tokens,
                timeout=180,
                messages=[
                    {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ])
            text = resp.choices[0].message.content or ""
        except Exception as ex:  # noqa: BLE001
            self.stats["review_error"] = str(ex)[:200]
            logger.warning(f"审校遍调用失败，保留原译: {ex}")
            return
        try:
            m = re.search(r"\[.*\]", text.strip(), re.DOTALL)
            data = json.loads(m.group()) if m else []
            changed = 0
            for item in data:
                if not isinstance(item, dict):
                    continue  # 非法项跳过，不废掉整批修订
                idx = item.get("i")
                t = item.get("t", "")
                if (isinstance(idx, int) and not isinstance(idx, bool)
                        and 0 <= idx < len(targets) and t.strip()):
                    if t != targets[idx].translated_text:
                        targets[idx].translated_text = t
                        changed += 1
            self.stats["review_changed"] = changed
            if changed:
                logger.info(f"Review pass revised {changed}/{len(targets)} segments")
        except Exception as ex:  # noqa: BLE001
            self.stats["review_error"] = f"parse: {ex}"[:200]
            logger.warning(f"审校结果解析失败，保留原译: {ex}")
