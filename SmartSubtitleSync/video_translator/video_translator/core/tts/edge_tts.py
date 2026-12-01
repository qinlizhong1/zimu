import asyncio
import re
from pathlib import Path
from video_translator.core.tts.base import TTSEngine
from video_translator.models.segment import SubtitleSegment
from video_translator.models.audio import TTSResult
from video_translator.utils.retry import async_retry
from loguru import logger

# 希腊字母读音（译文层 DeepSeek 常直接写符号；引擎行为无保证，显式中文化）
_GREEK_CN = {
    "α": "阿尔法", "β": "贝塔", "γ": "伽马", "δ": "德尔塔", "ε": "艾普西隆",
    "ζ": "泽塔", "η": "伊塔", "θ": "西塔", "ι": "约塔", "κ": "卡帕",
    "λ": "拉姆达", "μ": "缪", "ν": "纽", "ξ": "克西", "ο": "欧米克戎",
    "π": "派", "ρ": "洛", "σ": "西格玛", "τ": "陶", "υ": "宇普西隆",
    "φ": "斐", "χ": "卡伊", "ψ": "普西", "ω": "欧米伽",
    "Γ": "伽马", "Δ": "德尔塔", "Θ": "西塔", "Λ": "拉姆达", "Ξ": "克西",
    "Π": "派", "Σ": "西格玛", "Φ": "斐", "Ψ": "普西", "Ω": "欧米伽",
}

# 关系/集合/微积分符号 → 中文读法（兜底；引擎若原生会读，结果一致无害）
_RELATION_CN = {
    "≤": "小于等于", "≥": "大于等于", "≠": "不等于", "≈": "约等于",
    "±": "正负", "×": "乘", "÷": "除", "·": "点", "≡": "恒等于",
    "∈": "属于", "∉": "不属于", "⊂": "包含于", "⊆": "包含于",
    "∪": "并", "∩": "交", "⇒": "推出", "↔": "等价于",
    "∀": "任意", "∃": "存在", "∫": "积分", "∬": "二重积分",
    "∭": "三重积分", "∮": "环路积分", "∞": "无穷", "∇": "梯度",
    "√": "根号", "∑": "求和",
}

_SUB_CN = {"₀": "零", "₁": "一", "₂": "二", "₃": "三", "₄": "四", "₅": "五",
           "₆": "六", "₇": "七", "₈": "八", "₉": "九",
           "ᵢ": " i", "ⱼ": " j", "ₖ": " k", "ₙ": " n"}

_SUPER_CN = {"⁰": "0", "¹": "1", "⁴": "4", "⁵": "5", "⁶": "6",
             "⁷": "7", "⁸": "8", "⁹": "9"}

# 宽屏/常见比例白名单（读"比"；时间戳 3:14 等不在表内不动）
_RATIO_CN = {"4:3": "四比三", "16:9": "十六比九", "16:10": "十六比十",
             "21:9": "二十一比九", "18:9": "十八比九", "9:16": "九比十六",
             "5:4": "五比四", "3:2": "三比二", "2:1": "二比一", "3:4": "三比四"}

# ASCII 运算/关系符（代码课写法；组合必须先于单字符，否则 <= 被吃成"小于"+残余）
# 注：<< >> 不收（位移 vs shell 重定向静态不可区分）；裸 - 不收（区间/连字符/减法歧义）
_ASCII_OPS = [
    ("==", "等于"), ("!=", "不等于"), ("<=", "小于等于"), (">=", "大于等于"),
    ("->", "箭头"), ("<-", "箭头"), ("&&", "且"),
    ("+=", "加等于"), ("-=", "减等于"),
    ("<", "小于"), (">", "大于"), ("&", "与"), ("=", "等于"), ("+", "加"),
]


class EdgeTTSEngine(TTSEngine):
    def __init__(
        self,
        voice: str = "zh-CN-XiaoxiaoNeural",
        data_dir: Path | None = None,
        pronunciation_map: dict[str, str] | None = None,
        base_speed: float = 1.0,
        speed_up_limit: float = 1.25,
    ) -> None:
        self.voice = voice
        self._pron_map = pronunciation_map or {}
        # 含数字的键加数字边界锚（"21" 不得命中 213 内部）；全部键
        # 一次命中互不重叠（后键不得改写前键的替换值，防链式污染）
        self._map_rules = [
            (len(key),
             re.compile(
                 rf"(?<![0-9]){re.escape(key)}(?![0-9])"
                 if any(ch.isdigit() for ch in key) else re.escape(key)),
             str(val))
            for key, val in sorted(self._pron_map.items(),
                                   key=lambda kv: len(kv[0]), reverse=True)
            if key and val is not None
        ]
        self._base_speed = base_speed
        self._speed_up_limit = speed_up_limit
        base = data_dir or Path(".")
        self.output_dir = base / "tts"

    def _apply_map(self, text: str) -> str:
        """映射表一次替换：键长降序优先，命中区间互斥，产物不被再次改写。"""
        if not self._map_rules:
            return text
        claimed: list[tuple[int, int]] = []
        edits: list[tuple[int, int, str]] = []
        for _, pat, val in self._map_rules:
            for m in pat.finditer(text):
                s, e = m.span()
                if any(s < ce and cs < e for cs, ce in claimed):
                    continue
                claimed.append((s, e))
                edits.append((s, e, val))
        if not edits:
            return text
        edits.sort()
        out, pos = [], 0
        for s, e, val in edits:
            out.append(text[pos:s])
            out.append(val)
            pos = e
        out.append(text[pos:])
        return "".join(out)

    def _speed_to_rate(self, speed: float) -> str:
        """Convert speed multiplier (1.0=normal) to Edge-TTS rate string."""
        if speed == 1.0:
            return "+0%"
        pct = round((speed - 1.0) * 100)
        return f"{'+' if pct >= 0 else ''}{pct}%"

    def _pitch_to_hz(self, pitch: float) -> str:
        """Convert pitch offset to Edge-TTS pitch string."""
        if pitch == 0.0:
            return "+0Hz"
        return f"{'+' if pitch >= 0 else ''}{int(pitch)}Hz"

    @classmethod
    def _number_to_chinese(cls, n: int) -> str:
        """Convert an integer to Chinese numeral string."""
        digits_cn = "零一二三四五六七八九"
        if n < 10:
            return digits_cn[n]

        if n < 10000:
            units = ["", "十", "百", "千"]
            s = str(n)
            length = len(s)
            result = ""
            need_zero = False
            for i, ch in enumerate(s):
                d = int(ch)
                pos = length - i - 1
                if d == 0:
                    need_zero = True
                else:
                    if need_zero:
                        result += "零"
                        need_zero = False
                    if pos == 1 and d == 1 and not result:
                        result += "十"
                    else:
                        result += digits_cn[d] + units[pos]
            return result

        # >= 10000: split into 万 parts
        yi = n // 100000000
        wan = (n % 100000000) // 10000
        rem = n % 10000
        result = ""
        if yi > 0:
            result += cls._number_to_chinese(yi) + "亿"
        if wan > 0:
            if yi > 0 and wan < 1000:
                result += "零"
            result += cls._number_to_chinese(wan) + "万"
        if rem > 0:
            if (yi > 0 or wan > 0) and rem < 1000:
                result += "零"
            result += cls._number_to_chinese(rem)
        return result

    def _math_pass(self, s: str) -> str:
        """数学符号中文化：希腊字母、竖线三义、上下标变体、微积分记号。

        在映射表之后、斜杠/指数等通用规则之前运行——导数 dy/dx 须先于
        路径斜杠规则，希腊字母须先于 ²/³ 规则（CJK 基底才能组"西格玛的平方"）。
        """
        for k, v in (("ℝ", "R"), ("ℕ", "N"), ("ℤ", "Z"), ("ℚ", "Q"), ("ℂ", "C")):
            s = s.replace(k, v)
        # 裸"一"声调沙堆（原 yaml 裸键迁代码）：数字语境豁免——
        # 二十一/十一/一万/一百零一 等中文数字里的"一"不改（声调交给引擎原生变调）
        _numc = "零一二三四五六七八九十百千万亿两"
        s = re.sub(f'(?<![{_numc}])一(?![{_numc}])', '忆', s)
        # 比例冒号白名单（16:9→十六比九）；时间戳 3:14 不在表内
        for k, v in _RATIO_CN.items():
            s = s.replace(k, v)
        # 温度单位（在裸度符规则之前；容忍 ° 与 C/F 之间的空格）
        s = re.sub(r'°\s*C', '摄氏度', s)
        s = re.sub(r'°\s*F', '华氏度', s)
        # 单位斜杠读"每"（km/h、m/s、兆/s、ms/次）
        _UNIT_DEN = {"ms": "毫秒", "min": "分钟", "s": "秒", "h": "小时",
                     "次": "次"}
        s = re.sub(r'([A-Za-z一-鿿]{1,4})\s*/\s*(ms|min|s|h|次)\b',
                   lambda m: m.group(1) + "每" + _UNIT_DEN[m.group(2)], s)
        # μ 前缀 / Ω 欧姆（与希腊字母消歧：μs=微秒、10Ω=欧姆、独立 μ/Ω=缪/欧米伽）
        for src, dst in (("μs", "微秒"), ("μm", "微米"), ("μF", "微法"),
                         ("μg", "微克"), ("μA", "微安"), ("μV", "微伏"),
                         ("μW", "微瓦")):
            s = s.replace(src, dst)
        s = re.sub(r'μ(?=[A-Za-z])', '微', s)
        s = s.replace('kΩ', '千欧').replace('MΩ', '兆欧').replace('mΩ', '毫欧')
        s = re.sub(r'(?<=[0-9])\s*Ω', '欧姆', s)
        # 导数记法是分数不是路径（变量含希腊字母：dθ/dt）
        _var = r'[a-zA-Zα-ωΑ-Ω]'
        s = re.sub(rf'\bd({_var})\s*/\s*d({_var})\b', r'd\2分之d\1', s)
        s = re.sub(rf'Δ({_var})\s*/\s*Δ({_var})', r'Δ\2分之Δ\1', s)
        s = re.sub(rf'∂({_var})\s*/\s*∂({_var})', r'偏\2分之偏\1', s)
        # 负分数（先于通用分数规则，避免 "-1/2" 的负号悬挂；含负分母形态）
        s = re.sub(r'-(\d+)\s*/\s*(\d+)', r'负\2分之\1', s)
        s = re.sub(r'(\d+)\s*/\s*-(\d+)', r'负\2分之\1', s)
        # ASCII 运算/关系符（在竖线管道兜底之前，|| 才能读"或"）
        for op, zh in _ASCII_OPS:
            s = s.replace(op, zh)
        # 竖线：范数 > 逻辑或 > 行列式（单大写字母=矩阵）> 绝对值 > 条件概率 > shell 管道
        s = re.sub(r'(?<![A-Za-z0-9_.|])\|\|([^|\s]{1,15}?)\|\|', r'\1的范数', s)
        s = s.replace('||', '或')  # 范数之后的成对双竖线 = 逻辑或
        s = re.sub(r'(?<![A-Za-z0-9_.|])\|([A-Z])\|', r'\1的行列式', s)
        s = re.sub(r'(?<![A-Za-z0-9_.|])\|([A-Za-z0-9_.()]{1,15}?)\|', r'\1的绝对值', s)
        s = re.sub(r'([Pp])\(([^()]{1,30}?)\|([^()]{1,30}?)\)',
                   r'\1(\2竖线\3)', s)
        s = s.replace('|', '管道')
        # 转置/逆/上标变体（先于通用 ^ 指数规则）
        s = re.sub(r'([A-Za-z0-9)\]一-鿿]{1,10})\s*\^\s*T\b', r'\1的转置', s)
        s = re.sub(r'([A-Z])\s*\^\s*\(\s*-1\s*\)', r'\1的逆', s)
        s = re.sub(r'([A-Z])\s*⁻¹', r'\1的逆', s)
        s = re.sub(r'([A-Za-z0-9.一-鿿]+)\s*⁻¹', r'\1的负一次方', s)
        s = re.sub(r'([A-Za-z0-9)\]一-鿿]{1,10})\s*ᵀ', r'\1的转置', s)
        s = re.sub(r'([A-Za-z0-9.一-鿿]+)\s*ⁿ', r'\1的n次方', s)
        s = re.sub(r'([A-Za-z0-9.一-鿿]+)\s*([⁰¹⁴⁵⁶⁷⁸⁹]+)',
                   lambda m: m.group(1) + "的" + self._number_to_chinese(
                       int("".join(_SUPER_CN[c] for c in m.group(2)))) + "次方", s)
        # 组合变音符（x̄ x̂ v⃗）
        s = re.sub(r'([A-Za-z])̄', r'\1拔', s)
        s = re.sub(r'([A-Za-z])̂', r'\1帽', s)
        s = re.sub(r'([A-Za-z])⃗', r'\1向量', s)
        # 希腊字母分数（π/2、3π/2；在希腊字母平表之前）
        s = re.sub(r'(\d*)([α-ωΑ-Ω])\s*/\s*(\d+)',
                   lambda m: (m.group(3) + "分之" + (m.group(1) or "")
                              + m.group(2)), s)
        # 希腊字母（在 ²/³/^ 之前，组 CJK 基底）
        for k, v in _GREEK_CN.items():
            s = s.replace(k, v)
        # 度符与下标
        s = re.sub(r'(\d)\s*°', r'\1度', s)
        for k, v in _SUB_CN.items():
            s = s.replace(k, v)
        # 极限箭头（先于 ∞ 平表替换）
        s = re.sub(r'([A-Za-z0-9])\s*→\s*(∞|[0-9])', r'\1趋于\2', s)
        # 复合符号先于单符号
        s = s.replace('³√', '三次根号').replace('∇²', '拉普拉斯算子')
        for k, v in _RELATION_CN.items():
            s = s.replace(k, v)
        return s

    def _apply_pronunciation(self, text: str) -> str:
        """Replace words with homophone substitutions & fix fraction pronunciation."""
        import re
        result = self._apply_map(text)
        result = self._math_pass(result)

        # ── 数学符号/单位朗读修正（edge-tts 实测回环验证）──
        # 字母/字母 非分数语义（路径、协议、I/O）→ "斜杠"；I/O 术语读字母
        result = re.sub(r'(?<=[A-Za-z])\s*/\s*(?=[A-Za-z])', '斜杠', result)
        # 路径开头的 /（前面是空白/中文/行首，后面是字母）→ "斜杠"
        result = re.sub(r'(?:(?<=^)|(?<=[\s一-鿿（(]))/(?=[A-Za-z])', '斜杠', result)
        result = re.sub(r'\b([Ii])斜杠([Oo])\b', r'\1\2', result)
        # f* 的星号：引擎裸读成"型号" → 读"星"
        result = re.sub(r'([A-Za-z])\s*\*', r'\1星', result)
        # 数字间星号为乘法：3*4 → 3乘4
        result = re.sub(r'(?<=\d)\s*\*\s*(?=\d)', '乘', result)
        # 频率单位防数值膨胀：引擎把 "3 GHz" 读成"三千兆赫兹"（×1000）
        result = re.sub(r'(\d+(?:\.\d+)?)\s*GHz\b', r'\1吉赫兹', result, flags=re.I)
        result = re.sub(r'(\d+(?:\.\d+)?)\s*MHz\b', r'\1兆赫兹', result, flags=re.I)
        result = re.sub(r'(\d+(?:\.\d+)?)\s*kHz\b', r'\1千赫兹', result, flags=re.I)
        result = re.sub(r'(\d+(?:\.\d+)?)\s*THz\b', r'\1太赫兹', result, flags=re.I)
        # 存储单位完整读出：引擎把 "64 GB" 吞成"六十四G"
        result = re.sub(r'(\d+(?:\.\d+)?)\s*GB\b', r'\1吉字节', result)
        result = re.sub(r'(\d+(?:\.\d+)?)\s*MB\b', r'\1兆字节', result)
        result = re.sub(r'(\d+(?:\.\d+)?)\s*KB\b', r'\1千字节', result)
        result = re.sub(r'(\d+(?:\.\d+)?)\s*TB\b', r'\1太字节', result)
        # 复杂度括号读法：O(1) 裸读音含糊 → 显式"括号"
        result = re.sub(r'\bO\((\w)\)', r'O括号\1', result)

        # 指数朗读接管：引擎原生能读 x^y（"a的平方"/"2的10次方"），但会被
        # 下方"数字→中文"规则破坏（a^2 → a^二 → 连读"A2"；2^10 → 二^十 → "二十"）
        def _exp_word(e: str) -> str:
            if e == "2":
                return "平方"
            if e == "3":
                return "立方"
            neg = e.startswith("-")
            body = e.lstrip("-")
            w = f"{body}次方"  # 数字指数留给后续汉化；字母指数原样
            return ("负" + w) if neg else w

        result = re.sub(
            r'([A-Za-z0-9.一-鿿]+)\s*\^\s*\(?(-?\d+|[A-Za-z])\)?',
            lambda m: f"{m.group(1)}的{_exp_word(m.group(2))}",
            result)
        # 上标字符：x² / m³（基底含 CJK：σ²→西格玛的平方）
        result = re.sub(r'([A-Za-z0-9.一-鿿]+)\s*²', r'\1的平方', result)
        result = re.sub(r'([A-Za-z0-9.一-鿿]+)\s*³', r'\1的立方', result)
        # 独立负数（"-3 度"→负三）；^(-3)/a^-3 已由上方指数规则处理
        result = re.sub(r'(?<![\^(\d-])-(\d+)',
                        lambda m: "负" + self._number_to_chinese(int(m.group(1))),
                        result)

        # Convert "1/2" → "2分之1", "1/(n+1)" → "n+1分之1"
        result = re.sub(
            r'(\d+|[a-zA-Z]+)\s*/\s*\(?(\d+|[a-zA-Z]+(?:[+\-*]\d+)?)\)?',
            lambda m: f"{m.group(2)}分之{m.group(1)}",
            result,
        )
        _DIGIT_CN = {str(i): c for i, c in enumerate("零壹二三四五六七八九")}

        # Convert "20%" → "百分之20" before digit conversion
        result = re.sub(r'(\d+)%', r'百分之\1', result)
        # Convert remaining standalone "%" to "模" (modulo operator)
        result = result.replace("%", "模")
        # Convert "1999年" / "1999 年" → digit-by-digit Chinese
        result = re.sub(
            r'(\d{4})\s*年',
            lambda m: "".join(_DIGIT_CN[d] for d in m.group(1)) + "年",
            result,
        )
        # Convert "127.0.0.1" → digit-by-digit Chinese
        result = re.sub(
            r'(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})',
            lambda m: "点".join(
                "".join(_DIGIT_CN[d] for d in part)
                for part in m.groups()
            ),
            result,
        )
        # 小数：整数部分按值、小数部分逐位（9.62→九点六二；3.14159→三点一四一五九）
        result = re.sub(
            r'(\d+)\.(\d+)',
            lambda m: (self._number_to_chinese(int(m.group(1))) + "点"
                       + "".join("零一二三四五六七八九"[int(d)]
                                 for d in m.group(2))),
            result)
        # Replace "." between digits/Chinese with "点" (so Edge-TTS reads the dot)
        result = re.sub(r'(?<=[\d一-鿿])\.(?=[\d一-鿿])', '点', result)
        # Convert standalone digits to Chinese (after pronunciation map, so
        # generated 一/十 etc. aren't affected by earlier replacements).
        # 原子组阻止回溯：1920px 整串保留，不再撕裂成 一百九十二0px
        result = re.sub(
            r'(?<![a-zA-Z])(?>\d+)(?![a-zA-Z])',
            lambda m: self._number_to_chinese(int(m.group())),
            result,
        )
        return result

    @async_retry(max_retries=5, base_delay=3.0, max_delay=30.0, retry_on=(Exception,))
    async def _synthesize_one(
        self, text: str, output_path: Path, rate: str, pitch: str
    ) -> None:
        import asyncio
        import edge_tts

        corrected = self._apply_pronunciation(text)
        communicate = edge_tts.Communicate(
            text=corrected,
            voice=self.voice,
            rate=rate,
            pitch=pitch,
        )
        # WebSocket 吊死无异常抛出（1431 假死 19 分钟根因）：
        # wait_for 把挂死转为 TimeoutError，交由 async_retry 接管；
        # 超时/异常时清理半成品文件，防止 0 字节残档被后续误当有效音频
        timeout = 60 + 4 * len(corrected) / 10  # 长文放宽：~60s 起，每 10 字加 4s
        try:
            await asyncio.wait_for(
                communicate.save(str(output_path)), timeout=timeout)
        except (asyncio.TimeoutError, Exception):
            output_path.unlink(missing_ok=True)
            raise

    def _estimate_tts_duration(self, text: str) -> float:
        """Estimate TTS duration in seconds from character count (Chinese ~5.5 chars/s)."""
        return len(text) / 5.5

    def _calc_speed(self, seg: SubtitleSegment) -> float:
        """Calculate optimal speed to fit TTS within the subtitle window."""
        text = seg.translated_text or seg.text
        estimated = self._estimate_tts_duration(text)
        slot = seg.end - seg.start
        if slot <= 0:
            return 1.0
        ratio = estimated / slot

        # Ratio 0.85-0.95: TTS too short → slow DOWN (speed < 1.0) to spread audio
        if 0.85 <= ratio < 0.95:
            s = estimated / (slot * 0.95)
            return min(0.97, max(0.85, s))

        # Ratio 1.0-1.15: TTS too long → speed UP (speed > 1.0) to compress audio
        if 1.0 <= ratio < 1.15:
            s = estimated / (slot * 1.0)
            return max(1.03, min(1.15, s))

        return 1.0

    async def synthesize(
        self,
        segments: list[SubtitleSegment],
        voice: str = "default",
        speed: float = 1.0,
        pitch: float = 0.0,
    ) -> list[TTSResult]:
        if not segments:
            return []

        actual_voice = voice if voice != "default" else self.voice
        pitch_str = self._pitch_to_hz(pitch)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # ── Pass 1: synthesize at normal speed, measure actual duration ──
        results: list[TTSResult] = []
        semaphore = asyncio.Semaphore(3)

        async def synth_one(seg: SubtitleSegment, rate_str: str, out_path: Path) -> float:
            async with semaphore:
                await self._synthesize_one(
                    seg.translated_text or seg.text, out_path, rate_str, pitch_str,
                )
            return self._get_duration(out_path)

        # Phase 1: base speed for all segments（每完成一段打一条 TTS k/N 供进度条解析）
        base_rate = self._speed_to_rate(self._base_speed)
        tasks1 = []
        for seg in segments:
            out = self.output_dir / f"edge_tts_{seg.index:04d}.mp3"
            tasks1.append((seg, out, synth_one(seg, base_rate, out)))
        async def _tagged(i: int, coro):
            res = await coro
            return i, res

        tagged = [_tagged(i, t[2]) for i, t in enumerate(tasks1)]
        raw_results: list = [None] * len(tasks1)
        done1 = 0
        for fut in asyncio.as_completed(tagged):
            i, res = await fut
            done1 += 1
            raw_results[i] = res
            logger.info(f"TTS {done1}/{len(tagged)}")

        # Phase 2: re-synthesize segments that need speed adjustment
        adjustments = 0
        final_results = []
        phase2_tasks = []

        for i, (seg, out_path, normal_dur) in enumerate(zip(
            [t[0] for t in tasks1], [t[1] for t in tasks1], raw_results,
        )):
            slot = seg.end - seg.start
            # Ratio at base speed: compare to slot to decide if further adjustment needed
            ratio = normal_dur / slot if slot > 0 else 1.0
            new_speed = self._base_speed

            if speed != self._base_speed:
                new_speed = speed
            elif 0.85 <= ratio < 0.99:
                new_speed = min(0.99, max(0.85, normal_dur / (slot * 0.995)))
            elif 1.0 <= ratio < self._speed_up_limit:
                new_speed = max(1.03, min(self._speed_up_limit, normal_dur / (slot * 0.995)))

            if new_speed != 1.0:
                adj_rate = self._speed_to_rate(new_speed)
                adj_out = self.output_dir / f"edge_tts_{seg.index:04d}_adj.mp3"
                phase2_tasks.append((seg, adj_out, synth_one(seg, adj_rate, adj_out), new_speed, normal_dur))
                adjustments += 1
            else:
                final_results.append(TTSResult(
                    segment_index=seg.index, audio_path=out_path,
                    duration=round(normal_dur, 2), adjusted_dur=round(normal_dur, 2),
                    engine="edge-tts",
                ))

        if phase2_tasks:
            logger.info(f"  Re-synthesizing {len(phase2_tasks)} segments with adjusted speed")
            async def _tagged2(i: int, coro):
                res = await coro
                return i, res

            tagged2 = [_tagged2(i, t[2]) for i, t in enumerate(phase2_tasks)]
            adj_results: list = [None] * len(phase2_tasks)
            done2 = 0
            for fut in asyncio.as_completed(tagged2):
                i, res = await fut
                adj_results[i] = res
                done2 += 1
                logger.info(f"TTS2 {done2}/{len(tagged2)}")
            for (seg, adj_out, _, new_speed, normal_dur), adj_dur in zip(phase2_tasks, adj_results):
                final_results.append(TTSResult(
                    segment_index=seg.index, audio_path=adj_out,
                    duration=round(normal_dur, 2), adjusted_dur=round(adj_dur, 2),
                    engine="edge-tts",
                ))

        final_results.sort(key=lambda r: r.segment_index)

        logger.info(
            f"Edge-TTS synthesis complete: {len(final_results)} segments, "
            f"{adjustments} adjusted"
        )
        return final_results

    def _get_duration(self, audio_path: Path) -> float:
        """Get audio duration using ffprobe, fallback to estimation."""
        try:
            from video_translator.utils.ffmpeg_utils import extract_audio_duration
            return extract_audio_duration(audio_path)
        except Exception:
            logger.warning(f"Could not get duration for {audio_path}, estimating")
            # Rough estimate: ~4 chars per second for Chinese
            return 0.0
