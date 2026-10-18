"""uroman 罗马化映射链（映射链第二层：规范化 → 罗马 token）。

Token 粒度裁定（ledger 记录）：
- 汉字 → 整音节 token（如 "大"→"da"，one_to_one；音节内多字母在
  对齐层展开为逐字母状态，时间取首末帧）
- ASCII 连续串（英文单词/数字）→ 逐字母 token（one_to_many），
  显示层的不可拆分由切分器按 normalized 字符处理
- 标点不入对齐词表（vocab 仅 a-z 与 '），记 unmappable 单元
- 规范化空格不产生 token（normalizer 层已可追溯）

禁止通过罗马化字符串下标或字符比例反推原文索引——映射单元只能由
本模块构造过程显式生成。
"""
import string
from dataclasses import dataclass, field

from app.models.alignment import MappingUnit
from app.core.script_normalizer import NormalizationResult, normalize

_ASCII_RUN_CHARS = set(string.ascii_letters + string.digits + ".-")


@dataclass
class RomanizeResult:
    tokens: list[str] = field(default_factory=list)
    units: list[MappingUnit] = field(default_factory=list)

    def token_span_of_norm(self, norm_start: int, norm_end: int) -> tuple[int, int] | None:
        """规范化字符范围 → token 范围；范围全部不可映射时返回 None。"""
        spans = [(u.next_start, u.next_end) for u in self.units
                 if u.kind != "unmappable"
                 and u.orig_start >= norm_start and u.orig_end <= norm_end]
        if not spans:
            return None
        return spans[0][0], spans[-1][1]


def _is_punct(ch: str) -> bool:
    import unicodedata

    return unicodedata.category(ch).startswith("P")


def romanize(norm: NormalizationResult) -> RomanizeResult:
    import uroman as ur

    u = ur.Uroman()
    text = norm.normalized
    tokens: list[str] = []
    units: list[MappingUnit] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in _ASCII_RUN_CHARS:
            j = i
            while j < n and text[j] in _ASCII_RUN_CHARS:
                j += 1
            word = text[i:j]
            start_tok = len(tokens)
            for letter in word.lower():
                tokens.append(letter)
            units.append(MappingUnit(i, j, start_tok, len(tokens), "one_to_many"))
            i = j
            continue
        if ch.isspace():
            i += 1  # 空格：不产生 token 也不产生单元（normalizer 已追溯）
            continue
        if _is_punct(ch):
            cur = len(tokens)
            units.append(MappingUnit(i, i + 1, cur, cur, "unmappable"))
            i += 1
            continue
        r = u.romanize_string(ch).strip().lower().replace(" ", "")
        if not r:
            cur = len(tokens)
            units.append(MappingUnit(i, i + 1, cur, cur, "unmappable"))
        else:
            tokens.append(r)
            units.append(MappingUnit(i, i + 1, len(tokens) - 1, len(tokens),
                                     "one_to_one"))
        i += 1
    return RomanizeResult(tokens=tokens, units=units)


def build_chain(original: str) -> tuple[NormalizationResult, RomanizeResult]:
    norm = normalize(original)
    return norm, romanize(norm)
