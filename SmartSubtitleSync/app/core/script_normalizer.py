"""讲稿读取与文本规范化（映射链第一层：原文 → 规范化）。

规范化只用于匹配与时间轴计算；最终字幕文本一律取原文切片。
所有索引：Python Unicode 字符索引，左闭右开。
"""
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from app.models.alignment import MappingUnit, RemovedChar


class ScriptDecodeError(Exception):
    ...


@dataclass
class NormalizationResult:
    original: str
    normalized: str
    units: list[MappingUnit] = field(default_factory=list)
    removed: list[RemovedChar] = field(default_factory=list)
    # normalized 位置 -> 原文位置 的直查表（构造时生成，禁止事后反推）
    _orig_of: list[tuple[int, int]] = field(default_factory=list)

    def orig_range_of(self, ns: int, ne: int) -> tuple[int, int]:
        return self._orig_of[ns][0], self._orig_of[ne - 1][1]


def load_script(path: Path) -> str:
    """读取 UTF-8 / UTF-8-BOM 讲稿；非法编码抛 ScriptDecodeError，不静默损坏。"""
    data = Path(path).read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ScriptDecodeError(
            f"讲稿不是合法 UTF-8 编码（byte {e.start} 附近: {data[max(0, e.start - 4):e.start + 4]!r}）。"
            "请将文件另存为 UTF-8 后重试") from e
    if text.startswith("﻿"):
        text = text[1:]
    return text


def _is_ws(ch: str) -> bool:
    return ch.isspace()


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def _to_half_width(ch: str) -> str:
    """全角字母/数字转半角；全角标点保留中文形态（仅空格例外）。"""
    o = ord(ch)
    if 0xFF01 <= o <= 0xFF5E:
        half = chr(o - 0xFEE0)
        if half.isalnum():
            return half
        return ch
    if o == 0x3000:  # 全角空格
        return " "
    return ch


def normalize(text: str) -> NormalizationResult:
    """规范化 + 构建原文→规范化映射。

    规则：
    - BOM 与控制字符删除并记录
    - 全角 ASCII（ＡＰＩ ３.５）转半角，1:1 字符映射
    - 连续空白折叠为单个空格；紧邻标点的空格删除；首尾空白删除
      （被删除的空白全部记入 removed，可追溯）
    - 标点保留在规范化文本中（切分器要用），对齐时由 romanizer 处理
    """
    # 第一遍：全角转换 + 去控制字符，产出 (orig_start, orig_end, char|None)
    stage1: list[tuple[int, int, str | None]] = []
    for i, ch in enumerate(text):
        if ch == "﻿":
            stage1.append((i, i + 1, None))  # bom removed 由 removed 记录
            continue
        if unicodedata.category(ch) == "Cc" and ch not in "\n\t":
            stage1.append((i, i + 1, None))
            continue
        stage1.append((i, i + 1, _to_half_width(ch)))

    # 第二遍：空白折叠 + 标点邻接空格删除，产出规范化序列
    out_chars: list[tuple[int, int, str]] = []  # (orig_start, orig_end, char)
    removed: list[RemovedChar] = []

    def next_real(idx: int) -> str | None:
        for j in range(idx, len(stage1)):
            if stage1[j][2] is not None and not _is_ws(stage1[j][2]):
                return stage1[j][2]
        return None

    i = 0
    n = len(stage1)
    while i < n:
        os_, oe_, ch = stage1[i]
        if ch is None:
            reason = "bom" if text[os_:oe_] == "﻿" else "control"
            removed.append(RemovedChar(os_, oe_, reason))
            i += 1
            continue
        if _is_ws(ch):
            # 收集整段空白
            j = i
            run: list[tuple[int, int]] = []
            while j < n and stage1[j][2] is not None and _is_ws(stage1[j][2]):
                run.append((stage1[j][0], stage1[j][1]))
                j += 1
            prev_char = out_chars[-1][2] if out_chars else None
            nxt = next_real(j)
            keep = (prev_char is not None and nxt is not None
                    and not _is_punct(prev_char) and not _is_punct(nxt))
            if keep:
                s, e = run[0]
                out_chars.append((s, e, " "))
            for s, e in run[1:] if keep else run:
                removed.append(RemovedChar(s, e, "whitespace"))
            i = j
            continue
        out_chars.append((os_, oe_, ch))
        i += 1

    normalized = "".join(c for _, _, c in out_chars)
    units = [
        MappingUnit(orig_start=s, orig_end=e, next_start=k, next_end=k + 1,
                    kind="one_to_one")
        for k, (s, e, _) in enumerate(out_chars)
    ]
    orig_of = [(s, e) for s, e, _ in out_chars]
    return NormalizationResult(original=text, normalized=normalized,
                               units=units, removed=removed, _orig_of=orig_of)


def slice_original(res: NormalizationResult, ns: int, ne: int) -> str:
    """规范化索引范围 → 原文切片（利用构造期生成的直查表）。"""
    if ns >= ne:
        return ""
    s, e = res.orig_range_of(ns, ne)
    return res.original[s:e]
