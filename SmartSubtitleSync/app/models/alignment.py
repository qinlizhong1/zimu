"""对齐层核心数据结构。纯 dataclass，无外部依赖。

时间约定：float 秒，区间左闭右开 [start, end)。
字符索引：Python Unicode 字符索引，左闭右开。
"""
from dataclasses import dataclass, field
from typing import Literal

MappingKind = Literal["one_to_one", "one_to_many", "many_to_one",
                      "many_to_many", "unmappable"]


@dataclass
class RawScore:
    """引擎原始分数。未校准，禁止跨引擎直接比较，禁止解释为概率。"""
    engine: str
    score_type: str
    value: float
    context: dict = field(default_factory=dict)


@dataclass
class MappingUnit:
    """映射链中相邻两层之间的映射单元。

    层内索引参照由构造方决定：script_normalizer 产生 原文→规范化 单元，
    romanizer 产生 规范化→罗马 token 单元。禁止跨层混用参照。
    """
    orig_start: int
    orig_end: int
    next_start: int
    next_end: int
    kind: MappingKind


@dataclass
class RemovedChar:
    """被规范化/罗马化删除的字符的追溯记录。"""
    orig_start: int
    orig_end: int
    reason: str


@dataclass
class CharSpan:
    """对齐原子单元：一段原文范围 + 时间 + 质量与诚实性标记。"""
    orig_start: int
    orig_end: int
    t0: float | None
    t1: float | None
    raw_score: RawScore | None = None
    method: str = ""  # mms_ctc | whisper_dp
    estimated: bool = False  # 插值推导时间戳必须为 True
    estimate_strategy: str | None = None  # 如 char-proportional
    needs_review: bool = False
    review_reason: str | None = None


@dataclass
class Anomaly:
    """对齐差异四类分录；证据不足时用 unknown，不轻率归类。"""
    category: str  # script_unmatched | audio_extra | suspected_asr_error | unknown
    t_range: tuple[float, float] | None
    orig_range: tuple[int, int] | None
    context_before: str
    context_after: str
    engine: str
    reason: str
    evidence: str


@dataclass
class AlignmentResult:
    """统一对齐接口的返回结构，主备引擎共用。"""
    spans: list[CharSpan]
    engine: str
    status: str  # §8.3 状态机值：PRIMARY_OK / FALLBACK_PARTIAL / CANCELLED / ...
    quality: dict = field(default_factory=dict)
    anomalies: list[Anomaly] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # 模型/参数/耗时/内存峰值/状态轨迹
