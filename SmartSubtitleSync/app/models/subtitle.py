"""字幕层数据结构。"""
from dataclasses import dataclass


@dataclass
class EditRecord:
    """人工修改历史（详细），edited_by_user 只是 SubtitleCue 上的摘要。"""
    cue_id: int
    kind: str  # text | time | delete | reorder
    before: str
    after: str
    at: str  # ISO 8601


@dataclass
class SubtitleCue:
    index: int
    start: float
    end: float
    lines: list[str]  # 最多 2 行
    original_text: str  # 自动生成时的原文切片（编辑后保留原值）
    source_span: tuple[int, int]  # 原文字符索引（编辑后保留原值）
    quality: float | None
    estimated_ratio: float  # 该 cue 中估算时间字符占比
    needs_review: bool
    edited_by_user: bool = False
