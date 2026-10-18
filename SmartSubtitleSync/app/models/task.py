"""任务层数据结构。"""
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Stage(str, Enum):
    PROBE = "probe"
    EXTRACT = "extract"
    ALIGN = "align"
    SEGMENT = "segment"
    SRT = "srt"
    BURN = "burn"
    VERIFY = "verify"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskResult:
    ok: bool
    stage: Stage
    message: str
    outputs: dict[str, Path] = field(default_factory=dict)
