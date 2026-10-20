from pathlib import Path
from pydantic import BaseModel


class TTSResult(BaseModel):
    segment_index: int
    audio_path: Path
    duration: float       # normal-speed TTS duration (for Ratio calculation)
    adjusted_dur: float = 0.0  # actual audio duration after speed adjustment
    engine: str


class MergeAction(BaseModel):
    action: str  # "merge" | "split" | "adjust"
    input_indices: list[int]
    output_index: int
    reason: str
