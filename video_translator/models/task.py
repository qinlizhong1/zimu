from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from video_translator.models.segment import RawSegment, SubtitleSegment
from video_translator.models.audio import TTSResult


class PipelineStatus(str, Enum):
    IDLE = "IDLE"
    DOWNLOADING = "DOWNLOADING"
    EXTRACTING = "EXTRACTING"
    TRANSCRIBING = "TRANSCRIBING"
    OPTIMIZING = "OPTIMIZING"
    TRANSLATING = "TRANSLATING"
    SYNTHESIZING = "SYNTHESIZING"
    COMPOSING = "COMPOSING"
    BURNING = "BURNING"
    EXPORTING = "EXPORTING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class VideoSource(BaseModel):
    type: str
    path: Path | None = None
    url: str | None = None

    @property
    def is_online(self) -> bool:
        return self.type in ("youtube", "bilibili", "twitter", "tiktok")


class TaskConfig(BaseModel):
    asr_model: str = "large-v3-turbo"
    translator: str = "deepseek"
    tts_engine: str = "cosyvoice"
    tts_voice: str = "zh-female-1"
    tts_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    segment_min: float = 15.0
    segment_max: float = 35.0
    subtitle_mode: str = "burn"
    export_codec: str = "h264"
    export_container: str = "mp4"


class ExportConfig(BaseModel):
    codec: str = "h264"
    container: str = "mp4"
    subtitle_mode: str = "burn"
    resolution: tuple[int, int] | None = None
    bitrate: str | None = None
    fps: int | None = None


class PipelineState(BaseModel):
    task_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: PipelineStatus = PipelineStatus.IDLE
    config: TaskConfig = Field(default_factory=TaskConfig)
    source: VideoSource | None = None
    video_path: Path | None = None
    audio_path: Path | None = None
    raw_segments: list[RawSegment] | None = None
    subtitles: list[SubtitleSegment] | None = None
    tts_results: list[TTSResult] | None = None
    node_versions: dict[str, int] = Field(default_factory=dict)
    error: str | None = None
