from abc import ABC, abstractmethod
from pathlib import Path
from video_translator.models.segment import SubtitleSegment
from video_translator.models.audio import TTSResult
from video_translator.models.task import ExportConfig


class VideoExporter(ABC):
    @abstractmethod
    async def export(
        self,
        video_path: Path,
        subtitles: list[SubtitleSegment],
        audio_segments: list[TTSResult],
        output_path: Path,
        config: ExportConfig,
    ) -> Path: ...
