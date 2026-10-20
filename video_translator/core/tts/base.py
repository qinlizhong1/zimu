from abc import ABC, abstractmethod
from video_translator.models.segment import SubtitleSegment
from video_translator.models.audio import TTSResult


class TTSEngine(ABC):
    @abstractmethod
    async def synthesize(
        self,
        segments: list[SubtitleSegment],
        voice: str = "default",
        speed: float = 1.0,
        pitch: float = 0.0,
    ) -> list[TTSResult]: ...
