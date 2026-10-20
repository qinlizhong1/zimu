from abc import ABC, abstractmethod
from video_translator.models.segment import SubtitleSegment


class Translator(ABC):
    @abstractmethod
    async def translate_batch(
        self,
        segments: list[SubtitleSegment],
        source_lang: str = "en",
        target_lang: str = "zh",
        glossary: dict | None = None,
    ) -> list[SubtitleSegment]: ...
