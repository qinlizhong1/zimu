from abc import ABC, abstractmethod
from pathlib import Path
from video_translator.models.segment import RawSegment


class ASREngine(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    async def transcribe(
        self, audio_path: Path, language: str = "en"
    ) -> list[RawSegment]: ...
