from pydantic import BaseModel, Field, model_validator


class RawSegment(BaseModel):
    start: float
    end: float
    text: str
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def end_after_start(self) -> "RawSegment":
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be > start ({self.start})")
        return self


class SubtitleSegment(BaseModel):
    index: int
    start: float
    end: float
    text: str
    translated_text: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    locked: bool = False
    edited_by_user: bool = False

    @model_validator(mode="after")
    def end_after_start(self) -> "SubtitleSegment":
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be > start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start
