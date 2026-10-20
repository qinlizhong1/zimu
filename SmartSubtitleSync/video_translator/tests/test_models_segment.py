import pytest
from pydantic import ValidationError
from video_translator.models.segment import RawSegment, SubtitleSegment


class TestRawSegment:
    def test_valid_segment(self):
        s = RawSegment(start=0.5, end=2.1, text="Hello everyone", confidence=0.95)
        assert s.start == 0.5
        assert s.end == 2.1
        assert s.text == "Hello everyone"
        assert s.confidence == 0.95

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            RawSegment(start=0.0, end=1.0, text="x", confidence=1.5)

    def test_end_must_be_after_start(self):
        with pytest.raises(ValidationError):
            RawSegment(start=5.0, end=3.0, text="x", confidence=0.5)


class TestSubtitleSegment:
    def test_minimal_segment(self):
        s = SubtitleSegment(index=0, start=0.0, end=15.0, text="Hello")
        assert s.translated_text is None
        assert s.locked is False
        assert s.edited_by_user is False

    def test_full_segment(self):
        s = SubtitleSegment(
            index=1, start=15.0, end=30.0,
            text="This is a test", translated_text="zhe shi ce shi",
            confidence=0.88, locked=True, edited_by_user=True,
        )
        assert s.locked is True

    def test_duration_property(self):
        s = SubtitleSegment(index=0, start=10.0, end=25.0, text="x")
        assert s.duration == 15.0
