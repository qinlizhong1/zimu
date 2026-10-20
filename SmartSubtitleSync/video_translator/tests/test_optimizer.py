from video_translator.core.subtitle.optimizer import SegmentOptimizer
from video_translator.models.segment import RawSegment


def make_raw(start: float, end: float, text: str) -> RawSegment:
    return RawSegment(start=start, end=end, text=text, confidence=0.9)


class TestSegmentOptimizer:
    def test_single_segment_within_range(self):
        opt = SegmentOptimizer(min_duration=10.0, max_duration=30.0)
        result = opt.optimize([make_raw(0.0, 12.0, "Hello world")])
        assert len(result.segments) == 1
        assert 10.0 <= result.segments[0].duration <= 30.0

    def test_merge_short_segments(self):
        opt = SegmentOptimizer(min_duration=15.0, max_duration=35.0)
        raw = [
            make_raw(0.0, 3.0, "Hello."), make_raw(3.5, 7.0, "This is."),
            make_raw(7.5, 11.0, "A test."), make_raw(11.5, 15.0, "Of merging."),
            make_raw(15.5, 19.0, "Short segments."),
        ]
        result = opt.optimize(raw)
        for seg in result.segments:
            assert 15.0 <= seg.duration <= 35.0, f"Segment {seg.index} duration {seg.duration}s out of range"

    def test_split_long_group(self):
        opt = SegmentOptimizer(min_duration=10.0, max_duration=20.0)
        raw = [
            make_raw(0.0, 8.0, "First long sentence here."),
            make_raw(8.0, 16.0, "Second long sentence here."),
            make_raw(16.0, 24.0, "Third long sentence."),
        ]
        result = opt.optimize(raw)
        for seg in result.segments:
            assert seg.duration <= 20.0

    def test_merge_log_entries(self):
        opt = SegmentOptimizer()
        raw = [make_raw(i*3.0, i*3.0+3.0, f"Seg {i}.") for i in range(6)]
        result = opt.optimize(raw)
        assert len(result.merge_log) > 0
        assert all(m.action in ("merge", "split", "adjust") for m in result.merge_log)

    def test_sequential_indices(self):
        opt = SegmentOptimizer()
        raw = [make_raw(i*5.0, i*5.0+5.0, f"Seg {i}.") for i in range(4)]
        result = opt.optimize(raw)
        for i, seg in enumerate(result.segments):
            assert seg.index == i

    def test_custom_min_max(self):
        opt = SegmentOptimizer(min_duration=5.0, max_duration=10.0)
        raw = [make_raw(0.0, 3.0, "Hi."), make_raw(3.0, 6.0, "There."), make_raw(6.0, 9.0, "Friend.")]
        result = opt.optimize(raw)
        for seg in result.segments:
            assert 5.0 <= seg.duration <= 10.0

    def test_empty_input(self):
        opt = SegmentOptimizer()
        result = opt.optimize([])
        assert result.segments == []
        assert result.merge_log == []
