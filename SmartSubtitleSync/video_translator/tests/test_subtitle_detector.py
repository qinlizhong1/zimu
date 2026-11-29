from pathlib import Path

from video_translator.services.subtitle_detector import (
    SubtitleDetectionResult,
    aggregate_frames,
    build_delogo_filter,
    load_cache,
    merge_time_windows,
    save_cache,
)


class _Seg:
    def __init__(self, start: float, end: float):
        self.start = start
        self.end = end


class TestAggregateFrames:
    # Frame 1920x1080, bottom 20% band → band_top_y = 864
    BAND_TOP = 864
    FRAME_W = 1920

    def test_consistent_centered_text_detected(self):
        box = (660, 100, 600, 60)  # band-local, centered
        frames = [[box]] * 8 + [[]] * 2  # 80% of frames have text
        r = aggregate_frames(frames, self.FRAME_W, self.BAND_TOP, threshold=0.6)
        assert r.has_subtitles is True
        assert r.sampled_frames == 10
        assert r.frames_with_text == 8
        assert r.bbox == (660, self.BAND_TOP + 100, 600, 60)

    def test_no_text_not_detected(self):
        r = aggregate_frames([[]] * 10, self.FRAME_W, self.BAND_TOP, threshold=0.6)
        assert r.has_subtitles is False
        assert r.bbox is None
        assert r.frames_with_text == 0

    def test_below_threshold_not_detected(self):
        box = (660, 100, 600, 60)
        frames = [[box]] * 3 + [[]] * 7  # 30% < 60%
        r = aggregate_frames(frames, self.FRAME_W, self.BAND_TOP, threshold=0.6)
        assert r.has_subtitles is False
        assert r.bbox is None

    def test_corner_watermark_rejected(self):
        # Watermark at far left of band → center x = 100 < 0.2*1920
        wm = (0, 20, 200, 50)
        frames = [[wm]] * 10
        r = aggregate_frames(frames, self.FRAME_W, self.BAND_TOP, threshold=0.6)
        assert r.has_subtitles is False

    def test_bbox_is_median_across_frames(self):
        frames = [
            [(600, 90, 620, 55)],
            [(660, 100, 600, 60)],
            [(700, 110, 580, 65)],
        ] * 3  # 9 frames, median per component
        r = aggregate_frames(frames, self.FRAME_W, self.BAND_TOP, threshold=0.6)
        assert r.has_subtitles is True
        assert r.bbox == (660, self.BAND_TOP + 100, 600, 60)


class TestMergeTimeWindows:
    def test_empty(self):
        assert merge_time_windows([]) == []

    def test_single_segment_padded(self):
        assert merge_time_windows([_Seg(1.0, 2.0)]) == [(0.6, 2.4)]

    def test_overlapping_merged(self):
        windows = merge_time_windows([_Seg(0, 5), _Seg(4.5, 8), _Seg(10, 12)])
        assert windows == [(-0.4, 8.4), (9.6, 12.4)]

    def test_close_windows_merged(self):
        # Gap between padded windows is 0.8s or less → merged
        windows = merge_time_windows([_Seg(0, 5), _Seg(6.2, 8)])
        assert windows == [(-0.4, 8.4)]

    def test_negative_start_kept(self):
        # between() accepts negative times — no clamping needed
        windows = merge_time_windows([_Seg(0.2, 2.0)])
        assert windows == [(-0.2, 2.4)]

    def test_no_segments_after_filter(self):
        assert merge_time_windows([_Seg(0.0, 0.0)]) == []


class TestBuildDelogoFilter:
    BBOX = (100, 800, 600, 80)

    def test_single_window(self):
        f = build_delogo_filter(self.BBOX, [(0.0, 5.0)], pad=0)
        assert f == "delogo=x=100:y=800:w=600:h=80:enable='between(t,0.000,5.000)'"

    def test_multiple_windows_or_expression(self):
        f = build_delogo_filter(self.BBOX, [(0.0, 5.0), (8.0, 12.0)], pad=0)
        assert f == (
            "delogo=x=100:y=800:w=600:h=80:"
            "enable='gte(between(t,0.000,5.000)+between(t,8.000,12.000),1)'"
        )

    def test_no_windows_returns_empty(self):
        assert build_delogo_filter(self.BBOX, []) == ""

    def test_padding_added(self):
        f = build_delogo_filter(self.BBOX, [(0.0, 5.0)], pad=6)
        assert f.startswith("delogo=x=94:y=794:w=612:h=92:")

    def test_clamped_to_frame_bounds(self):
        # bbox touching edges gets clamped so delogo keeps a border margin
        f = build_delogo_filter((0, 0, 1920, 1080), [(0.0, 5.0)], pad=0,
                                frame_w=1920, frame_h=1080)
        parts = dict(p.split("=") for p in f[len("delogo="):].split(":"))
        assert int(parts["x"]) >= 1
        assert int(parts["y"]) >= 1
        assert int(parts["x"]) + int(parts["w"]) <= 1918
        assert int(parts["y"]) + int(parts["h"]) <= 1078


class TestCache:
    def test_roundtrip(self, tmp_path: Path):
        r = SubtitleDetectionResult(
            has_subtitles=True, bbox=(100, 800, 600, 80),
            sampled_frames=10, frames_with_text=8,
        )
        cache = tmp_path / "detect.json"
        save_cache(cache, r)
        assert load_cache(cache) == r

    def test_missing_file_returns_none(self, tmp_path: Path):
        assert load_cache(tmp_path / "nope.json") is None
