import tempfile
from pathlib import Path
from video_translator.core.subtitle.parser import parse_srt, export_srt
from video_translator.models.segment import SubtitleSegment


class TestSRTParser:
    def test_parse_single_subtitle(self):
        srt = "1\n00:00:00,500 --> 00:00:02,100\nHello everyone\n\n"
        path = Path(tempfile.mktemp(suffix=".srt"))
        path.write_text(srt, encoding="utf-8")
        try:
            segments = parse_srt(path)
            assert len(segments) == 1
            assert segments[0].start == 0.5
            assert segments[0].end == 2.1
            assert segments[0].text == "Hello everyone"
        finally:
            path.unlink()

    def test_parse_multiple_subtitles(self):
        srt = "1\n00:00:00,000 --> 00:00:05,000\nFirst\n\n2\n00:00:05,000 --> 00:00:10,000\nSecond\n\n"
        path = Path(tempfile.mktemp(suffix=".srt"))
        path.write_text(srt, encoding="utf-8")
        try:
            segments = parse_srt(path)
            assert len(segments) == 2
            assert segments[0].index == 0
            assert segments[1].index == 1
        finally:
            path.unlink()

    def test_export_and_roundtrip(self):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Hello", translated_text="nihao"),
            SubtitleSegment(index=1, start=5.0, end=10.0, text="World", translated_text="shijie"),
        ]
        path = Path(tempfile.mktemp(suffix=".srt"))
        try:
            export_srt(segments, path)
            loaded = parse_srt(path)
            assert len(loaded) == 2
            assert loaded[0].text == "nihao"  # export uses translated_text
            assert loaded[1].start == 5.0
        finally:
            path.unlink()
