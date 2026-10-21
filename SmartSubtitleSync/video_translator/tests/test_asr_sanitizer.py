# -*- coding: utf-8 -*-
"""ASR 净化：超时长行截断/丢弃 + 相邻重复行折叠（whisper 尾部幻觉）。"""
import unittest
from pathlib import Path

from video_translator.core.asr.sanitizer import (
    sanitize_segments, wav_duration,
)
from video_translator.models.segment import RawSegment


def seg(start, end, text, conf=0.9):
    return RawSegment(start=start, end=end, text=text, confidence=conf)


class TestSanitize(unittest.TestCase):

    def test_drops_segments_beyond_audio(self):
        segs = [seg(0, 5, "hello"), seg(287.0, 298.0, "tail hallucination")]
        out, stats = sanitize_segments(segs, 288.0)
        self.assertEqual([s.text for s in out], ["hello"])
        self.assertEqual(stats["dropped_out_of_range"], 1)

    def test_clamps_end_to_audio_duration(self):
        segs = [seg(280.0, 298.0, "real tail speech")]
        out, stats = sanitize_segments(segs, 288.0)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].end, 288.0)
        self.assertEqual(stats["clamped"], 1)

    def test_clamped_too_short_dropped(self):
        # 截断后剩余仅 0.05s → 幻觉行整行丢弃（不计入 clamped）
        segs = [seg(287.95, 298.0, "tiny tail")]
        out, stats = sanitize_segments(segs, 288.0)
        self.assertEqual(out, [])
        self.assertEqual(stats["dropped_out_of_range"], 1)
        self.assertEqual(stats["clamped"], 0)

    def test_mostly_beyond_audio_dropped(self):
        # 8036 场景：287-298s 幻觉行 vs 288s 音频，剩余 1s/11s < 30% → 丢弃
        segs = [seg(0, 5, "hello"), seg(287.0, 298.0, "tail hallucination")]
        out, stats = sanitize_segments(segs, 288.0)
        self.assertEqual([s.text for s in out], ["hello"])
        self.assertEqual(stats["dropped_out_of_range"], 1)

    def test_folds_consecutive_duplicates(self):
        segs = [
            seg(0, 3, "This is the next issue."),
            seg(3, 6, "This is the next issue!"),   # 标点不同 → 归一化相同
            seg(6, 9, "THIS IS THE NEXT ISSUE"),
            seg(9, 12, "Something else"),
            seg(12, 15, "Something else"),
        ]
        out, stats = sanitize_segments(segs, 100.0)
        self.assertEqual([s.text for s in out],
                         ["This is the next issue.", "Something else"])
        self.assertEqual(stats["folded_duplicates"], 3)

    def test_non_adjacent_duplicates_kept(self):
        segs = [seg(0, 3, "same line"), seg(3, 6, "middle"),
                seg(6, 9, "same line")]
        out, _ = sanitize_segments(segs, 100.0)
        self.assertEqual(len(out), 3)   # 非相邻重复不折叠

    def test_zero_or_negative_duration_noop(self):
        segs = [seg(0, 5, "a"), seg(400, 500, "b")]
        out, stats = sanitize_segments(segs, 0.0)
        self.assertEqual(out, segs)
        self.assertEqual(sum(stats.values()), 0)

    def test_wav_duration_reads_real_wav(self):
        import wave as _w
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.wav"
            with _w.open(str(p), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x00\x00" * 16000)   # 1s
            self.assertAlmostEqual(wav_duration(p), 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
