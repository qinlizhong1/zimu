"""翻译质量度量：长度比异常计算 + 汇总.txt 翻译质量小节（无长度预算口径）。"""
from pathlib import Path

from video_translator.models.segment import SubtitleSegment
from video_translator.services.pipeline_runner import (
    _translation_quality, _write_summary,
)


def _seg(i, text, zh, slot=10.0):
    return SubtitleSegment(index=i, start=float(i * slot),
                           end=float(i * slot + slot), text=text,
                           translated_text=zh)


class TestTranslationQuality:
    def test_ratio_anomaly_detection(self):
        segs = [
            _seg(0, "word " * 20, "好" * 30),      # 30/20=1.5 正常
            _seg(1, "word " * 10, "超" * 60),      # 60/10=6.0 异常（>2.5）
            _seg(2, "word " * 40, "短" * 4),      # 4/40=0.1 异常（<0.4）
        ]
        q = _translation_quality(segs)
        assert q["ratio_anomalies"] == [1, 2]

    def test_stats_pass_through(self):
        q = _translation_quality(
        [_seg(0, "word " * 10, "好" * 5)],
        translator_stats={"review_changed": 3}, glossary_n=12)
        assert q["glossary_terms"] == 12 and q["review_changed"] == 3
        assert q["review_attempted"] is False and q["review_error"] == ""
        assert q["ratio_anomalies"] == []
        assert q["flavor"] == {} and q["low_confidence"] == []
        st = {"review_changed": 0, "glossary_fixed": 1,
              "glossary_violations": [(3, "TLB")], "number_flags": [(2, "256")],
              "tm_reused": 4}
        q2 = _translation_quality([_seg(0, "hi", "好")], translator_stats=st)
        assert q2["tm_reused"] == 4 and q2["glossary_fixed"] == 1
        assert q2["glossary_violations"] == [(3, "TLB")]
        assert q2["number_flags"] == [(2, "256")]


    def test_summary_renders_quality_section(self, tmp_path):
        p = tmp_path / "汇总.txt"
        _write_summary(p, "", [_seg(0, "hi", "你好")], quality={
            "glossary_terms": 5, "review_changed": 2, "ratio_anomalies": [9],
            "review_attempted": True, "review_error": "",
        })
        text = p.read_text(encoding="utf-8")
        assert "翻译质量" in text
        assert "术语表 5 条" in text and "审校修订 2 段" in text
        assert "长度比异常 1 段" in text and "9" in text
        assert "超预算" not in text          # 预算口径已移除

    def test_summary_without_quality_omits_section(self, tmp_path):
        p = tmp_path / "汇总.txt"
        _write_summary(p, "", [_seg(0, "hi", "你好")])
        assert "翻译质量" not in p.read_text(encoding="utf-8")


def test_summary_review_states(tmp_path):
    """审校三态渲染：成功修订 / 失败保原译 / 未开启。"""
    segs = [_seg(0, "hi", "你好")]

    p = tmp_path / "a.txt"
    _write_summary(p, "", segs, quality={
        "glossary_terms": 0, "review_changed": 3, "ratio_anomalies": [],
        "review_attempted": True, "review_error": ""})
    assert "审校修订 3 段" in p.read_text(encoding="utf-8")

    p = tmp_path / "b.txt"
    _write_summary(p, "", segs, quality={
        "glossary_terms": 0, "review_changed": 0, "ratio_anomalies": [],
        "review_attempted": True, "review_error": "api down"})
    text = p.read_text(encoding="utf-8")
    assert "审校失败" in text and "api down" in text and "保留原译" in text

    p = tmp_path / "c.txt"
    _write_summary(p, "", segs, quality={
        "glossary_terms": 0, "review_changed": 0, "ratio_anomalies": [],
        "review_attempted": False, "review_error": ""})
    assert "审校未开" in p.read_text(encoding="utf-8")


class TestQualityExtensions:
    """AI味度量、低置信源段、术语/数字闸门统计进质量行。"""

    def test_flavor_and_low_confidence_in_quality(self):
        segs = [
            _seg(0, "let us compute", "让我们算一下"),          # AI味 ×1
            _seg(1, "however it works", "然而它能用"),          # AI味 ×1，低置信
        ]
        segs[1].confidence = 0.2
        q = _translation_quality(segs)
        assert q["flavor"].get("让我们") == 1
        assert q["flavor"].get("然而") == 1
        assert q["low_confidence"] == [1]

    def test_quality_passthrough_gates(self):
        q = _translation_quality(
            [_seg(0, "x", "好")],
            translator_stats={"glossary_violations": [(3, "TLB")],
                              "number_flags": [(2, "256")],
                              "tm_reused": 4, "glossary_fixed": 1},
            glossary_n=43)
        assert q["glossary_violations"] == [(3, "TLB")]
        assert q["number_flags"] == [(2, "256")]
        assert q["tm_reused"] == 4 and q["glossary_fixed"] == 1

    def test_summary_renders_new_metrics(self, tmp_path):
        p = tmp_path / "汇总.txt"
        _write_summary(p, "", [_seg(0, "hi", "你好")], quality={
            "glossary_terms": 43, "review_changed": 2,
            "review_attempted": True, "review_error": "",
            "ratio_anomalies": [], "flavor": {"让我们": 5, "然而": 2},
            "low_confidence": [7], "glossary_violations": [(3, "TLB")],
            "number_flags": [(2, "256")], "tm_reused": 4, "glossary_fixed": 1,
        })
        text = p.read_text(encoding="utf-8")
        assert "语域残留 7 处" in text and "让我们5" in text
        assert "低置信源段 1" in text
        assert "术语违例 1" in text and "数字疑点 1" in text
        assert "术语修正 1" in text and "翻译记忆 4" in text
