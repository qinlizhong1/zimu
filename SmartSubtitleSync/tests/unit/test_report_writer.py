# -*- coding: utf-8 -*-
import json
from pathlib import Path

from app.core.report_writer import four_category_anomalies, write_report
from app.models.alignment import Anomaly


def anomaly(cat, t=None, orig=(0, 1), reason="r", evidence="e"):
    return Anomaly(category=cat, t_range=t, orig_range=orig,
                   context_before="前", context_after="后",
                   engine="mms_ctc", reason=reason, evidence=evidence)


def test_four_categories_grouped():
    anomalies = [anomaly("script_unmatched"), anomaly("audio_extra", t=(1.0, 2.0)),
                 anomaly("suspected_asr_error"), anomaly("unknown"),
                 anomaly("script_unmatched", orig=(5, 9))]
    grouped = four_category_anomalies(anomalies)
    assert set(grouped.keys()) == {"script_unmatched", "audio_extra",
                                   "suspected_asr_error", "unknown"}
    assert len(grouped["script_unmatched"]) == 2
    assert grouped["audio_extra"][0]["t_range"] == [1.0, 2.0]


def test_unknown_is_default_for_unclassifiable():
    grouped = four_category_anomalies([anomaly("whatever_not_in_list")])
    # 四类键恒存在（报告结构稳定），但仅 unknown 非空
    assert set(grouped.keys()) == {"script_unmatched", "audio_extra",
                                   "suspected_asr_error", "unknown"}
    assert [k for k, v in grouped.items() if v] == ["unknown"]
    assert grouped["unknown"][0]["original_category"] == "whatever_not_in_list"


def test_write_report_roundtrip(tmp_path: Path):
    p = tmp_path / "report.json"
    sections = {
        "video": {"path": "/tmp/v.mp4", "duration": 60.0},
        "engine": "mms_ctc",
        "anomalies": four_category_anomalies([anomaly("script_unmatched")]),
        "calibration": {"mms": "uncalibrated", "whisper": "uncalibrated"},
        "data_origin": "synthetic",
        "quality": {"ratio_coverage": 0.9},
    }
    write_report(p, sections)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["engine"] == "mms_ctc"
    assert data["calibration"]["mms"] == "uncalibrated"
    assert data["data_origin"] == "synthetic"
    assert data["anomalies"]["script_unmatched"][0]["context_before"] == "前"


def test_report_has_edit_history_and_metrics_sections(tmp_path: Path):
    p = tmp_path / "report.json"
    write_report(p, {
        "video": {}, "engine": "e", "anomalies": {},
        "calibration": {"mms": "uncalibrated", "whisper": "uncalibrated"},
        "data_origin": "synthetic",
        "quality": {},
        "edit_history": [{"cue_id": 1, "kind": "text", "before": "a",
                          "after": "b", "at": "2026-10-18T05:00:00"}],
        "state_history": [{"from": "PRIMARY_RUNNING", "to": "PRIMARY_OK"}],
    })
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["edit_history"][0]["cue_id"] == 1
    assert data["state_history"][0]["to"] == "PRIMARY_OK"


def test_report_refuses_missing_calibration(tmp_path):
    # calibration 与 data_origin 是诚实性必填字段，缺失必须报错而不是静默写出
    import pytest

    with pytest.raises(ValueError, match="calibration"):
        write_report(tmp_path / "r.json", {"engine": "e", "anomalies": {},
                                           "data_origin": "synthetic"})
    with pytest.raises(ValueError, match="data_origin"):
        write_report(tmp_path / "r2.json", {"engine": "e", "anomalies": {},
                                            "calibration": {}})
