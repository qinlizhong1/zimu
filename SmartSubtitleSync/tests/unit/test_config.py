# -*- coding: utf-8 -*-
from pathlib import Path

from app.utils.config import load_config


def test_default_config_has_dual_thresholds():
    cfg = load_config(None)
    assert set(cfg.quality_thresholds.mms.keys()) >= {
        "min_global_coverage", "max_review_ratio", "max_reversed"}
    assert set(cfg.quality_thresholds.whisper.keys()) >= {
        "min_global_coverage", "max_review_ratio", "max_reversed"}
    # 双引擎阈值独立存在（数值可以相同，但必须分别配置）
    assert cfg.quality_thresholds.mms is not cfg.quality_thresholds.whisper


def test_calibration_states():
    cfg = load_config(None)
    assert cfg.quality_thresholds.calibration["mms"] == "uncalibrated"
    assert cfg.quality_thresholds.calibration["whisper"] == "uncalibrated"


def test_load_config_roundtrip(tmp_path: Path):
    import json

    cfg = load_config(None)
    p = tmp_path / "config.json"
    p.write_text(json.dumps({
        "quality_thresholds": {
            "mms": {"min_global_coverage": 0.85},
            "whisper": {"min_global_coverage": 0.8},
            "calibration": {"mms": "synthetic_calibrated"},
        }
    }, ensure_ascii=False), encoding="utf-8")
    cfg2 = load_config(p)
    assert cfg2.quality_thresholds.mms["min_global_coverage"] == 0.85
    assert cfg2.quality_thresholds.whisper["min_global_coverage"] == 0.8
    assert cfg2.quality_thresholds.calibration["mms"] == "synthetic_calibrated"
    # 未覆盖的字段保留默认
    assert "max_review_ratio" in cfg2.quality_thresholds.mms


def test_unknown_keys_ignored(tmp_path: Path):
    import json

    p = tmp_path / "config.json"
    p.write_text(json.dumps({"totally_unknown_key": 1,
                             "quality_thresholds": {"mms": {"whatever": 2}}}))
    cfg = load_config(p)  # 不崩
    assert cfg.quality_thresholds.mms["whatever"] == 2
