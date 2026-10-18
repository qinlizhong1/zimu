# -*- coding: utf-8 -*-
"""Task 23：配置持久化 round-trip 与未知键容忍。"""
import json

from app.utils.config import (AppConfig, QualityThresholds, load_config,
                              save_config)


def test_config_roundtrip(tmp_path):
    cfg = AppConfig(
        quality_thresholds=QualityThresholds(
            mms={"min_global_coverage": 0.88, "max_review_ratio": 0.1,
                 "max_reversed": 0},
            whisper={"min_global_coverage": 0.8, "max_review_ratio": 0.3,
                     "max_reversed": 1},
            calibration={"mms": "calibrated", "whisper": "uncalibrated"}),
        aligner={"primary": "whisper_dp", "local_retry_limit": 3,
                 "memory_budget_ratio": 0.4},
        asr={"model_size": "medium", "compute_type": "float16"},
        segment={"max_chars_per_line": 20, "max_lines": 1, "min_duration": 1.0,
                 "max_duration": 5.0, "pause_break": 0.5},
        burn={"font": "Heiti SC", "font_size": 30, "crf": 18,
              "primary_color": "&H0000FFFF"},
        output={"generate_srt": False, "keep_intermediates": True},
    )
    p = tmp_path / "user_config.json"
    save_config(cfg, p)
    back = load_config(p)
    assert back.quality_thresholds.mms == cfg.quality_thresholds.mms
    assert back.quality_thresholds.whisper == cfg.quality_thresholds.whisper
    assert back.quality_thresholds.calibration == cfg.quality_thresholds.calibration
    # 用户设定的键值逐项相等（load 是默认+覆盖深合并，未设键回填默认属正常）
    for section in ("aligner", "asr", "segment", "burn", "output"):
        for k, v in getattr(cfg, section).items():
            assert getattr(back, section)[k] == v, f"{section}.{k}"
    # JSON 可读且中文无损
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["burn"]["font"] == "Heiti SC"


def test_unknown_keys_ignored(tmp_path):
    p = tmp_path / "weird.json"
    p.write_text(json.dumps({
        "totally_unknown_section": {"x": 1},
        "aligner": {"primary": "mms_ctc", "future_key": "v2"},
        "quality_thresholds": {"mms": {"unknown_metric": 0.5}},
    }, ensure_ascii=False), encoding="utf-8")
    cfg = load_config(p)  # 未知键忽略不崩
    assert cfg.aligner["primary"] == "mms_ctc"
    assert cfg.quality_thresholds.mms["min_global_coverage"] == 0.9  # 默认仍在
