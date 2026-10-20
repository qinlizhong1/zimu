"""集中配置（spec §8.1：双引擎阈值独立、校准三态）。

阈值初值来自合成样本前的工作假设，标注 uncalibrated；
P5 用实测数据标定后更新 calibration 状态。禁止跨引擎比较 raw_score。
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from app.utils.paths import PROJECT_ROOT

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "resources" / "default_config.json"


@dataclass
class QualityThresholds:
    mms: dict = field(default_factory=dict)
    whisper: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)


@dataclass
class AppConfig:
    quality_thresholds: QualityThresholds = field(default_factory=QualityThresholds)
    aligner: dict = field(default_factory=dict)
    workflow: dict = field(default_factory=dict)
    asr: dict = field(default_factory=dict)
    segment: dict = field(default_factory=dict)
    burn: dict = field(default_factory=dict)
    output: dict = field(default_factory=dict)


def _deep_merge(base: dict, override: dict) -> dict:
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def load_config(path: Path | None = None) -> AppConfig:
    data: dict = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    if path is not None and Path(path).exists():
        user = json.loads(Path(path).read_text(encoding="utf-8"))
        _deep_merge(data, user)
    q = data.get("quality_thresholds", {})
    return AppConfig(
        quality_thresholds=QualityThresholds(
            mms=q.get("mms", {}), whisper=q.get("whisper", {}),
            calibration=q.get("calibration",
                              {"mms": "uncalibrated", "whisper": "uncalibrated"})),
        aligner=data.get("aligner", {}), workflow=data.get("workflow", {}),
        asr=data.get("asr", {}),
        segment=data.get("segment", {}), burn=data.get("burn", {}),
        output=data.get("output", {}),
    )


def save_config(cfg: AppConfig, path: Path) -> None:
    data = {
        "quality_thresholds": {
            "mms": cfg.quality_thresholds.mms,
            "whisper": cfg.quality_thresholds.whisper,
            "calibration": cfg.quality_thresholds.calibration,
        },
        "aligner": cfg.aligner, "workflow": cfg.workflow,
        "asr": cfg.asr, "segment": cfg.segment,
        "burn": cfg.burn, "output": cfg.output,
    }
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False),
                          encoding="utf-8")
