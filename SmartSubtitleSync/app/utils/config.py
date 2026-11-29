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
    ffmpeg: dict = field(default_factory=dict)
    output: dict = field(default_factory=dict)


def _deep_merge(base: dict, override: dict) -> dict:
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


USER_CONFIG_PATH = Path("~/.SmartSubtitleSync/config.json").expanduser()


def load_config(path: Path | None = None) -> AppConfig:
    data: dict = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    # 默认自动合并用户级配置（设置对话框保存处）；显式 path 用于测试
    user_path = Path(path) if path is not None else USER_CONFIG_PATH
    if user_path.exists():
        _deep_merge(data, json.loads(user_path.read_text(encoding="utf-8")))
    q = data.get("quality_thresholds", {})
    return AppConfig(
        quality_thresholds=QualityThresholds(
            mms=q.get("mms", {}), whisper=q.get("whisper", {}),
            calibration=q.get("calibration",
                              {"mms": "uncalibrated", "whisper": "uncalibrated"})),
        aligner=data.get("aligner", {}), workflow=data.get("workflow", {}),
        asr=data.get("asr", {}),
        segment=data.get("segment", {}), burn=data.get("burn", {}),
        ffmpeg=data.get("ffmpeg", {}), output=data.get("output", {}),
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
        "burn": cfg.burn, "ffmpeg": cfg.ffmpeg, "output": cfg.output,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)  # 用户级路径首存时目录不存在
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                      encoding="utf-8")
