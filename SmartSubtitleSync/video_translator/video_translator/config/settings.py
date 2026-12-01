import os
import re
from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel


def _resolve_env_vars(value: Any) -> Any:
    if isinstance(value, str):
        for var in re.findall(r"\$\{(\w+)\}", value):
            value = value.replace(f"${{{var}}}", os.environ.get(var, ""))
        return value
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env_vars(v) for v in value]
    return value


def _deep_merge(base: dict, override: dict) -> None:
    for key, val in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val


class DeepSeekConfig(BaseModel):
    api_key: str = ""
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    max_tokens: int = 100000
    temperature: float = 0.3
    review: bool = True  # 两遍审校（翻译后全文稀疏修订）
    batch_size: int = 20  # 每批翻译段数上限
    semantic_gap: float | None = 1.5  # 语义分批停顿阈值（null=禁用）


class CosyVoiceConfig(BaseModel):
    model_path: str = "~/.video_translator/models/cosyvoice"
    code_path: str = ""
    conda_env: str = "cosyvoice"
    device: str = "cpu"
    instruct_text: str = "成年男性，声音沉稳专业，语速适中，清晰有力"


class EdgeTTSConfig(BaseModel):
    voice: str = "zh-CN-YunjianNeural"


class EnginesConfig(BaseModel):
    deepseek: DeepSeekConfig = DeepSeekConfig()
    cosyvoice: CosyVoiceConfig = CosyVoiceConfig()
    edge_tts: EdgeTTSConfig = EdgeTTSConfig()


class ASRConfig(BaseModel):
    model: str = "large-v3-turbo"
    device: str = "cpu"
    compute_type: str = "int8"


class SegmentConfig(BaseModel):
    min_duration: float = 15.0
    max_duration: float = 35.0
    semantic_split_chars: str = ".!?\n"
    min_silence_gap: float = 0.3


class ExportConfigGroup(BaseModel):
    ffmpeg_path: str = "/opt/homebrew/bin/ffmpeg"
    default_codec: str = "h264"
    default_container: str = "mp4"


class TTSConfig(BaseModel):
    engine: str = "cosyvoice"
    pronunciation_map: dict[str, str] = {}


class SubtitleConfig(BaseModel):
    mode: str = "burn"  # burn | soft | none
    remove_original_subs: str = "auto"  # auto | off | always


class LimitsConfig(BaseModel):
    max_concurrent_api_calls: int = 5
    process_pool_workers: int = 4


class AppSettings(BaseModel):
    data_dir: str = "."
    engines: EnginesConfig = EnginesConfig()
    asr: ASRConfig = ASRConfig()
    segment: SegmentConfig = SegmentConfig()
    export: ExportConfigGroup = ExportConfigGroup()
    tts: TTSConfig = TTSConfig()
    subtitle: SubtitleConfig = SubtitleConfig()
    limits: LimitsConfig = LimitsConfig()

    def model_post_init(self, __context) -> None:
        prefix = "VIDEO_TRANSLATOR_"
        for key, val in os.environ.items():
            if key.startswith(prefix):
                parts = key[len(prefix):].lower().split("__")
                obj = self
                for part in parts[:-1]:
                    obj = getattr(obj, part)
                field_name = parts[-1]
                field_info = type(obj).model_fields.get(field_name)
                if field_info is None:
                    continue
                orig_type = field_info.annotation
                try:
                    converted = orig_type(val)
                except Exception:
                    converted = val
                setattr(obj, field_name, converted)

    @classmethod
    def from_yaml(cls, path: str | None = None) -> "AppSettings":
        if path is None:
            path = os.path.expanduser("~/.video_translator/config.yaml")
        defaults_path = Path(__file__).parent / "default.yaml"
        with open(defaults_path) as f:
            data = yaml.safe_load(f) or {}
        if os.path.exists(path):
            with open(path) as f:
                _deep_merge(data, yaml.safe_load(f) or {})
        data = _resolve_env_vars(data)
        prefix = "VIDEO_TRANSLATOR_"
        for key, val in os.environ.items():
            if key.startswith(prefix):
                parts = key[len(prefix):].lower().split("__")
                d = data
                for part in parts[:-1]:
                    d = d.setdefault(part, {})
                d[parts[-1]] = val
        return cls(**data)
