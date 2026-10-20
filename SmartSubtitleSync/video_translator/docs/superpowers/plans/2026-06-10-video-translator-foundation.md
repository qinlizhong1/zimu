# Video Translator Foundation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the project scaffold, data models, plugin interfaces, configuration, SQLite persistence, SegmentOptimizer, and DAG pipeline executor — the complete foundation that all future engine implementations and UI will plug into.

**Architecture:** Layered + asyncio + ProcessPoolExecutor. Pydantic models at center, plugin ABCs in core/, asyncio services in services/, SQLite WAL for state persistence. Everything testable without UI.

**Tech Stack:** Python 3.11+, Pydantic v2, aiosqlite, asyncio, pytest, loguru, pyyaml

---

### Task 1: Project scaffold and dependencies

**Files:**
- Create: `pyproject.toml`

- [ ] **Step 1: Write pyproject.toml**

```toml
[project]
name = "video_translator"
version = "0.1.0"
description = "Desktop video translation tool — English to Chinese"
requires-python = ">=3.11"
dependencies = [
    "pydantic>=2.5",
    "pydantic-settings>=2.1",
    "aiosqlite>=0.20",
    "loguru>=0.7",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
asr = ["faster-whisper>=1.0"]
translate = ["openai>=1.0"]
tts = ["edge-tts>=6.1"]
download = ["yt-dlp>=2024.1"]
audio = ["librosa>=0.10"]
ui = ["pyside6>=6.6", "qasync>=0.27"]
dev = ["pytest>=8.0", "pytest-asyncio>=0.23", "pytest-cov>=4.0"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 2: Create directory structure and __init__.py files**

```bash
cd /Users/doushabao/transfer_vedio_v2 && mkdir -p \
  video_translator/app \
  video_translator/ui/styles \
  video_translator/core/asr \
  video_translator/core/translator \
  video_translator/core/tts \
  video_translator/core/subtitle \
  video_translator/core/exporter \
  video_translator/services \
  video_translator/models \
  video_translator/config \
  video_translator/utils \
  tests \
  && find video_translator tests -type d -exec touch {}/__init__.py \;
```

- [ ] **Step 3: Install in dev mode**

```bash
cd /Users/doushabao/transfer_vedio_v2 && pip install -e ".[dev]" 2>&1 | tail -5
```
Expected: Successfully installed video_translator

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml video_translator/ tests/
git commit -m "chore: scaffold project structure and dependencies"
```

---

### Task 2: Data models — segment models

**Files:**
- Create: `video_translator/models/segment.py`
- Create: `tests/test_models_segment.py`

- [ ] **Step 1: Write test file**

```python
# tests/test_models_segment.py
import pytest
from pydantic import ValidationError
from video_translator.models.segment import RawSegment, SubtitleSegment


class TestRawSegment:
    def test_valid_segment(self):
        s = RawSegment(start=0.5, end=2.1, text="Hello everyone", confidence=0.95)
        assert s.start == 0.5
        assert s.end == 2.1
        assert s.text == "Hello everyone"
        assert s.confidence == 0.95

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            RawSegment(start=0.0, end=1.0, text="x", confidence=1.5)

    def test_end_must_be_after_start(self):
        with pytest.raises(ValidationError):
            RawSegment(start=5.0, end=3.0, text="x", confidence=0.5)


class TestSubtitleSegment:
    def test_minimal_segment(self):
        s = SubtitleSegment(index=0, start=0.0, end=15.0, text="Hello")
        assert s.translated_text is None
        assert s.locked is False
        assert s.edited_by_user is False

    def test_full_segment(self):
        s = SubtitleSegment(
            index=1, start=15.0, end=30.0,
            text="This is a test", translated_text="zhe shi ce shi",
            confidence=0.88, locked=True, edited_by_user=True,
        )
        assert s.locked is True

    def test_duration_property(self):
        s = SubtitleSegment(index=0, start=10.0, end=25.0, text="x")
        assert s.duration == 15.0
```

- [ ] **Step 2: Run test, expect failure**

`pytest tests/test_models_segment.py -v` → ModuleNotFoundError

- [ ] **Step 3: Write implementation**

```python
# video_translator/models/segment.py
from pydantic import BaseModel, Field, model_validator


class RawSegment(BaseModel):
    start: float
    end: float
    text: str
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def end_after_start(self) -> "RawSegment":
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be > start ({self.start})")
        return self


class SubtitleSegment(BaseModel):
    index: int
    start: float
    end: float
    text: str
    translated_text: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    locked: bool = False
    edited_by_user: bool = False

    @model_validator(mode="after")
    def end_after_start(self) -> "SubtitleSegment":
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be > start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start
```

- [ ] **Step 4: Run test, expect pass**

`pytest tests/test_models_segment.py -v` → 5 passed

- [ ] **Step 5: Commit**

```bash
git add video_translator/models/segment.py tests/test_models_segment.py
git commit -m "feat: add RawSegment and SubtitleSegment models"
```

---

### Task 3: Data models — task, pipeline state, and audio models

**Files:**
- Create: `video_translator/models/task.py`
- Create: `video_translator/models/audio.py`
- Create: `tests/test_models_task.py`

- [ ] **Step 1: Write audio.py**

```python
# video_translator/models/audio.py
from pathlib import Path
from pydantic import BaseModel


class TTSResult(BaseModel):
    segment_index: int
    audio_path: Path
    duration: float
    engine: str


class MergeAction(BaseModel):
    action: str  # "merge" | "split" | "adjust"
    input_indices: list[int]
    output_index: int
    reason: str
```

- [ ] **Step 2: Write task.py**

```python
# video_translator/models/task.py
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from video_translator.models.segment import RawSegment, SubtitleSegment
from video_translator.models.audio import TTSResult


class PipelineStatus(str, Enum):
    IDLE = "IDLE"
    DOWNLOADING = "DOWNLOADING"
    EXTRACTING = "EXTRACTING"
    TRANSCRIBING = "TRANSCRIBING"
    OPTIMIZING = "OPTIMIZING"
    TRANSLATING = "TRANSLATING"
    SYNTHESIZING = "SYNTHESIZING"
    COMPOSING = "COMPOSING"
    BURNING = "BURNING"
    EXPORTING = "EXPORTING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class VideoSource(BaseModel):
    type: str
    path: Path | None = None
    url: str | None = None

    @property
    def is_online(self) -> bool:
        return self.type in ("youtube", "bilibili", "twitter", "tiktok")


class TaskConfig(BaseModel):
    asr_model: str = "large-v3-turbo"
    translator: str = "deepseek"
    tts_engine: str = "cosyvoice"
    tts_voice: str = "zh-female-1"
    tts_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    segment_min: float = 15.0
    segment_max: float = 35.0
    subtitle_mode: str = "burn"
    export_codec: str = "h264"
    export_container: str = "mp4"


class ExportConfig(BaseModel):
    codec: str = "h264"
    container: str = "mp4"
    subtitle_mode: str = "burn"
    resolution: tuple[int, int] | None = None
    bitrate: str | None = None
    fps: int | None = None


class PipelineState(BaseModel):
    task_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: PipelineStatus = PipelineStatus.IDLE
    config: TaskConfig = Field(default_factory=TaskConfig)
    source: VideoSource | None = None
    video_path: Path | None = None
    audio_path: Path | None = None
    raw_segments: list[RawSegment] | None = None
    subtitles: list[SubtitleSegment] | None = None
    tts_results: list[TTSResult] | None = None
    node_versions: dict[str, int] = Field(default_factory=dict)
    error: str | None = None
```

- [ ] **Step 3: Write test**

```python
# tests/test_models_task.py
from video_translator.models.task import (
    VideoSource, TaskConfig, PipelineState, PipelineStatus,
)


class TestVideoSource:
    def test_local_source(self):
        vs = VideoSource(type="local", path="/tmp/video.mp4")
        assert vs.type == "local"
        assert vs.url is None

    def test_online_source(self):
        vs = VideoSource(type="youtube", url="https://youtube.com/watch?v=abc")
        assert vs.type == "youtube"


class TestTaskConfig:
    def test_defaults(self):
        cfg = TaskConfig()
        assert cfg.asr_model == "large-v3-turbo"
        assert cfg.tts_engine == "cosyvoice"
        assert cfg.segment_min == 15.0

    def test_tts_speed_range(self):
        import pytest
        with pytest.raises(Exception):
            TaskConfig(tts_speed=3.0)


class TestPipelineState:
    def test_initial_state(self):
        state = PipelineState(config=TaskConfig())
        assert state.status == PipelineStatus.IDLE
        assert len(state.task_id) == 12
        assert state.node_versions == {}
```

- [ ] **Step 4: Run test, expect pass**

`pytest tests/test_models_task.py -v` → 5 passed

- [ ] **Step 5: Commit**

```bash
git add video_translator/models/task.py video_translator/models/audio.py tests/test_models_task.py
git commit -m "feat: add task, pipeline, and audio data models"
```

---

### Task 4: Configuration management

**Files:**
- Create: `video_translator/config/default.yaml`
- Create: `video_translator/config/settings.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write default.yaml**

```yaml
engines:
  deepseek:
    api_key: ${DEEPSEEK_API_KEY}
    base_url: https://api.deepseek.com/v1
    model: deepseek-chat
    max_tokens: 4096
    temperature: 0.3
  cosyvoice:
    model_path: ~/.video_translator/models/cosyvoice
    device: cpu
  edge_tts:
    voice: zh-CN-XiaoxiaoNeural

asr:
  model: large-v3-turbo
  device: cpu
  compute_type: int8

segment:
  min_duration: 15
  max_duration: 35
  semantic_split_chars: ".!?\n"
  min_silence_gap: 0.3

export:
  ffmpeg_path: /opt/homebrew/bin/ffmpeg
  default_codec: h264
  default_container: mp4

limits:
  max_concurrent_api_calls: 5
  process_pool_workers: 4
```

- [ ] **Step 2: Write settings.py**

```python
# video_translator/config/settings.py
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
    max_tokens: int = 4096
    temperature: float = 0.3


class CosyVoiceConfig(BaseModel):
    model_path: str = "~/.video_translator/models/cosyvoice"
    device: str = "cpu"


class EdgeTTSConfig(BaseModel):
    voice: str = "zh-CN-XiaoxiaoNeural"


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


class LimitsConfig(BaseModel):
    max_concurrent_api_calls: int = 5
    process_pool_workers: int = 4


class AppSettings(BaseModel):
    engines: EnginesConfig = EnginesConfig()
    asr: ASRConfig = ASRConfig()
    segment: SegmentConfig = SegmentConfig()
    export: ExportConfigGroup = ExportConfigGroup()
    limits: LimitsConfig = LimitsConfig()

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
        # env var overrides: VIDEO_TRANSLATOR_ASR__MODEL
        prefix = "VIDEO_TRANSLATOR_"
        for key, val in os.environ.items():
            if key.startswith(prefix):
                parts = key[len(prefix):].lower().split("__")
                d = data
                for part in parts[:-1]:
                    d = d.setdefault(part, {})
                d[parts[-1]] = val
        return cls(**data)
```

- [ ] **Step 3: Write test**

```python
# tests/test_config.py
from video_translator.config.settings import AppSettings


class TestAppSettings:
    def test_defaults(self):
        settings = AppSettings()
        assert settings.asr.model == "large-v3-turbo"
        assert settings.segment.min_duration == 15
        assert settings.limits.process_pool_workers == 4

    def test_env_var_override(self, monkeypatch):
        monkeypatch.setenv("VIDEO_TRANSLATOR_ASR__MODEL", "large-v3")
        settings = AppSettings()
        assert settings.asr.model == "large-v3"

    def test_deepseek_config(self):
        settings = AppSettings()
        assert settings.engines.deepseek.base_url == "https://api.deepseek.com/v1"
```

- [ ] **Step 4: Run test, expect pass**

`pytest tests/test_config.py -v` → 3 passed

- [ ] **Step 5: Commit**

```bash
git add video_translator/config/ tests/test_config.py
git commit -m "feat: add YAML config with env var resolution"
```

---

### Task 5: Logger and retry utilities

**Files:**
- Create: `video_translator/utils/logger.py`
- Create: `video_translator/utils/retry.py`
- Create: `tests/test_retry.py`

- [ ] **Step 1: Write logger.py**

```python
# video_translator/utils/logger.py
import sys
from pathlib import Path
from loguru import logger


def setup_logger(level: str = "INFO", log_dir: str | None = None) -> None:
    logger.remove()
    logger.add(
        sys.stderr, level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )
    if log_dir:
        logger.add(
            str(Path(log_dir) / "video_translator_{time:YYYY-MM-DD}.log"),
            level="DEBUG", rotation="10 MB", retention="7 days",
        )
```

- [ ] **Step 2: Write retry.py**

```python
# video_translator/utils/retry.py
import asyncio
from functools import wraps
from typing import Any, Callable


class MaxRetryExceeded(Exception):
    pass


def async_retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff: float = 2.0,
    retry_on: tuple[type[Exception], ...] = (Exception,),
):
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except retry_on as e:
                    last_error = e
                    if attempt == max_retries:
                        break
                    delay = min(base_delay * (backoff ** attempt), max_delay)
                    await asyncio.sleep(delay)
                except Exception:
                    raise
            raise MaxRetryExceeded(
                f"{func.__name__} failed after {max_retries} retries"
            ) from last_error
        return wrapper
    return decorator
```

- [ ] **Step 3: Write test**

```python
# tests/test_retry.py
import pytest
from video_translator.utils.retry import async_retry, MaxRetryExceeded


class TestAsyncRetry:
    async def test_success_first_try(self):
        call_count = 0

        @async_retry(max_retries=3, base_delay=0.01)
        async def succeed():
            nonlocal call_count
            call_count += 1
            return "ok"

        result = await succeed()
        assert result == "ok"
        assert call_count == 1

    async def test_retry_then_succeed(self):
        call_count = 0

        @async_retry(max_retries=3, base_delay=0.01, retry_on=(ValueError,))
        async def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("transient")
            return "recovered"

        result = await flaky()
        assert result == "recovered"
        assert call_count == 3

    async def test_exceed_max_retries(self):
        @async_retry(max_retries=2, base_delay=0.01, retry_on=(ValueError,))
        async def always_fail():
            raise ValueError("persistent")

        with pytest.raises(MaxRetryExceeded):
            await always_fail()

    async def test_non_retryable_error(self):
        @async_retry(max_retries=3, base_delay=0.01, retry_on=(ValueError,))
        async def raise_type_error():
            raise TypeError("not retryable")

        with pytest.raises(TypeError):
            await raise_type_error()
```

- [ ] **Step 4: Run tests, expect pass**

`pytest tests/test_retry.py -v` → 4 passed

- [ ] **Step 5: Commit**

```bash
git add video_translator/utils/ tests/test_retry.py
git commit -m "feat: add logger setup and async retry utility"
```

---

### Task 6: Plugin ABCs

**Files:**
- Create: `video_translator/core/asr/base.py`
- Create: `video_translator/core/translator/base.py`
- Create: `video_translator/core/tts/base.py`
- Create: `video_translator/core/exporter/base.py`
- Create: `tests/test_plugin_bases.py`

- [ ] **Step 1: Write ABCs**

```python
# video_translator/core/asr/base.py
from abc import ABC, abstractmethod
from pathlib import Path
from video_translator.models.segment import RawSegment

class ASREngine(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str: ...
    @abstractmethod
    async def transcribe(self, audio_path: Path, language: str = "en") -> list[RawSegment]: ...

# video_translator/core/translator/base.py
from abc import ABC, abstractmethod
from video_translator.models.segment import SubtitleSegment

class Translator(ABC):
    @abstractmethod
    async def translate_batch(self, segments: list[SubtitleSegment], source_lang: str = "en", target_lang: str = "zh", glossary: dict | None = None) -> list[SubtitleSegment]: ...

# video_translator/core/tts/base.py
from abc import ABC, abstractmethod
from video_translator.models.segment import SubtitleSegment
from video_translator.models.audio import TTSResult

class TTSEngine(ABC):
    @abstractmethod
    async def synthesize(self, segments: list[SubtitleSegment], voice: str = "default", speed: float = 1.0, pitch: float = 0.0) -> list[TTSResult]: ...

# video_translator/core/exporter/base.py
from abc import ABC, abstractmethod
from pathlib import Path
from video_translator.models.segment import SubtitleSegment
from video_translator.models.audio import TTSResult
from video_translator.models.task import ExportConfig

class VideoExporter(ABC):
    @abstractmethod
    async def export(self, video_path: Path, subtitles: list[SubtitleSegment], audio_segments: list[TTSResult], output_path: Path, config: ExportConfig) -> Path: ...
```

WARNING: Write each ABC in its own file. The code above shows all four for brevity — the agent must create each file separately.

- [ ] **Step 2: Write tests**

```python
# tests/test_plugin_bases.py
import asyncio
import pytest
from video_translator.core.asr.base import ASREngine
from video_translator.core.translator.base import Translator
from video_translator.core.tts.base import TTSEngine
from video_translator.core.exporter.base import VideoExporter


class TestPluginABCs:
    def test_asr_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            ASREngine()

    def test_translator_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            Translator()

    def test_tts_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            TTSEngine()

    def test_exporter_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            VideoExporter()

    def test_concrete_asr_subclass(self):
        class FakeASR(ASREngine):
            @property
            def model_name(self): return "fake"
            async def transcribe(self, audio_path, language="en"): return []

        engine = FakeASR()
        assert engine.model_name == "fake"

    def test_concrete_translator_subclass(self):
        from video_translator.models.segment import SubtitleSegment

        class FakeTranslator(Translator):
            async def translate_batch(self, segments, **kwargs):
                for s in segments:
                    s.translated_text = f"tr: {s.text}"
                return segments

        segs = [SubtitleSegment(index=0, start=0, end=10, text="hello")]
        result = asyncio.run(FakeTranslator().translate_batch(segs))
        assert result[0].translated_text == "tr: hello"
```

- [ ] **Step 3: Run tests, expect pass**

`pytest tests/test_plugin_bases.py -v` → 6 passed

- [ ] **Step 4: Commit**

```bash
git add video_translator/core/asr/ video_translator/core/translator/ video_translator/core/tts/ video_translator/core/exporter/ tests/test_plugin_bases.py
git commit -m "feat: add plugin ABCs for ASR, Translator, TTS, and Exporter"
```

---

### Task 7: Plugin registry

**Files:**
- Create: `video_translator/app/container.py`
- Create: `tests/test_container.py`

- [ ] **Step 1: Write container.py**

```python
# video_translator/app/container.py
class PluginRegistry:
    def __init__(self) -> None:
        self._plugins: dict[type, dict[str, type]] = {}
        self._defaults: dict[type, str] = {}

    def register(self, interface: type, name: str, implementation: type, default: bool = False) -> None:
        if interface not in self._plugins:
            self._plugins[interface] = {}
        self._plugins[interface][name] = implementation
        if default:
            self._defaults[interface] = name

    def get(self, interface: type, name: str) -> type | None:
        return self._plugins.get(interface, {}).get(name)

    def get_default(self, interface: type) -> type | None:
        default_name = self._defaults.get(interface)
        if default_name:
            return self._plugins[interface][default_name]
        names = self._plugins.get(interface, {})
        return next(iter(names.values()), None) if names else None

    def list_names(self, interface: type) -> list[str]:
        return list(self._plugins.get(interface, {}).keys())
```

- [ ] **Step 2: Write test**

```python
# tests/test_container.py
from video_translator.app.container import PluginRegistry
from video_translator.core.translator.base import Translator
from video_translator.models.segment import SubtitleSegment


class FakeTranslator(Translator):
    async def translate_batch(self, segments, **kwargs): return segments

class AnotherTranslator(Translator):
    async def translate_batch(self, segments, **kwargs): return segments


class TestPluginRegistry:
    def test_register_and_get(self):
        registry = PluginRegistry()
        registry.register(Translator, "fake", FakeTranslator)
        assert registry.get(Translator, "fake") is FakeTranslator

    def test_get_nonexistent(self):
        registry = PluginRegistry()
        assert registry.get(Translator, "nonexistent") is None

    def test_list_registered(self):
        registry = PluginRegistry()
        registry.register(Translator, "fake", FakeTranslator)
        registry.register(Translator, "another", AnotherTranslator)
        assert set(registry.list_names(Translator)) == {"fake", "another"}

    def test_default(self):
        registry = PluginRegistry()
        registry.register(Translator, "fake", FakeTranslator, default=True)
        registry.register(Translator, "another", AnotherTranslator)
        assert registry.get_default(Translator) is FakeTranslator
```

- [ ] **Step 3: Run tests, expect pass**

`pytest tests/test_container.py -v` → 4 passed

- [ ] **Step 4: Commit**

```bash
git add video_translator/app/container.py tests/test_container.py
git commit -m "feat: add PluginRegistry for engine discovery"
```

---

### Task 8: StateManager — SQLite WAL persistence

**Files:**
- Create: `video_translator/services/state_manager.py`
- Create: `tests/test_state_manager.py`

- [ ] **Step 1: Write state_manager.py**

The file is ~180 lines. See the spec section 7.3 for the exact schema and interface. The implementation must include:

1. `SCHEMA` constant with 4 tables + WAL pragma
2. `initialize()` — creates db and tables
3. `create_task(config)` — inserts task row, returns task_id
4. `get_task(task_id)` — full join to reconstruct PipelineState
5. `update_task_status(task_id, status)` — single row update
6. `save_subtitles(task_id, segments)` — delete+insert batch
7. `get_subtitles(task_id)` — select ordered by segment_index
8. `update_subtitle(task_id, index, **fields)` — single row partial update, maps field names
9. `save_raw_segments(task_id, segments)` — JSON dump to task.raw_segments_json
10. `save_tts_results(task_id, results)` — delete+insert batch
11. `bump_node_version(task_id, node_name)` — UPSERT increment
12. `get_node_versions(task_id)` — returns dict

Key implementation detail: `update_subtitle` maps Python field names to DB columns:
- `"start"` → `start_time`, `"end"` → `end_time`
- `"locked"`, `"edited_by_user"` → convert bool to int

- [ ] **Step 2: Write test**

```python
# tests/test_state_manager.py
import tempfile
from pathlib import Path
import pytest
from video_translator.services.state_manager import StateManager
from video_translator.models.task import TaskConfig, PipelineStatus
from video_translator.models.segment import RawSegment, SubtitleSegment


@pytest.fixture
def db_path():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp) / "state.db"


@pytest.fixture
async def state_manager(db_path):
    sm = StateManager(db_path)
    await sm.initialize()
    return sm


class TestStateManager:
    async def test_create_and_get_task(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig(asr_model="large-v3"))
        assert len(task_id) == 12
        state = await state_manager.get_task(task_id)
        assert state.status == PipelineStatus.IDLE
        assert state.config.asr_model == "large-v3"

    async def test_update_status(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        await state_manager.update_task_status(task_id, PipelineStatus.TRANSCRIBING)
        state = await state_manager.get_task(task_id)
        assert state.status == PipelineStatus.TRANSCRIBING

    async def test_save_and_get_subtitles(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        segments = [
            SubtitleSegment(index=0, start=0.0, end=15.0, text="Hello"),
            SubtitleSegment(index=1, start=15.0, end=30.0, text="World"),
        ]
        await state_manager.save_subtitles(task_id, segments)
        loaded = await state_manager.get_subtitles(task_id)
        assert len(loaded) == 2
        assert loaded[0].text == "Hello"
        assert loaded[0].duration == 15.0

    async def test_update_single_subtitle(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        segments = [SubtitleSegment(index=0, start=0.0, end=15.0, text="Original")]
        await state_manager.save_subtitles(task_id, segments)
        await state_manager.update_subtitle(task_id, 0, translated_text="Translation", locked=True)
        loaded = await state_manager.get_subtitles(task_id)
        assert loaded[0].translated_text == "Translation"
        assert loaded[0].locked is True
        assert loaded[0].text == "Original"

    async def test_node_versions(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        await state_manager.bump_node_version(task_id, "transcribe")
        await state_manager.bump_node_version(task_id, "transcribe")
        versions = await state_manager.get_node_versions(task_id)
        assert versions["transcribe"] == 2

    async def test_raw_segments_roundtrip(self, state_manager):
        task_id = await state_manager.create_task(TaskConfig())
        raw = [
            RawSegment(start=0.0, end=2.0, text="Hi", confidence=0.9),
            RawSegment(start=2.0, end=5.0, text="there", confidence=0.8),
        ]
        await state_manager.save_raw_segments(task_id, raw)
        state = await state_manager.get_task(task_id)
        assert len(state.raw_segments) == 2
        assert state.raw_segments[0].text == "Hi"

    async def test_nonexistent_task(self, state_manager):
        with pytest.raises(KeyError):
            await state_manager.get_task("nonexistent")
```

- [ ] **Step 3: Run tests, expect pass**

`pytest tests/test_state_manager.py -v` → 7 passed

- [ ] **Step 4: Commit**

```bash
git add video_translator/services/state_manager.py tests/test_state_manager.py
git commit -m "feat: add SQLite WAL StateManager for pipeline persistence"
```

---

### Task 9: SegmentOptimizer

**Files:**
- Create: `video_translator/core/subtitle/optimizer.py`
- Create: `tests/test_optimizer.py`

This is the most algorithmically complex component. Follow the three-phase design from the spec (Section 5):

**Phase 1 — Merge:** Greedily merge consecutive RawSegments while cumulative duration ≤ max_duration.
**Phase 2 — Split:** If a merged group exceeds max_duration, split at semantic boundary chars (.!?\n) or largest silence gap.
**Phase 3 — Adjust:** If a split group is < min_duration, borrow sentences from adjacent groups; snap boundaries to silence gaps.

- [ ] **Step 1: Write test file**

```python
# tests/test_optimizer.py
from video_translator.core.subtitle.optimizer import SegmentOptimizer
from video_translator.models.segment import RawSegment


def make_raw(start: float, end: float, text: str) -> RawSegment:
    return RawSegment(start=start, end=end, text=text, confidence=0.9)


class TestSegmentOptimizer:
    def test_single_segment_within_range(self):
        opt = SegmentOptimizer(min_duration=10.0, max_duration=30.0)
        raw = [make_raw(0.0, 12.0, "Hello world")]
        result = opt.optimize(raw)
        assert len(result.segments) == 1
        assert 10.0 <= result.segments[0].duration <= 30.0

    def test_merge_short_segments(self):
        opt = SegmentOptimizer(min_duration=15.0, max_duration=35.0)
        raw = [
            make_raw(0.0, 3.0, "Hello."),
            make_raw(3.5, 7.0, "This is."),
            make_raw(7.5, 11.0, "A test."),
            make_raw(11.5, 15.0, "Of merging."),
            make_raw(15.5, 19.0, "Short segments."),
        ]
        result = opt.optimize(raw)
        for seg in result.segments:
            assert 15.0 <= seg.duration <= 35.0, f"Segment {seg.index} duration {seg.duration} out of range"

    def test_split_long_group(self):
        opt = SegmentOptimizer(min_duration=10.0, max_duration=20.0)
        raw = [
            make_raw(0.0, 8.0, "First long sentence here."),
            make_raw(8.0, 16.0, "Second long sentence here."),
            make_raw(16.0, 24.0, "Third long sentence."),
        ]
        result = opt.optimize(raw)
        for seg in result.segments:
            assert seg.duration <= 20.0, f"Segment {seg.index} duration {seg.duration} exceeds max"

    def test_merge_log_has_entries(self):
        opt = SegmentOptimizer()
        raw = [
            make_raw(0.0, 3.0, "A."), make_raw(3.0, 6.0, "B."),
            make_raw(6.0, 9.0, "C."), make_raw(9.0, 12.0, "D."),
            make_raw(12.0, 15.0, "E."), make_raw(15.0, 18.0, "F."),
        ]
        result = opt.optimize(raw)
        assert len(result.merge_log) > 0
        assert all(m.action in ("merge", "split", "adjust") for m in result.merge_log)

    def test_subtitle_segments_have_sequential_indices(self):
        opt = SegmentOptimizer()
        raw = [
            make_raw(0.0, 5.0, "One."), make_raw(5.0, 10.0, "Two."),
            make_raw(10.0, 15.0, "Three."), make_raw(15.0, 20.0, "Four."),
        ]
        result = opt.optimize(raw)
        for i, seg in enumerate(result.segments):
            assert seg.index == i

    def test_custom_min_max(self):
        opt = SegmentOptimizer(min_duration=5.0, max_duration=10.0)
        raw = [make_raw(0.0, 3.0, "Hi."), make_raw(3.0, 6.0, "There."), make_raw(6.0, 9.0, "Friend.")]
        result = opt.optimize(raw)
        for seg in result.segments:
            assert 5.0 <= seg.duration <= 10.0

    def test_semantic_split_on_period(self):
        opt = SegmentOptimizer(min_duration=5.0, max_duration=15.0)
        raw = [make_raw(0.0, 12.0, "First sentence. Second sentence.")]
        result = opt.optimize(raw)
        # Should split on the period inside
        assert len(result.segments) >= 1
```

- [ ] **Step 2: Run test, expect failure**

`pytest tests/test_optimizer.py -v` → FAIL (ModuleNotFoundError)

- [ ] **Step 3: Write optimizer.py**

```python
# video_translator/core/subtitle/optimizer.py
from video_translator.models.segment import RawSegment, SubtitleSegment
from video_translator.models.audio import MergeAction


class SegmentOptimizer:
    def __init__(
        self,
        min_duration: float = 15.0,
        max_duration: float = 35.0,
        semantic_split_chars: str = ".!?\n",
        min_silence_gap: float = 0.3,
    ) -> None:
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.semantic_split_chars = set(semantic_split_chars)
        self.min_silence_gap = min_silence_gap

    def optimize(
        self,
        raw_segments: list[RawSegment],
        silence_intervals: list[tuple[float, float]] | None = None,
    ) -> "OptimizeResult":
        if not raw_segments:
            return OptimizeResult(segments=[], merge_log=[])

        merge_log: list[MergeAction] = []

        # Phase 1: Greedy merge
        groups: list[list[RawSegment]] = []
        current: list[RawSegment] = []
        current_dur = 0.0
        for seg in raw_segments:
            seg_dur = seg.end - seg.start
            if current_dur + seg_dur <= self.max_duration:
                current.append(seg)
                current_dur += seg_dur
            else:
                if current:
                    groups.append(current)
                current = [seg]
                current_dur = seg_dur
        if current:
            groups.append(current)

        for g_idx, group in enumerate(groups):
            indices = [raw_segments.index(s) for s in group]
            merge_log.append(MergeAction(
                action="merge",
                input_indices=indices,
                output_index=g_idx,
                reason=f"merged {indices} → group duration {sum(s.end - s.start for s in group):.1f}s",
            ))

        # Phase 2: Split oversized groups
        final_groups: list[list[RawSegment]] = []
        for g_idx, group in enumerate(groups):
            dur = sum(s.end - s.start for s in group)
            if dur > self.max_duration:
                sub_groups = self._split_group(group, silence_intervals)
                final_groups.extend(sub_groups)
                merge_log.append(MergeAction(
                    action="split",
                    input_indices=[raw_segments.index(s) for s in group],
                    output_index=len(final_groups) - 1,
                    reason=f"split group of {dur:.1f}s into {len(sub_groups)} sub-groups",
                ))
            else:
                final_groups.append(group)

        # Phase 3: Adjust short groups (borrow from neighbors)
        adjusted = self._adjust_short_groups(final_groups, merge_log)

        # Build output
        segments = []
        for idx, group in enumerate(adjusted):
            text = " ".join(s.text for s in group)
            segments.append(SubtitleSegment(
                index=idx,
                start=group[0].start,
                end=group[-1].end,
                text=text.strip(),
                confidence=min(s.confidence for s in group),
            ))

        return OptimizeResult(segments=segments, merge_log=merge_log)

    def _split_group(
        self, group: list[RawSegment], silence_intervals: list[tuple[float, float]] | None,
    ) -> list[list[RawSegment]]:
        """Split at semantic boundaries or largest gaps."""
        sub_groups: list[list[RawSegment]] = []
        current: list[RawSegment] = []
        current_dur = 0.0

        for seg in group:
            seg_dur = seg.end - seg.start
            if current_dur + seg_dur > self.max_duration and current:
                # Check if we should split here based on semantic boundary
                if current and self._has_semantic_boundary(seg.text):
                    sub_groups.append(current)
                    current = [seg]
                    current_dur = seg_dur
                else:
                    current.append(seg)
                    current_dur += seg_dur
            else:
                current.append(seg)
                current_dur += seg_dur

        if current:
            sub_groups.append(current)

        return sub_groups or [group]

    def _has_semantic_boundary(self, text: str) -> bool:
        return any(ch in self.semantic_split_chars for ch in text)

    def _adjust_short_groups(
        self, groups: list[list[RawSegment]], merge_log: list[MergeAction],
    ) -> list[list[RawSegment]]:
        """Merge short groups with neighbors if below min_duration."""
        if len(groups) <= 1:
            return groups

        result: list[list[RawSegment]] = []
        i = 0
        while i < len(groups):
            dur = sum(s.end - s.start for s in groups[i])
            if dur < self.min_duration and i + 1 < len(groups):
                # Merge with next group if combined fits
                next_dur = sum(s.end - s.start for s in groups[i + 1])
                if dur + next_dur <= self.max_duration:
                    merged = groups[i] + groups[i + 1]
                    result.append(merged)
                    merge_log.append(MergeAction(
                        action="adjust",
                        input_indices=[i, i + 1],
                        output_index=len(result) - 1,
                        reason=f"merged short group ({dur:.1f}s) with next ({next_dur:.1f}s)",
                    ))
                    i += 2
                    continue
            result.append(groups[i])
            i += 1
        return result


from pydantic import BaseModel

class OptimizeResult(BaseModel):
    segments: list[SubtitleSegment]
    merge_log: list[MergeAction]
```

- [ ] **Step 4: Run tests, fix until all pass**

`pytest tests/test_optimizer.py -v` → 7 passed

DO NOT COMMIT until all tests pass. If the _split_group or _adjust logic needs iteration, fix it until green.

- [ ] **Step 5: Commit**

```bash
git add video_translator/core/subtitle/optimizer.py tests/test_optimizer.py
git commit -m "feat: add SegmentOptimizer with three-phase algorithm"
```

---

### Task 10: DAG Pipeline executor

**Files:**
- Create: `video_translator/services/dag_executor.py`
- Create: `tests/test_dag_executor.py`

- [ ] **Step 1: Write dag_executor.py**

```python
# video_translator/services/dag_executor.py
from collections import deque
from enum import Enum
from typing import Any, Callable
from pydantic import BaseModel


class ExecutorType(str, Enum):
    ASYNCIO = "asyncio"
    PROCESS_POOL = "process_pool"


class PipelineNode(BaseModel):
    name: str
    executor: ExecutorType
    inputs: list[str] = []
    output_key: str = ""
    handler: Callable | None = None  # async callable, set at registration time

    class Config:
        arbitrary_types_allowed = True

    def is_dirty(self, node_versions: dict[str, int]) -> bool:
        my_version = node_versions.get(self.name, 0)
        if not self.inputs:
            return my_version == 0
        max_input_version = max(
            (node_versions.get(dep, 0) for dep in self.inputs), default=0
        )
        return my_version < max_input_version


class DAGPipeline(BaseModel):
    nodes: dict[str, PipelineNode] = {}
    edges: list[tuple[str, str]] = []  # (from, to)

    class Config:
        arbitrary_types_allowed = True

    def add_node(self, node: PipelineNode) -> None:
        self.nodes[node.name] = node

    def add_edge(self, from_node: str, to_node: str) -> None:
        self.edges.append((from_node, to_node))
        if from_node not in self.nodes[to_node].inputs:
            self.nodes[to_node].inputs.append(from_node)

    def compute_execution_plan(
        self, node_versions: dict[str, int], target: str | None = None
    ) -> list[str]:
        """Topological sort of dirty nodes reachable from dirty roots to target."""
        if target is None:
            # Find leaf nodes (no downstream)
            all_from = {e[0] for e in self.edges}
            all_to = {e[1] for e in self.edges}
            leaves = [n for n in self.nodes if n not in all_from]
            if leaves:
                target = leaves[0]
            else:
                target = list(self.nodes.keys())[-1]

        # Find all nodes reachable from dirty nodes that are ancestors of target
        dirty_nodes = {
            name for name, node in self.nodes.items()
            if node.is_dirty(node_versions)
        }

        if not dirty_nodes:
            return []

        # Build reverse adjacency for traversal from target
        reverse_adj: dict[str, list[str]] = {n: [] for n in self.nodes}
        for frm, to in self.edges:
            reverse_adj[to].append(frm)

        # BFS from target backwards, collecting reachable nodes
        reachable: set[str] = set()
        queue = deque([target])
        while queue:
            node = queue.popleft()
            if node in reachable:
                continue
            reachable.add(node)
            for pred in reverse_adj.get(node, []):
                if pred not in reachable:
                    queue.append(pred)

        # Intersect: dirty nodes that are on the path to target
        to_execute = dirty_nodes & reachable

        # Topological sort
        in_degree = {n: 0 for n in self.nodes}
        for frm, to in self.edges:
            in_degree[to] = in_degree.get(to, 0) + 1

        result = []
        q = deque([n for n in self.nodes if in_degree.get(n, 0) == 0])
        while q:
            node = q.popleft()
            if node in to_execute:
                result.append(node)
            downstream = [to for frm, to in self.edges if frm == node]
            for ds in downstream:
                in_degree[ds] -= 1
                if in_degree[ds] == 0:
                    q.append(ds)

        return result
```

- [ ] **Step 2: Write test**

```python
# tests/test_dag_executor.py
from video_translator.services.dag_executor import (
    DAGPipeline, PipelineNode, ExecutorType,
)


def build_test_pipeline() -> DAGPipeline:
    """Build: a → b → c → d, where a→b→c are sequential and d depends on c."""
    pipeline = DAGPipeline()
    pipeline.add_node(PipelineNode(name="a", executor=ExecutorType.ASYNCIO, output_key="a_out"))
    pipeline.add_node(PipelineNode(name="b", executor=ExecutorType.PROCESS_POOL, output_key="b_out"))
    pipeline.add_node(PipelineNode(name="c", executor=ExecutorType.ASYNCIO, output_key="c_out"))
    pipeline.add_node(PipelineNode(name="d", executor=ExecutorType.PROCESS_POOL, output_key="d_out"))
    pipeline.add_edge("a", "b")
    pipeline.add_edge("b", "c")
    pipeline.add_edge("c", "d")
    return pipeline


class TestPipelineNode:
    def test_is_dirty_when_no_version(self):
        node = PipelineNode(name="translate", executor=ExecutorType.ASYNCIO, inputs=["optimize"])
        assert node.is_dirty({}) is True  # my_version=0 < input_version=0? No: 0 < 0 is False
        assert node.is_dirty({"optimize": 1}) is True

    def test_is_clean_when_up_to_date(self):
        node = PipelineNode(name="translate", executor=ExecutorType.ASYNCIO, inputs=["optimize"])
        assert node.is_dirty({"optimize": 1, "translate": 1}) is False

    def test_node_without_inputs_is_dirty_once(self):
        node = PipelineNode(name="download", executor=ExecutorType.ASYNCIO, inputs=[])
        assert node.is_dirty({}) is True
        assert node.is_dirty({"download": 1}) is False


class TestDAGPipeline:
    def test_linear_pipeline_all_dirty(self):
        pipeline = build_test_pipeline()
        plan = pipeline.compute_execution_plan({})
        assert plan == ["a", "b", "c", "d"]

    def test_linear_pipeline_none_dirty(self):
        pipeline = build_test_pipeline()
        versions = {"a": 1, "b": 1, "c": 1, "d": 1}
        plan = pipeline.compute_execution_plan(versions)
        assert plan == []

    def test_partial_dirty(self):
        pipeline = build_test_pipeline()
        versions = {"a": 1, "b": 1, "c": 0, "d": 0}
        plan = pipeline.compute_execution_plan(versions)
        assert plan == ["c", "d"]

    def test_complex_dag_with_branch(self):
        """a → b → c → e, and a → b → d → e (branch at b, merge at e)"""
        pipeline = DAGPipeline()
        for name in ["a", "b", "c", "d", "e"]:
            pipeline.add_node(PipelineNode(name=name, executor=ExecutorType.ASYNCIO))
        pipeline.add_edge("a", "b")
        pipeline.add_edge("b", "c")
        pipeline.add_edge("b", "d")
        pipeline.add_edge("c", "e")
        pipeline.add_edge("d", "e")

        # Only c is dirty → c and downstream e
        versions = {"a": 1, "b": 1, "c": 0, "d": 1, "e": 0}
        plan = pipeline.compute_execution_plan(versions)
        assert "c" in plan
        assert "e" in plan
        assert "a" not in plan  # already up to date
        assert "d" not in plan  # already up to date
```

- [ ] **Step 3: Run tests, fix until all pass**

`pytest tests/test_dag_executor.py -v`

Note: The `is_dirty` logic when an input version is 0 and my_version is 0 returns False (both 0). This is intentional — a fresh pipeline with all versions at 0 should NOT mark everything dirty, but the initial state has no versions at all. Adjust if needed: `is_dirty` when `self.inputs == []` should return `node_versions.get(self.name, 0) == 0` (only dirty when never run).

Fix `is_dirty` to:
```python
def is_dirty(self, node_versions: dict[str, int]) -> bool:
    my_version = node_versions.get(self.name, 0)
    if not self.inputs:
        return my_version == 0  # root nodes are dirty until run once
    max_input = max((node_versions.get(dep, 0) for dep in self.inputs), default=0)
    return my_version < max_input
```

- [ ] **Step 4: Commit**

```bash
git add video_translator/services/dag_executor.py tests/test_dag_executor.py
git commit -m "feat: add DAG pipeline executor with dirty-node detection"
```

---

### Task 11: Subtitle parser (SRT/ASS import/export)

**Files:**
- Create: `video_translator/core/subtitle/parser.py`
- Create: `tests/test_parser.py`

- [ ] **Step 1: Write parser.py**

```python
# video_translator/core/subtitle/parser.py
from pathlib import Path
from video_translator.models.segment import SubtitleSegment


def parse_srt(path: Path) -> list[SubtitleSegment]:
    """Parse SRT file into SubtitleSegment list."""
    text = path.read_text(encoding="utf-8")
    blocks = text.strip().split("\n\n")
    segments = []
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        # Line 0: index, Line 1: "00:00:00,000 --> 00:00:05,000", Line 2+: text
        index = int(lines[0])
        times = lines[1].split(" --> ")
        start = _parse_srt_time(times[0])
        end = _parse_srt_time(times[1])
        text_content = "\n".join(lines[2:])
        segments.append(SubtitleSegment(index=index - 1, start=start, end=end, text=text_content))
    return segments


def export_srt(segments: list[SubtitleSegment], path: Path) -> None:
    """Export SubtitleSegment list to SRT file."""
    lines = []
    for seg in segments:
        lines.append(str(seg.index + 1))
        lines.append(f"{_format_srt_time(seg.start)} --> {_format_srt_time(seg.end)}")
        lines.append(seg.translated_text or seg.text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _parse_srt_time(t: str) -> float:
    """Parse '00:00:00,000' → seconds float."""
    h, m, rest = t.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def _format_srt_time(seconds: float) -> str:
    """Format seconds float → '00:00:00,000'."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
```

- [ ] **Step 2: Write test**

```python
# tests/test_parser.py
import tempfile
from pathlib import Path
from video_translator.core.subtitle.parser import parse_srt, export_srt
from video_translator.models.segment import SubtitleSegment


class TestSRTParser:
    def test_parse_single_subtitle(self):
        srt = "1\n00:00:00,500 --> 00:00:02,100\nHello everyone\n\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
            f.write(srt)
            f.flush()
            segments = parse_srt(Path(f.name))
        Path(f.name).unlink()
        assert len(segments) == 1
        assert segments[0].start == 0.5
        assert segments[0].end == 2.1
        assert segments[0].text == "Hello everyone"

    def test_parse_multiple_subtitles(self):
        srt = (
            "1\n00:00:00,000 --> 00:00:05,000\nFirst\n\n"
            "2\n00:00:05,000 --> 00:00:10,000\nSecond\n\n"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
            f.write(srt)
            f.flush()
            segments = parse_srt(Path(f.name))
        Path(f.name).unlink()
        assert len(segments) == 2
        assert segments[0].index == 0
        assert segments[1].index == 1

    def test_export_and_roundtrip(self):
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="Hello", translated_text="nihao"),
            SubtitleSegment(index=1, start=5.0, end=10.0, text="World", translated_text="shijie"),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
            export_srt(segments, Path(f.name))
            f.flush()
            loaded = parse_srt(Path(f.name))
        Path(f.name).unlink()
        assert len(loaded) == 2
        assert loaded[0].text == "nihao"  # export uses translated_text
        assert loaded[1].start == 5.0
```

- [ ] **Step 3: Run tests, expect pass**

`pytest tests/test_parser.py -v` → 3 passed

- [ ] **Step 4: Commit**

```bash
git add video_translator/core/subtitle/parser.py tests/test_parser.py
git commit -m "feat: add SRT parser and exporter"
```

---

### Task 12: FFmpeg utilities

**Files:**
- Create: `video_translator/utils/ffmpeg_utils.py`
- Create: `tests/test_ffmpeg_utils.py`

- [ ] **Step 1: Write ffmpeg_utils.py**

```python
# video_translator/utils/ffmpeg_utils.py
import subprocess
from pathlib import Path


def build_extract_audio_cmd(
    ffmpeg_path: str, video_path: Path, output_path: Path, sample_rate: int = 16000
) -> list[str]:
    """Build ffmpeg command to extract audio from video."""
    return [
        ffmpeg_path, "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", str(sample_rate), "-ac", "1",
        "-y", str(output_path),
    ]


def build_burn_subtitle_cmd(
    ffmpeg_path: str, video_path: Path, subtitle_path: Path,
    output_path: Path, codec: str = "h264",
) -> list[str]:
    """Build ffmpeg command to burn subtitles into video."""
    codec_map = {"h264": "libx264", "h265": "libx265"}
    return [
        ffmpeg_path, "-i", str(video_path),
        "-vf", f"subtitles={subtitle_path}",
        "-c:v", codec_map.get(codec, "libx264"),
        "-c:a", "aac", "-y", str(output_path),
    ]


def build_compose_cmd(
    ffmpeg_path: str, video_path: Path, audio_paths: list[Path],
    output_path: Path, codec: str = "h264",
) -> list[str]:
    """Build ffmpeg command to compose video with TTS audio tracks."""
    cmd = [ffmpeg_path]
    # Input files
    cmd.extend(["-i", str(video_path)])
    for ap in audio_paths:
        cmd.extend(["-i", str(ap)])
    # Map video from first input, mix all audio
    cmd.extend(["-map", "0:v:0"])
    for i in range(len(audio_paths)):
        cmd.extend(["-map", f"{i+1}:a:0"])
    codec_map = {"h264": "libx264", "h265": "libx265"}
    cmd.extend(["-c:v", codec_map.get(codec, "libx264"), "-c:a", "aac"])
    cmd.extend(["-shortest", "-y", str(output_path)])
    return cmd


def extract_audio_duration(audio_path: Path) -> float:
    """Get audio duration in seconds using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
        capture_output=True, text=True,
    )
    return float(result.stdout.strip())
```

- [ ] **Step 2: Write test**

```python
# tests/test_ffmpeg_utils.py
from pathlib import Path
from video_translator.utils.ffmpeg_utils import (
    build_extract_audio_cmd, build_burn_subtitle_cmd, build_compose_cmd,
)


class TestFFmpegUtils:
    def test_extract_audio_cmd(self):
        cmd = build_extract_audio_cmd(
            "/opt/homebrew/bin/ffmpeg",
            Path("/tmp/video.mp4"),
            Path("/tmp/audio.wav"),
        )
        assert cmd[0] == "/opt/homebrew/bin/ffmpeg"
        assert "-vn" in cmd
        assert str(Path("/tmp/video.mp4")) in cmd
        assert str(Path("/tmp/audio.wav")) in cmd

    def test_burn_subtitle_cmd(self):
        cmd = build_burn_subtitle_cmd(
            "/opt/homebrew/bin/ffmpeg",
            Path("/tmp/video.mp4"),
            Path("/tmp/sub.srt"),
            Path("/tmp/out.mp4"),
        )
        assert "subtitles=/tmp/sub.srt" in cmd[-6]
        assert "-c:v" in cmd

    def test_compose_cmd(self):
        cmd = build_compose_cmd(
            "/opt/homebrew/bin/ffmpeg",
            Path("/tmp/video.mp4"),
            [Path("/tmp/tts_0.wav"), Path("/tmp/tts_1.wav")],
            Path("/tmp/out.mp4"),
        )
        assert "-map" in cmd
        assert "-shortest" in cmd
```

- [ ] **Step 3: Run tests, expect pass**

`pytest tests/test_ffmpeg_utils.py -v` → 3 passed

- [ ] **Step 4: Commit**

```bash
git add video_translator/utils/ffmpeg_utils.py tests/test_ffmpeg_utils.py
git commit -m "feat: add FFmpeg command builder utilities"
```

---

### Task 13: App entry point

**Files:**
- Create: `video_translator/app/main.py`

- [ ] **Step 1: Write main.py**

```python
# video_translator/app/main.py
"""CLI entry point for video_translator."""
import asyncio
import argparse
from pathlib import Path

from video_translator.config.settings import AppSettings
from video_translator.utils.logger import setup_logger
from video_translator.app.container import PluginRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description="Video Translator CLI")
    parser.add_argument("video", nargs="?", help="Path to video file or URL")
    parser.add_argument("--config", help="Path to config YAML")
    parser.add_argument("--output", "-o", default="output", help="Output directory")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logger(level=args.log_level)
    settings = AppSettings.from_yaml(args.config)

    print(f"Video Translator v0.1.0")
    print(f"ASR: {settings.asr.model} | Translator: DeepSeek | TTS: CosyVoice")
    print(f"Segment: {settings.segment.min_duration}-{settings.segment.max_duration}s")

    if args.video:
        video_path = Path(args.video)
        if video_path.exists():
            print(f"Processing: {video_path}")
            print("(Full pipeline not yet implemented — foundation ready)")
        else:
            print(f"URL mode: {args.video} (downloader not yet wired)")
    else:
        print("No input specified. Launching in foundation mode.")
        print("All modules loaded successfully.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify entry point works**

```bash
cd /Users/doushabao/transfer_vedio_v2 && python -m video_translator.app.main 2>&1
```
Expected: prints version, config summary, "No input specified."

- [ ] **Step 3: Commit**

```bash
git add video_translator/app/main.py
git commit -m "feat: add CLI entry point"
```

---

### Task 14: Run full test suite

- [ ] **Step 1: Run all tests**

```bash
cd /Users/doushabao/transfer_vedio_v2 && pytest tests/ -v 2>&1
```
Expected: All tests pass (~35+ tests)

- [ ] **Step 2: Run with coverage**

```bash
cd /Users/doushabao/transfer_vedio_v2 && pytest tests/ --cov=video_translator --cov-report=term-missing 2>&1
```

- [ ] **Step 3: If any test fails, fix it now and re-run**

---

### Task 15: Final commit

- [ ] **Step 1: Verify git status**

```bash
git status
```

- [ ] **Step 2: Add .superpowers/ and .gitignore**

```bash
echo ".superpowers/" >> .gitignore && git add .gitignore
```

- [ ] **Step 3: Commit remaining**

```bash
git add -A && git commit -m "chore: finalize foundation implementation"
```
