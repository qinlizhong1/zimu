# Video Translator — 系统架构设计规格

Date: 2026-06-10 | Status: Approved

---

## 1. 项目目标

开发一个桌面端视频翻译软件，将英文视频自动翻译为中文字幕和中文配音。目标用户为个人开发者，运行环境为 macOS Apple Silicon。

## 2. 约束条件

| 约束 | 值 |
|------|-----|
| 平台 | macOS Apple Silicon (M系列) |
| GPU | 不可用 (无 CUDA)，CPU 推理 |
| 翻译引擎 | DeepSeek API (OpenAI 兼容接口) |
| TTS 引擎 | CosyVoice (默认), Edge-TTS (可选/降级) |
| ASR 模型 | large-v3-turbo (默认), large-v3 (可选) |
| 分发方式 | 源码运行，系统 FFmpeg |
| 字幕时长 | 每条 15-35 秒 (可配置) |
| 处理速度目标 | 1 小时视频 5-15 分钟 |
| 流水线模式 | 混合: 默认全自动, 可随时暂停介入编辑 |

## 3. 架构方案

**方案 C: 分层 + asyncio + ProcessPoolExecutor**

```
UI (PySide6/qasync) → Services (asyncio Orchestrator) → Core (Plugin Interfaces)
                              ↕
                 State Store (SQLite WAL mode)
```

### 3.1 分层

| 层 | 职责 | 技术 |
|----|------|------|
| UI Layer | 视频预览、字幕编辑器、时间轴、控制面板 | PySide6 + qasync |
| Service Layer | DAG 流水线编排、状态管理、下载服务 | asyncio |
| Core Layer | ASR/翻译/TTS/字幕优化/导出 插件实现 | 各引擎 SDK |
| Infrastructure | 配置、日志、缓存、重试 | YAML + loguru |

### 3.2 并发模型

| 任务类型 | 执行方式 | 典型操作 |
|----------|----------|----------|
| I/O 密集型 | asyncio (主进程) | API 调用、下载、文件读写 |
| CPU 密集型 | ProcessPoolExecutor | Whisper 推理、CosyVoice 推理、FFmpeg |
| UI 更新 | Qt Main Thread | 渲染、用户交互 |

### 3.3 插件注册

所有 Core 模块通过统一的 ABC 接口定义契约，通过 Plugin Registry 注册和发现。添加新引擎只需实现接口并注册。

## 4. 核心插件接口

### 4.1 ASR Engine

```python
class ASREngine(ABC):
    @abstractmethod
    async def transcribe(audio_path: Path, language: str = "en") -> list[RawSegment]: ...

class RawSegment(BaseModel):
    start: float
    end: float
    text: str
    confidence: float  # 0-1
```

实现: FasterWhisper(large-v3-turbo), FasterWhisper(large-v3)

### 4.2 Translator

```python
class Translator(ABC):
    @abstractmethod
    async def translate_batch(
        segments: list[SubtitleSegment],
        source_lang: str = "en",
        target_lang: str = "zh",
        glossary: dict | None = None,
    ) -> list[SubtitleSegment]: ...
```

实现: DeepSeekTranslator (OpenAI-compatible API)

### 4.3 TTS Engine

```python
class TTSEngine(ABC):
    @abstractmethod
    async def synthesize(
        segments: list[SubtitleSegment],
        voice: str = "default",
        speed: float = 1.0,
        pitch: float = 0.0,
    ) -> list[TTSResult]: ...

class TTSResult(BaseModel):
    segment_index: int
    audio_path: Path
    duration: float  # 实际生成音频时长, 用于同步计算
```

实现: CosyVoiceEngine (默认), EdgeTTSEngine (降级后备)

### 4.4 VideoExporter

```python
class VideoExporter(ABC):
    @abstractmethod
    async def export(
        video_path: Path,
        subtitles: list[SubtitleSegment],
        audio_segments: list[TTSResult],
        output_path: Path,
        config: ExportConfig,
    ) -> Path: ...
```

实现: FFmpegExporter

## 5. SegmentOptimizer

位于 ASR 和 Translator 之间的关键中间件。

### 5.1 算法 (三阶段)

1. **Merge (贪婪合并)**: 逐段追加, 直到累计时长接近 max_duration
2. **Split (语义拆分)**: 对超长组, 在句号/问号/长停顿处切分
3. **Adjust (边界微调)**: 短段落从相邻组借句子, 对齐静音点

### 5.2 接口

```python
class SegmentOptimizer:
    def __init__(
        min_duration: float = 15.0,
        max_duration: float = 35.0,
        semantic_split_chars: str = ".!?\n",
        min_silence_gap: float = 0.3,
    ): ...

    def optimize(
        raw_segments: list[RawSegment],
        silence_intervals: list[tuple[float,float]] | None = None
    ) -> OptimizeResult: ...

class OptimizeResult(BaseModel):
    segments: list[SubtitleSegment]
    merge_log: list[MergeAction]  # debug 可视化

class MergeAction(BaseModel):
    action: Literal["merge", "split", "adjust"]
    input_indices: list[int]
    output_index: int
    reason: str
```

### 5.3 配置

- min/max duration 可配置 (默认 15-35s)
- 语义分割字符可配置
- merge_log 支持 debug 时间轴可视化

## 6. DAG Pipeline

### 6.1 拓扑结构

```
DOWNLOAD → EXTRACT_AUDIO → TRANSCRIBE → OPTIMIZE → TRANSLATE → SYNTHESIZE → COMPOSE → EXPORT
                                                                          ↘ BURN_SUBTITLE ↗
```

分支: COMPOSE (软字幕) 与 BURN_SUBTITLE (硬字幕) 并行, 在 EXPORT 汇合。

### 6.2 节点模型

```python
class PipelineNode(BaseModel):
    name: str
    executor: Literal["asyncio", "process_pool"]
    inputs: list[str]     # 依赖的上游节点名
    output_key: str       # 输出在 PipelineState 中的 key

    def is_dirty(state: PipelineState) -> bool:
        return state.node_versions.get(self.name, 0) < max(
            state.node_versions.get(dep, 0) for dep in self.inputs
        )
```

### 6.3 执行逻辑

1. 从目标节点反向拓扑排序, 找出所有需要执行的节点
2. 只执行 is_dirty = True 的节点
3. 每节点完成后: 更新 state, bump version, 持久化

### 6.4 局部重跑场景

| 用户操作 | 脏节点 | 重跑范围 |
|----------|--------|----------|
| PAUSED 后编辑字幕译文 | translate, synthesize, compose, export | 跳过 translate(已手动改), 仅 synthesize→export |
| 切换 TTS 引擎 | synthesize, compose, export | 保留 ASR+翻译, 重跑 synthesize→export |
| 切换字幕模式 (软↔硬) | burn_subtitle, export | 仅重跑 burn_subtitle→export |
| 切换 ASR 模型 | transcribe, optimize, translate, ... | 全部重跑 |

### 6.5 暂停/恢复

- **暂停**: 等待当前节点完成 → save to SQLite → 状态=PAUSED → 解锁 UI 字幕编辑器
- **恢复**: load from SQLite → compute_execution_plan → 只跑脏节点
- **从指定阶段重跑**: 清空该节点及下游 version, 标记脏, 执行

## 7. 数据模型

### 7.1 核心模型

```python
class VideoSource(BaseModel):
    type: Literal["local", "youtube", "bilibili", "twitter", "tiktok"]
    path: Path | None
    url: str | None

class TaskConfig(BaseModel):
    asr_model: Literal["large-v3", "large-v3-turbo"] = "large-v3-turbo"
    translator: str = "deepseek"
    tts_engine: str = "cosyvoice"
    tts_voice: str = "zh-female-1"
    tts_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    segment_min: float = 15.0
    segment_max: float = 35.0
    subtitle_mode: Literal["soft", "burn"] = "burn"
    export_codec: Literal["h264", "h265"] = "h264"
    export_container: Literal["mp4", "mkv"] = "mp4"

class RawSegment(BaseModel):
    start: float; end: float; text: str; confidence: float

class SubtitleSegment(BaseModel):
    index: int
    start: float; end: float
    text: str                         # 原文
    translated_text: str | None       # 译文
    confidence: float = 0.0
    locked: bool = False              # 用户锁定, 不被重跑覆盖
    edited_by_user: bool = False      # 用户是否手动编辑过

class TTSResult(BaseModel):
    segment_index: int
    audio_path: Path
    duration: float
    engine: str

class PipelineState(BaseModel):
    task_id: str
    created_at: datetime; updated_at: datetime
    status: PipelineStatus
    config: TaskConfig
    source: VideoSource | None
    video_path: Path | None; audio_path: Path | None
    raw_segments: list[RawSegment] | None
    subtitles: list[SubtitleSegment] | None
    tts_results: list[TTSResult] | None
    node_versions: dict[str, int] = {}  # DAG 脏检测
    error: str | None = None
```

### 7.2 关键设计决策

- `SubtitleSegment.locked`: 用户锁定某条字幕, 重跑翻译不覆盖
- `edited_by_user`: 区分自动生成 vs 手动编辑, 恢复时可决策
- `node_versions`: DAG 脏检测 — 子节点版本 < 父节点版本 = 需重跑

### 7.3 持久化方案: SQLite WAL Mode

放弃 JSON 单文件快照，改用 SQLite WAL mode。原因:

- JSON 全量序列化在数百条字幕时成为 I/O 瓶颈
- 字幕增量编辑时无需全量覆写，SQLite 支持行级 UPDATE
- WAL mode 支持并发读（UI 读进度）与写（Pipeline 保存状态）
- 崩溃恢复: WAL journal 保证原子性

#### Schema

```sql
-- 任务元数据 (单行)
CREATE TABLE task (
    task_id      TEXT PRIMARY KEY,
    status       TEXT NOT NULL DEFAULT 'IDLE',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    config_json  TEXT NOT NULL,        -- TaskConfig JSON
    source_json  TEXT,                  -- VideoSource JSON
    video_path   TEXT,
    audio_path   TEXT,
    error        TEXT,
    progress     REAL DEFAULT 0.0
);

-- DAG 节点版本 (用于脏检测)
CREATE TABLE node_version (
    task_id      TEXT,
    node_name    TEXT,
    version      INTEGER DEFAULT 0,
    PRIMARY KEY (task_id, node_name)
);

-- 字幕段落 (核心表, 逐行更新)
CREATE TABLE subtitle (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id         TEXT NOT NULL,
    segment_index   INTEGER NOT NULL,
    start_time      REAL NOT NULL,
    end_time        REAL NOT NULL,
    text            TEXT NOT NULL,          -- 原文
    translated_text TEXT,                   -- 译文
    confidence      REAL DEFAULT 0.0,
    locked          INTEGER DEFAULT 0,      -- boolean
    edited_by_user  INTEGER DEFAULT 0,      -- boolean
    UNIQUE(task_id, segment_index)
);

-- TTS 结果
CREATE TABLE tts_result (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id         TEXT NOT NULL,
    segment_index   INTEGER NOT NULL,
    audio_path      TEXT NOT NULL,
    duration        REAL NOT NULL,
    engine          TEXT NOT NULL
);

-- 启用 WAL mode
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;  -- WAL 下安全, 且比 FULL 快
```

#### 存储路径

```
~/.video_translator/tasks/{task_id}/state.db
```

#### StateManager 接口

```python
class StateManager:
    def __init__(self, db_path: Path): ...

    # Task CRUD
    async def create_task(self, config: TaskConfig) -> str: ...  # returns task_id
    async def get_task(self, task_id: str) -> PipelineState: ...
    async def update_task_status(self, task_id: str, status: PipelineStatus): ...

    # Subtitle CRUD (增量操作, 非全量覆写)
    async def save_subtitles(self, task_id: str, segments: list[SubtitleSegment]): ...
    async def get_subtitles(self, task_id: str) -> list[SubtitleSegment]: ...
    async def update_subtitle(self, task_id: str, index: int, **fields): ...  # 单条更新

    # TTS
    async def save_tts_results(self, task_id: str, results: list[TTSResult]): ...

    # Node version (DAG 脏检测)
    async def bump_node_version(self, task_id: str, node: str): ...

    # Raw segments (JSON blob, 只写一次)
    async def save_raw_segments(self, task_id: str, segments: list[RawSegment]): ...
```


## 8. UI 布局

五大区域:

| 区域 | 组件 | 职责 |
|------|------|------|
| Video Preview (左) | QVideoWidget | 视频播放、字幕叠加预览、拖拽导入 |
| Subtitle Editor (右上) | QTableView + QTextEdit | 列表浏览、双击编辑原文/翻译、时间调整 |
| Engine Settings (右中) | QComboBox + QSlider | 引擎切换、参数调整 |
| Timeline (下) | QGraphicsView (自定义) | 字幕块拖拽、音频波形、缩放 |
| Control Bar (底) | QToolBar + QProgressBar | 流水线控制、进度、实时日志 |

Communication: PipelineManager → Qt Signals → UI Components

## 9. 配置管理

### 9.1 优先级

```
CLI args > env vars > ~/.video_translator/config.yaml > defaults
```

### 9.2 YAML 结构

```yaml
engines:
  deepseek:
    api_key: ${DEEPSEEK_API_KEY}
    base_url: https://api.deepseek.com/v1
    model: deepseek-chat
  cosyvoice:
    model_path: ~/.video_translator/models/cosyvoice
  edge_tts:
    voice: zh-CN-XiaoxiaoNeural

asr:
  model: large-v3-turbo
  device: cpu
  compute_type: int8

segment:
  min_duration: 15
  max_duration: 35

export:
  ffmpeg_path: /opt/homebrew/bin/ffmpeg

limits:
  max_concurrent_api_calls: 5
  process_pool_workers: 4
```

### 9.3 敏感信息

API Key 通过 `${ENV_VAR}` 语法引用环境变量, 不入库。

## 10. 错误处理

### 10.1 重试策略

翻译 API: 指数退避, 最多 3 次, base 1s, max 60s, 仅对 429/5xx 重试。

### 10.2 各阶段失败处理

| 阶段 | 失败处理 | 恢复方式 |
|------|----------|----------|
| Download | 重试 3 次 → 暂停通知用户 | 换链接/手动导入后续 |
| ASR | 模型加载失败 → 暂停 | 排查后点击继续 |
| Translate | 退避重试 → 失败后暂停 | 可切换引擎后重跑该阶段 |
| TTS | CosyVoice 崩溃 → 自动回退 Edge-TTS | 自动降级, 完成后通知 |
| Export | FFmpeg 错误 → 暂停 | 排错后重跑 export |

## 11. 目录结构

```
video_translator/
├── app/                  # 入口 + DI 容器
│   ├── main.py
│   └── container.py      # Plugin Registry
├── ui/                   # PySide6 界面
│   ├── main_window.py
│   ├── video_preview.py
│   ├── subtitle_editor.py
│   ├── timeline.py
│   ├── control_bar.py
│   ├── engine_settings.py
│   └── styles/
├── core/                 # 插件接口 + 实现
│   ├── asr/              # base.py + faster_whisper.py
│   ├── translator/       # base.py + deepseek.py
│   ├── tts/              # base.py + cosyvoice.py + edge_tts.py
│   ├── subtitle/         # parser.py + optimizer.py
│   └── exporter/         # base.py + ffmpeg.py
├── services/             # asyncio 编排
│   ├── pipeline_manager.py
│   ├── dag_executor.py
│   ├── state_manager.py
│   ├── download_service.py
│   └── sync_service.py
├── models/               # Pydantic 模型
│   ├── segment.py
│   ├── task.py
│   └── audio.py
├── config/               # YAML 配置
│   ├── settings.py
│   └── default.yaml
└── utils/
    ├── logger.py
    ├── retry.py
    └── ffmpeg_utils.py
```

## 12. 关键依赖

| 包 | 版本 | 用途 |
|----|------|------|
| pyside6 | >=6.6 | UI |
| qasync | >=0.27 | Qt ↔ asyncio |
| faster-whisper | >=1.0 | ASR |
| openai | >=1.0 | DeepSeek API |
| edge-tts | >=6.1 | TTS 降级 |
| pydantic | >=2.5 | 数据模型 |
| pydantic-settings | >=2.1 | YAML 配置加载 |
| aiosqlite | >=0.20 | SQLite 异步访问 |
| loguru | >=0.7 | 日志 |
| yt-dlp | >=2024.1 | 视频下载 |
| librosa | >=0.10 | 音频静音检测 |

## 13. Phase 1 范围外

以下不在本次架构设计范围内, 后续阶段再细化:

- 具体翻译 prompt 设计
- 音视频同步算法细节
- FFmpeg 命令参数细节
- CosyVoice 模型下载/部署流程
- 单元测试用例设计
- 打包发布方案
