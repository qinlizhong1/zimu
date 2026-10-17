# SmartSubtitleSync V1.0 设计文档

日期：2026-10-17
状态：已获用户批准（对话中逐段确认）
需求来源：`需求.txt`（完整规格）+ `方案改进v1.txt`（对齐方案改进要求）

## 1. 概述

macOS Apple Silicon 桌面应用。用户输入一个中文讲解视频和一份与语音完全一致的完整中文讲稿（TXT，无时间戳），应用自动完成强制对齐、字幕切分、SRT 生成、字幕烧录，输出带中文字幕的 MP4。提供字幕表格编辑与免重对齐的重新导出。

### 核心诚实性原则（贯穿全项目）

- 不生成伪精确时间戳；未可靠对齐的内容标记 `needs_review`。
- 插值/推导时间戳必须标记 `estimated` 并记录策略。
- 置信度分数记录为"未校准算法分数"，不冒充概率。
- 性能、内存、精度指标只报告实测值。
- 全局质量分不得掩盖局部严重错误。

## 2. 已确认决策

| 决策 | 结论 | 依据 |
|---|---|---|
| 主对齐引擎 | MMS/wav2vec2 CTC + ctc-segmentation | 用户选型确认；真强制对齐，已知文本驱动 |
| 备用引擎 | faster-whisper + 字符级 DP | 需求文档模块四 |
| Python 版本 | 3.12，uv venv 管理 | 3.14 的 torch/PySide6 wheel 兼容性未验证，保守选择；不碰系统 Python |
| 项目位置 | `/Users/doushabao/selftools/zimu/SmartSubtitleSync/` | 用户环境 |
| 测试素材 | 当前无真实素材；合成音频自动化测试 + 真实视频手动验收步骤 | 目录探查 |
| 长音频策略 | 锚点两段式对齐（内存有界） | 方案改进v1 内存要求 |
| 备用 DP | 可信锚点 + banded DP（带宽受限） | 方案改进v1 复杂度要求 |

## 3. 环境基线（2026-10-17 实测）

- macOS arm64（Apple Silicon），Homebrew 6.0.12 可用
- Python 3.14.5（Homebrew，`/opt/homebrew/bin/python3`）
- uv 可用（`/opt/homebrew/bin/uv`）
- FFmpeg 8.1.2 / FFprobe（Homebrew）——**缺少 subtitles/ass 滤镜（无 libass）**，需检测并引导修复
- 中文字体：PingFang（fc-list 确认）、STHeiti 存在
- ctranslate2 4.8.3 有 cp314 macOS arm64 wheel（备用引擎可行性背书）

## 4. 架构与模块边界

```
SmartSubtitleSync/
├── main.py                      # 入口：环境自检 → PySide6 应用
├── app/
│   ├── core/                    # 纯 Python，零 Qt 依赖，全部可 pytest 直测
│   │   ├── media_probe.py       # ffprobe → VideoInfo
│   │   ├── audio_extractor.py   # ffmpeg → 16kHz mono WAV + 校验 + 临时目录管理
│   │   ├── script_normalizer.py # 原文↔规范化双向索引映射
│   │   ├── romanizer.py         # uroman 封装 + 罗马 token 映射（1:1/1:N/N:1/无）
│   │   ├── ctc_aligner.py       # MMS 主引擎：分块推理 + memmap + ctc-segmentation
│   │   ├── text_aligner.py      # 备用 DP：锚点系统 + banded DP
│   │   ├── speech_recognizer.py # faster-whisper 封装
│   │   ├── aligner_service.py   # 统一对齐接口：主引擎→质量门槛→局部修复→降级
│   │   ├── quality.py           # 全局+局部质量指标（双引擎两套标准）
│   │   ├── subtitle_segmenter.py
│   │   ├── subtitle_writer.py   # SRT 生成 + 写出后 re-parse 复核
│   │   ├── timeline_validator.py# 独立时间轴验证器
│   │   ├── video_renderer.py    # 烧录 + -progress 解析 + 输出验证
│   │   └── task_manager.py      # 阶段状态机编排（Qt 无关纯逻辑 + Qt 薄适配）
│   ├── models/                  # subtitle.py / alignment.py / task.py
│   ├── ui/                      # main_window.py / subtitle_editor.py / settings_dialog.py
│   └── utils/                   # paths.py / config.py / logging_config.py
├── tests/                       # unit / integration / reports
├── scripts/                     # install.sh / run.sh / generate_test_media.py
├── resources/                   # 默认配置
└── pyproject.toml / requirements.txt / README.md / CLAUDE.md
```

分层规则：`core/` 不 import PySide6；`ui/` 只通过 signal/slot 驱动 core；`models/` 是纯数据结构（dataclass）。

## 5. 数据模型

时间约定：内部统一 `float` 秒，区间左闭右开 `[start, end)`；仅 SRT 写出时转毫秒 `HH:MM:SS,mmm`。字符索引统一 Python Unicode 字符索引（非字节、非 UTF-16），左闭右开。

### TextMappingChain（四层索引链）

```
原文讲稿 → 规范化文本 → 罗马化 token 序列 → 对齐时间戳 → 原文范围
```

- 每层记录 `MappingUnit(orig_start, orig_end, next_start, next_end, kind)`
- `kind ∈ {one_to_one, one_to_many, many_to_one, unmappable}`
- 中文一字一罗马 token 为主（1:1）；英文单词整体罗马化为多 token（1:N）；删掉的标点/空白不进入下一层但保留索引跳转记录
- 最终字幕文本一律取原文范围切片，罗马化文本永不显示

### CharSpan（对齐原子单元）

```python
@dataclass
class CharSpan:
    orig_start: int; orig_end: int      # 原文字符索引
    t0: float | None; t1: float | None  # 秒；None=未对齐
    raw_score: float | None             # 引擎原始分数（未校准，非概率）
    method: str                          # mms_ctc | whisper_dp
    estimated: bool                      # 插值推导时间戳必须为 True
    estimate_strategy: str | None        # 如 char-proportional
    needs_review: bool
    review_reason: str | None
```

### SubtitleCue

```python
@dataclass
class SubtitleCue:
    index: int
    start: float; end: float
    lines: list[str]                     # 最多 2 行
    source_span: tuple[int, int]         # 原文范围
    quality: float | None                # 聚合自 CharSpan
    estimated_ratio: float               # 该 cue 中估算时间占比
    needs_review: bool
    edited_by_user: bool                 # 人工修正记录
```

## 6. 主对齐引擎（MMS + ctc-segmentation）

### 6.1 音频预处理

- FFmpeg 提取 16kHz 单声道 WAV 到任务临时目录，主备引擎共用
- 校验：采样率、声道、有效时长、文件完整性；记录视频时长 vs 音频时长差异
- 空音频、时长严重不一致（>2s）→ 明确报错
- 临时文件统一管理，正常结束/异常/取消都清理

### 6.2 分块推理（推理层，内存有界）

- 块长默认 30s（可配置），带重叠窗口（默认 1s），去重规则：每块丢弃前 `overlap_frames` 帧，时间偏移按块起点累加
- **帧时长从模型 config 卷积步长积运行时推导**，不假设固定 50Hz
- log-probs 逐块写入临时 `np.memmap` 文件 `[T, V] float32`，不累积 RAM
- 记录：推理耗时、输出帧数、分块参数、异常信息
- 明确边界：此层只保证**推理**内存有界；全局内存见 6.3

### 6.3 对齐层（ctc-segmentation，按预估 DP 内存分流）

- 预估 DP 矩阵内存 ≈ 文本状态数(≈2×token数) × 音频帧数 × 4B，Phase 0 实测校验该模型
- **短音频**（预估 < 2GB，约 ≤15 分钟）：整段一次 ctc-segmentation
- **长音频 → 锚点两段式**：
  1. 稀疏锚点（每隔 N 句取首句，N 由锚点段预估时长 ~2-5 分钟决定）对全音频粗对齐——锚点状态数小，DP 矩阵小
  2. 按锚点分数过滤漂移锚点（重复句子风险由分数 + 单调性约束兜底，丢弃情况入报告）
  3. 相邻可信锚点间：该音频区间 + 对应讲稿区间做全精度 ctc-segmentation，每段内存有界
  4. 段间边界检查（漏字/重复/时间间隙）后合并为全局时间戳
- 文本长度与音频长度明显不匹配时提前告警

### 6.4 中文文本处理要点

- 多音字/同音字：CTC 声学上下文消歧，映射层只记录不假设
- 阿拉伯数字/中文数字/单位/英文缩写/术语：规范化阶段保留映射（如 "GB" 整体处理），罗马化后 1:N 映射显式记录
- 讲稿书面表达与口播读法不一致：依赖 CTC 容错 + 局部低分标记，不强行对齐
- 标点/特殊符号：匹配时忽略但保留索引记录

### 6.5 置信度语义

`raw_score` 保留 ctc-segmentation 原始分数；报告注明"未校准算法分数，非概率"。若分数分布无区分度，允许置空，改用文本覆盖率/时间轴异常/局部一致性评估。

## 7. 备用引擎（faster-whisper + 字符级 DP）

### 7.1 转写

- `word_timestamps=True`；保留 ASR 原文、token 原始时间戳（与推导时间戳**分开存储**）、模型版本、参数、耗时
- 不假设中文 ASR 有精确逐字时间戳

### 7.2 锚点系统 + banded DP

1. 候选锚点生成：ASR 段边界 × 讲稿标点 × 局部文本相似度评分（多源，不只句号）
2. 锚点可信度评估 → 取可信锚点集
3. 锚点间 banded DP：限制 |讲稿位置 − ASR 位置| 偏移带宽，复杂度 O(n × bandwidth)，禁止无界 O(n·m) 全量矩阵
4. 锚点冲突或匹配质量不足 → 扩大带宽局部重试 → 仍失败 → `needs_review`
5. DP 处理：插入/删除/替换、ASR 漏字错字、多余识别、重复词句、中英混排、数字单位缩写、时间连续性

### 7.3 时间映射与插值

- token 原始起止时间保留
- token 含多个汉字时按字符比例插值，`estimated=true`，策略 `char-proportional`
- 未匹配片段：`needs_review=true` + 原文范围 + 原因 + 前后文上下文；禁止随机时间戳、按时长均分、强插相邻时段

## 8. 质量评估与自动降级（quality.py）

### 全局指标

文本覆盖率、未匹配比例、raw_score 均值与分布、时间倒序数、非法区间数、异常重叠数、首尾覆盖、异常静音、时间空洞、原文与对齐文本差异率。

### 局部指标（按句/短片段）

局部置信度、局部覆盖率、时间戳跳跃、单 token 异常时长、字符密度异常、重复文本错配检测（同文本多处出现时验证时间间隔合理性）、未匹配文本及前后文。

### 降级流程

```
MMS 对齐 → 全局检查 → 定位低质量局部片段 → 局部重对齐（缩小窗口重试）
→ 局部修复失败 或 全局不达标 → 切换 faster-whisper 备用
→ 备用仍不可靠片段 → needs_review → 报告记录（切换原因、位置、两套指标）
```

- MMS 与 Whisper 分数定义不同：**双套阈值独立校准**，集中配置于 `utils/config.py`，禁止直接比较原始分数
- 阈值初值由 Phase 5 合成样本实测标定；报告注明校准状态（合成/真实语料）

## 9. 字幕切分（subtitle_segmenter.py）

- 输入：CharSpan 序列 + 原文 + 停顿信息
- 规则优先级：句末标点 > 逗号/分号 > 语音停顿（>0.4s 可断）> 阅读速度（CPS 超限二次切分）
- 约束：每行默认 ≤18 中文字符（可配）、每条 ≤2 行、最短 0.8s / 最长 6s（可配）
- 术语/英文缩写/数字+单位不可拆分（不可断字符集合）
- 结束时间：最后字符结束时间 + 合理保留，但 ≤ 下一条开始时间；语音停顿真实保留
- 时间来源：真实对齐结果优先；局部估算允许但 cue 记录 `estimated_ratio`

## 10. SRT 生成与时间轴验证

- `timeline_validator.py` 独立验证：负值、超音频/视频时长、倒序、重叠、极短极长、毫秒舍入边界冲突
- SRT 写出：UTF-8、序号从 1 连续、`HH:MM:SS,mmm`、换行正确
- 写出后 **re-parse 复核**：重新解析生成的 SRT 再验一遍，确保常见播放器可读
- 异常信息可定位（字幕序号 + 原文片段预览）；验证器不静默修正——修正建议与对齐问题分开报告

## 11. 视频烧录（video_renderer.py）

- FFmpeg `subtitles` 滤镜（libass），MP4/H.264/AAC，保留原始分辨率帧率
- 烧录前自检：subtitles 滤镜存在性（当前机器缺失，需引导修复）、字体存在性
- 中文字幕样式：ASS `ForceStyle`（字体/字号/颜色/描边/位置），PingFang 默认
- 进度：`-progress pipe:1` 解析真实进度；支持取消（终止子进程）；不覆盖原视频
- 输出验证：存在、可读、时长合理（与源差 <5%）、音视频流完整
- 烧录失败：保留 SRT + 报告 + 可读错误

## 12. GUI 与任务管理

### 三视图

1. **主窗口**：视频/讲稿/输出目录选择、开始、取消、进度条、当前阶段、日志区、输出路径、打开输出目录
2. **字幕编辑器**：表格（序号/起止时间/文本/质量/needs_review），支持改文本、改时间、删除、上下移、重新生成 SRT、重新烧录——**不重跑对齐**
3. **设置对话框**：对齐方案、ASR 档位、每行字数、行数、最短最长时长、字体字号颜色描边位置、编码质量、是否生成 SRT、是否保留中间结果

### 任务管理

- QThread + QObject Worker；阶段状态机：探测→提取→主对齐→(质量门槛/降级/备用)→切分→SRT→烧录→验证
- 每阶段真实进度（ffmpeg 按 out_time；对齐按块数；DP 按行）——禁止定时假进度
- 协作式取消点 + ffmpeg 子进程终止；窗口关闭时运行中任务弹窗确认
- 同输出文件防并发锁
- 错误时保留有价值的中间结果（SRT/报告/日志）

## 13. 输出文件规范

输出目录生成（文件名基于输入视频名，冲突自动加后缀）：

- `<name>_subtitled.mp4` — 烧录字幕视频
- `<name>.srt` — 独立字幕
- `<name>_alignment_report.json` — 视频信息、讲稿信息、模型与参数、对齐方案、映射链路统计、每 cue 质量与异常、未匹配讲稿/语音清单、时间轴异常、人工修正记录、引擎切换原因、指标校准状态
- `logs/<task-id>/` — 任务日志

## 14. 测试策略

### 单元测试（pytest）

文本规范化（空讲稿/普通/中英混排/数字缩写/标点差异/连续空行/全半角/BOM/长文本/重复句/索引映射）；映射 1:N、N:1、无映射；罗马化；分块时间偏移；重叠窗口去重；帧时间换算；DP 插入/删除/替换/重复/锚点冲突；needs_review；时间戳合法性全集；SRT 毫秒转换与 re-parse；自动降级逻辑；临时文件清理（正常/异常/取消）。

### 集成测试

- 合成音频（macOS `say` 生成）跑通全管线：探测→提取→对齐接口→字幕→烧录→输出检查；明确标注"合成数据不能证明真实语音精度"
- 真实素材（如有）：语速快慢、长停顿、数字单位、中英混排、术语、重复句、长视频、末尾静音、难识别片段

### 测试报告（脚本自动产出 JSON，禁止编造）

音频时长、总处理耗时、**峰值内存（实测）**、文本覆盖率、未匹配比例、needs_review 数量与比例、MMS 成功率与降级率、备用成功率、各样本失败原因。

## 15. 依赖、许可证与安装

### Phase 0 依赖 spike（实测后锁定版本）

torch / torchaudio（macOS arm64 CPU wheel）、transformers、MMS 对齐模型权重、uroman、ctc-segmentation（**核查锁定版本上游 LICENSE 文件并记录到依赖文档**）、faster-whisper、ctranslate2、PySide6、numpy。

- 模型缓存到应用目录（HF_HOME 指定），支持离线复用，下载失败给手动指引
- MMS 依赖链安装失败 → 如实记录，备用引擎自动成为默认（统一接口，架构允许）

### 安装脚本（install.sh）

检查 macOS/Python 版本 → 检查 Homebrew → 检查 FFmpeg/FFprobe 及 subtitles 滤镜（缺失给修复指引）→ uv 创建 3.12 venv → 安装锁定依赖 → 关键模块 import 自检 → 模型下载与缓存说明。

### 启动脚本（run.sh）

检查 venv 与依赖 → 启动 PySide6 → 错误输出到日志 → 失败给明确提示。

## 16. 实施阶段

| 阶段 | 内容 | 验证 |
|---|---|---|
| P0 | 依赖 spike：安装全部依赖、下载模型、ctc-segmentation 内存模型实测、许可证清单 | 依赖验证脚本通过 |
| P1 | 基础模块 TDD：script_normalizer、romanizer 映射链、timeline_validator、quality、models | 单测绿 |
| P2 | 双引擎：ctc_aligner（含锚点两段式）、speech_recognizer、text_aligner | 合成音频对齐误差在报告中 |
| P3 | aligner_service 降级、subtitle_segmenter、subtitle_writer、video_renderer、task_manager | 集成测试 |
| P4 | GUI 三视图 + Worker 接线 | 手动 GUI 验收 |
| P5 | 全量测试 + 测试报告 + 真实视频手动验收步骤 | 报告产出 |
| P6 | README/CLAUDE.md/安装启动脚本/已知限制 | 文档完整 |

## 17. 验收标准

需求文档 §19 全部 15 条 + 改进文档"最终验收原则"8 条，重点：

1. Apple Silicon 本地运行，无 CUDA 依赖
2. 主备双引擎统一接口、独立质量标准、自动降级可观测
3. 全链路映射可追溯，字幕文本来自原文
4. 无伪时间戳；估算有标记；未匹配有 needs_review
5. GUI 后台任务不阻塞；字幕可编辑并免重对齐重导出
6. 峰值内存/耗时/精度全部实测报告

## 18. 已知风险与开放项

| 风险 | 缓解 |
|---|---|
| MMS 对中文真实语音对齐精度未验证 | P0 spike 实测；不达标自动降级路径已内建 |
| ctc-segmentation DP 内存模型估算不准 | P0 用不同长度音频实测峰值内存，修正分流阈值 |
| 本机 ffmpeg 缺 libass | 安装脚本检测 + 引导 `brew reinstall ffmpeg`；烧录前运行时自检 |
| uroman 中文罗马化丢声调降低区分度 | 依赖 CTC 上下文容错；局部低分标记；备用引擎兜底 |
| 重复句子锚点漂移 | 锚点分数过滤 + 单调性约束 + 丢弃记录 |
| Python 3.12 下某依赖无 wheel | P0 锁定实测版本；失败换 3.13 重测 |
