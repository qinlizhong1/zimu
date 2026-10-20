# 视频工作流整合设计：transfer_vedio_v2 × SmartSubtitleSync

日期：2026-10-21 ｜ 状态：待用户批准 ｜ 分支：feature/vedio_full

## 1. 意图与动机

用户现在用两个工具串行工作：

- **transfer_vedio_v2**（英文视频 → 中文配音）：URL 下载 → faster-whisper ASR → DeepSeek 翻译 → Edge-TTS 配音 → 合成无中文字幕的配音视频；改译文后 `--compose-only` 增量重配音。
- **SmartSubtitleSync**（本项目，中文讲稿 → 字幕）：MMS/whisper 对齐 + 中文切分 + SRT 校验 + 分辨率自适应烧录。

痛点：第二步到第三步靠手工搬运（配音视频 + 定稿译文 → 手动喂给 SmartSubtitleSync），且两套环境/两套入口。整合为**一个应用、一条三步手工流水线、CLI 与 GUI 双入口**。

## 2. 用户流程（用户拍板，不可改）

三步流水线，**每步手工触发、允许人工介入**（不做一键端到端）：

1. **步骤① 下载翻译配音**：贴 URL → 下载 → ASR → 翻译 → TTS 配音 → **无中文字幕**的配音视频。
2. **步骤② 人工润色译文**：编辑译文（GUI 表格或改文件 + CLI）→ 仅对改动段增量重合成配音。仍无中文字幕。
3. **步骤③ 嵌入中文字幕**：时间戳**直接用配音时段窗口**（不重跑 MMS 对齐）→ 本项目中文切分（每行字数/标点/停顿断句）→ SRT 生成 + re-parse 校验 → 烧录（字号占宽自适应 + 环境自检）→ 输出验证 + 报告。

其他用户决定：

- CLI 全程保留（用户现习惯在命令行跑步骤①②），GUI 同步搬入。
- GUI 第一屏**两个入口并排**：「视频翻译工作流」+「讲稿对齐」（原模式）。
- MMS 对齐引擎不删，作为"讲稿对齐"入口的核心保留。

## 3. 目标

1. 一个仓库（zimu）一个应用：三步工作流 CLI 与 GUI 双入口可用
2. 步骤③ 自动衔接步骤②产物（任务目录内直取，无手工搬运）
3. v2 的 180 个提交历史经 subtree 合并保留
4. 最终单一 venv（Python 3.12），edge-tts 补丁问题彻底解决（升级或固化）
5. 合并期间双 venv 隔离，main 分支随时可跑原功能

## 4. 非目标 / 反目标

- **非目标**：一键全自动三步；重写 v2 可工作的引擎（Pydantic/yaml/loguru 原样保留，边界处转换）；本期接入 v2 未使用的 dag_executor/state_manager 地基；GUI 视频预览/时间轴（v2 半成品 UI 不复活，工作台卡片式即可）
- **反目标**：伪造时间戳/虚假成功状态（沿用本项目诚实性体系）；把步骤③做成必须重对齐（用户已选 A：直接用配音窗口）

## 5. 约束

- macOS Apple Silicon；ffmpeg-full（libass，勿被常规 ffmpeg formula 覆盖）
- `av>=14,<15` 版本锁对统一 venv 全局适用
- `DEEPSEEK_API_KEY` 等环境变量与 `~/.video_translator/config.yaml` 覆盖机制沿用
- 模型缓存目录约定（HF_HOME 指向应用内）沿用
- v2 活跃开发中（发音规范化刚完成），合并以**当前 main 快照**为准，后续增量由用户决定是否同步

## 6. 架构

### 6.1 代码布局

```
SmartSubtitleSync/
├── app/                    # 现有（对齐/切分/烧录/任务）
│   ├── ui/workflow_window.py      # 新：工作台主窗（两入口）
│   ├── ui/translation_editor.py   # 新：步骤②译文编辑器
│   └── core/workflow/             # 新：三步编排（薄层，调 v2 服务 + 现有 core）
├── video_translator/       # v2 subtree 原样合入（包名不变，CLI 不变）
└── tests/ workflow 测试挂在现有 tests/ 下；v2 自带 tests/ 随包合入、独立配置
```

- 三步编排放 `app/core/workflow/`，GUI worker 与 CLI 子命令都调它（薄壳原则）
- 步骤①②的实现主体仍是 v2 的 `services/pipeline_runner` 与 `_run_compose_only`，编排层只做参数传递与产物定位

### 6.2 步骤③数据流（核心桥接）

```
v2 output/input_zh.json（每段：原文/译文/窗口 [start,end]/TTS 实际时长）
  → 桥接转换器：段窗口展开为 CharSpan 序列
     （段内字符共享段时间，estimated=False：窗口是配音事实而非推导；
      段边界即硬断点）
  → subtitle_segmenter 断句切分（段边界优先级最高，次之标点/停顿）
  → subtitle_writer 写 SRT + re-parse 校验
  → video_renderer 烧录（字号占宽自适应）+ verify_output + 报告
```

注意：切分器现有断点优先级需插入"段边界最高优先"一级；CharSpan 的 raw_score 置 None（无引擎分数），meta 记 `{"timing_source": "tts_window", "segment_count": N}`。

### 6.3 GUI

- 第一屏两入口卡片：「视频翻译工作流」（新）、「讲稿对齐」（现有主窗，入口改为二选一）
- 工作台：URL 输入/本地文件 → 任务卡片显示三步状态（未开始/完成/产物路径），每步一个"执行"按钮 + 进度/取消（复用 PipelineWorker 模式）；已有任务可"打开任务目录"续做②③
- 步骤②编辑器：表格（时间/原文/译文），改译文 → 保存 → "重新合成配音"按钮调 compose-only 服务；不重跑 ASR
- 步骤③按钮：一键执行（吃任务目录内 input_zh + 最新视频）

### 6.4 任务目录（一个任务贯穿三步）

```
<任务根>/
├── downloads/    # 源视频（v2 约定）
├── tts/          # 每段配音 mp3（v2 约定）
├── output/       # input_zh.json/srt、配音成片（v2 约定）
└── subs/         # 步骤③产物：最终 srt、烧录成片、对齐报告（本项目约定）
```

### 6.5 配置（我的调用：暂不合并两套体系）

- 翻译链路（ASR/翻译/TTS/下载）：v2 的 yaml + env + `~/.video_translator/config.yaml` 覆盖，原样
- 字幕链路（切分/烧录/输出）：本项目 `resources/default_config.json`，原样
- 文档写明各管哪段；统一成一套是后续优化项，不阻塞

### 6.6 环境策略

- **过渡期**：两个 venv 并存（zimu 3.12 / v2 3.14），GUI 步骤①②通过子进程调 v2 CLI 实现（最稳，零依赖冲突），步骤③进程内跑
- **终态**：单一 3.12 venv，v2 依赖并入 `requirements.in`（含 `av>=14,<15` 全局约束），GUI 不再走子进程
- **edge-tts**：升级 7.3.1 真机冒烟（合成一段验证 #491 端点已内置）；失败则 post-install 补丁脚本固化，写入 CLAUDE.md 警示

## 7. 分阶段（后续 writing-plans 细化为任务）

| 阶段 | 内容 | 验证 |
|---|---|---|
| P0 侦查 | edge-tts 7.3.1 冒烟；v2 依赖 3.12 可装性；subtree 试合并 | 冒烟音频产出 |
| P1 合仓 | subtree 合入 + 双 venv 验证双方 CLI 可跑 | 两套测试全绿 |
| P2 桥接 | 步骤③ CLI 链路（input_zh→切分→烧录） | 真实任务端到端 |
| P3 GUI | 工作台两入口 + 三步卡片 + 译文编辑器 | 手动验收清单 |
| P4 统一 | 单 venv 3.12 + 全量回归 + 报告 | 全测绿 |

## 8. 我的调用（用户可否决）

1. 应用/仓库名暂不改；GUI 标题改「视频工作台」
2. GUI 步骤①②过渡期走子进程调 v2 CLI（而非直接 import 其 asyncio 服务），换稳定性
3. 两套配置文件并存（6.5）
4. v2 的 dag_executor/state_manager 保留不合入主链路

## 9. 已决事项（用户拍板）

1. **v2 原仓库保留继续独立开发**（不归档）。含义：合入 zimu 的是当前 main 快照；v2 后续改进（如发音规范化迭代）与 zimu 内的副本各自演化，需要时手工同步（重新 subtree pull 或挑 cherry-pick）。zimu 内副本的改动**不回传** v2。
2. **步骤③产物**：烧录成片命名 `<名>_final.mp4`，默认同时保留外挂 srt。
