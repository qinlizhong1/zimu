# 视频工作流整合实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 transfer_vedio_v2（英文视频→中文配音）合入本项目，形成"下载翻译配音 → 人工润色 → 嵌入中文字幕"三步手工流水线，CLI 与 GUI 双入口，原讲稿对齐模式保留。

**Architecture:** v2 经 `git subtree` 原样合入 `SmartSubtitleSync/video_translator/`（180 提交历史保留，内部不重构）；新增 `app/core/workflow/` 薄编排层——步骤①②经子进程调 v2 CLI（过渡期双 venv 隔离），步骤③进程内复用本项目切分/SRT/烧录；桥接层把 v2 的 `<stem>_zh.json` 配音窗口转换为切分器输入。GUI 新增工作台主窗（两入口并排）。

**Tech Stack:** 现有两栈不动——zimu（Python 3.12/torch/MMS/PySide6/json 配置）+ v2（Pydantic/yaml/asyncio/edge-tts）。

**Spec:** `docs/superpowers/specs/2026-10-21-video-workflow-merge-design.md`

## Global Constraints

- Python 3.12（zimu venv）；`av>=14,<15` 全局锁；ffmpeg-full（libass）
- 时间戳诚实性体系沿用：不伪造/拉伸时间戳；未匹配→needs_review
- 步骤③时间戳直接用配音窗口（`<stem>_zh.json` 的 start/end），不重跑 MMS 对齐
- 步骤③产物：`<stem>_final.mp4` + 外挂 `<stem>_final.srt`（默认都保留）
- v2 代码 subtree 原样合入，不修改其内部实现（bug 修复除外，记 ruling）
- v2 原仓库保留独立开发；合入的是当前 main 快照（be88609）
- 任务目录：`downloads/ tts/ output/`（v2 约定）+ `subs/`（步骤③产物）

## Review Focus（计划测试未覆盖、最可能咬人的五类输入）

1. `_zh.json` 窗口时间倒序/重叠（用户手改或 v2 异常输出）→ 桥接层如实报错，不静默产出倒序 cue（Task 4 测试钉入）
2. 某段 `translation` 为空（翻译失败段）→ 跳过该段并在 Issues 记录，不伪造空字幕（Task 4）
3. 译文段超 36 字 → 段内二次切分照常生效（Task 4）
4. v2 venv 路径失效 / CLI 非零退出 → 可读错误 + 修复指引，不崩 GUI（Task 3）
5. 先跑步骤③但任务目录缺 `_zh.json` / 缺配音成片 → 明确提示"需先完成步骤②"（Task 5）

---

### Task 1: P0 侦查——edge-tts 7.3.1 冒烟 + v2 依赖 3.12 可装性

**Files:**
- Modify: `SmartSubtitleSync/CLAUDE.md`（记录结论）

**Interfaces:**
- Produces: 两项结论（edge-tts 7.3.1 是否内置 msedgeservices 端点；v2 依赖在 3.12 的可装性），写入 CLAUDE.md，Task 9 依赖

- [ ] **Step 1: edge-tts 7.3.1 冒烟**——临时 venv 装 `edge-tts==7.3.1`，跑真实合成（中文一句），验证不再 403：

```bash
uv venv /tmp/ett_test --python 3.12 && uv pip install --python /tmp/ett_test/bin/python "edge-tts==7.3.1"
/tmp/ett_test/bin/edge-tts --voice zh-CN-XiaoxiaoNeural --text "缓存测试" --write-media /tmp/ett_test/out.mp3
```
Expected: 退出码 0，mp3 非空。失败（仍 403）→ 记录需固化 post-install 补丁方案
- [ ] **Step 2: v2 依赖 3.12 可装性**——`uv pip install --python SmartSubtitleSync/.venv/bin/python --dry-run -r` v2 依赖清单（pydantic pydantic-settings aiosqlite loguru pyyaml openai edge-tts pypinyin yt-dlp pytesseract Pillow pyside6 qasync）
Expected: 可解析（无版本冲突；`av` 不被降级）
- [ ] **Step 3: 结论写 CLAUDE.md**（edge-tts 补丁风险段更新）+ commit `docs: P0 侦查结论`

### Task 2: subtree 合入 v2 + 双环境可跑验证

**Files:**
- Create: `SmartSubtitleSync/video_translator/`（subtree 整树，含其 tests/pyproject/docs）
- Modify: `.gitignore`（v2 带入的运行时目录若有）

**Interfaces:**
- Produces: `SmartSubtitleSync/video_translator/` 可用 v2 原 venv（`/Users/doushabao/selftools/transfer_vedio_v2/.venv/bin/python`，Python 3.14 含 edge-tts 补丁）运行；Task 3 的子进程调它

- [ ] **Step 1: subtree 合入**（在 zimu 仓库根）：

```bash
git subtree add -P SmartSubtitleSync/video_translator /Users/doushabao/selftools/transfer_vedio_v2 be88609 --squash
```
Expected: 合入成功，`SmartSubtitleSync/video_translator/video_translator/`（v2 的包在其仓库根的 `video_translator/`，subtree 后为 `SmartSubtitleSync/video_translator/video_translator/`——双层目录，**记 ruling：可接受，不动**，PYTHONPATH 指向 `SmartSubtitleSync/video_translator` 即可 import `video_translator.*`）
- [ ] **Step 2: v2 测试套件在新路径跑通**：`cd SmartSubtitleSync/video_translator && /Users/doushabao/selftools/transfer_vedio_v2/.venv/bin/python -m pytest tests -q`
Expected: 全绿（与 v2 仓库当前状态一致；rootdir 取到 v2 自己的 pyproject，asyncio_mode=auto 生效）
- [ ] **Step 3: zimu 测试无污染**：`cd SmartSubtitleSync && .venv/bin/pytest tests -q`
Expected: 166+ passed（v2 的 tests 不被收集）
- [ ] **Step 4: commit** `feat: subtree 合入 transfer_vedio_v2（be88609 快照）`

### Task 3: workflow 子进程 runner（步骤①②）

**Files:**
- Create: `SmartSubtitleSync/app/core/workflow/__init__.py`、`SmartSubtitleSync/app/core/workflow/v2_runner.py`
- Test: `SmartSubtitleSync/tests/unit/test_v2_runner.py`

**Interfaces:**
- Produces:

```python
def v2_python() -> str
    # env TRANSFER_VENV_PYTHON > 默认 /Users/doushabao/selftools/transfer_vedio_v2/.venv/bin/python；
    # 不存在则抛 WorkflowError("未找到 v2 运行环境…指引")
def run_step1(url_or_file: Path|str, task_dir: Path, python: str|None=None,
              cancel: threading.Event|None=None) -> Path
    # 子进程: <python> -m video_translator.app.main <url> -o <task_dir> --subtitle-mode none
    # cwd=SmartSubtitleSync/video_translator；返回 output/ 下最新 *_zh.mp4
def run_step2(task_dir: Path, python: str|None=None, cancel=None) -> Path
    # 子进程 --compose-only --tts-engine edge-tts --subtitle-mode none（v2 约定 cwd=task_dir）
class WorkflowError(RuntimeError): ...
```

- [ ] **Step 1: 失败测试**——fake subprocess（monkeypatch `subprocess.Popen` 捕获命令行）：断言 step1 命令含 `-m video_translator.app.main`/`--subtitle-mode none`/`-o`；venv 不存在 → `WorkflowError` 且 message 含"指引"；子进程非零退出 → `WorkflowError` 含 stderr 尾部；cancel 置位 → 终止进程（fake Popen 记录 terminate 调用）
- [ ] **Step 2: 红→实现→绿**（用 `subprocess.Popen` + 行读取转发日志回调；退出码非零抛错）
- [ ] **Step 3: commit** `feat: 三步工作流 v2 子进程编排`

### Task 4: 步骤③桥接——配音窗口 → 切分/烧录输入

**Files:**
- Create: `SmartSubtitleSync/app/core/workflow/window_bridge.py`
- Test: `SmartSubtitleSync/tests/unit/test_window_bridge.py`

**Interfaces:**
- Consumes: `subtitle_segmenter.segment`、`models.SubtitleCue`、`timeline_validator.Issue`
- Produces:

```python
@dataclass WindowSegment: index:int; t0:float; t1:float; text:str  # text=定稿译文
def load_window_segments(zh_json: Path) -> list[WindowSegment]
    # 读 <stem>_zh.json（[{index,start,end,translation,...}]）；倒序/重叠窗口 → WorkflowError（Review Focus #1）
def cues_from_windows(windows: list[WindowSegment], audio_duration: float,
                      cfg: SegmentConfig) -> tuple[list[SubtitleCue], list[Issue]]
    # 逐段：normalize(text) → 段内逐字 CharSpan(t0=窗口t0, t1=窗口t1, method="tts_window",
    # estimated=False, orig=norm units 映射) → segment() 单独切分（段边界=硬断点，
    # 段间时间天然不重叠）→ 全段 cue 重编号拼接；translation 空的段跳过+Issue（RF#2）；
    # >36 字段由 segment() 二次切分（RF#3）
```

- [ ] **Step 1: 失败测试**——fixture `_zh.json`（3 段：正常 10 字 / 空 translation / 40 字长段）：断言空段被跳过且 Issue 提及 index、长段产出 ≥2 条 cue、cue 时间均在各自窗口内、全 cue 单调、`original_text` 为译文原文切片；倒序窗口 fixture → `WorkflowError`
- [ ] **Step 2: 红→实现→绿**
- [ ] **Step 3: commit** `feat: 配音窗口→字幕切分桥接`

### Task 5: 步骤③ CLI 端到端（embed_subtitles）

**Files:**
- Create: `SmartSubtitleSync/scripts/embed_subtitles.py`
- Test: `SmartSubtitleSync/tests/integration/test_embed_subtitles.py`

**Interfaces:**
- Consumes: Task 4 桥接、`subtitle_writer.write_srt`、`video_renderer.burn/verify_output/check_env`、`report_writer`
- Produces: `embed_subtitles.py <task_dir> [--stem NAME]`：读 `output/<stem>_zh.json` + `output/<stem>_zh.mp4`（或目录内最新 `*_zh.mp4`）→ 桥接切分 → `subs/<stem>_final.srt`（write_srt 校验）→ 烧录 `subs/<stem>_final.mp4`（BurnStyle 默认占宽 5%）→ verify_output → 报告 `subs/<stem>_final_report.json`（含 calibration/data_origin/timing_source）；产物缺失 → 退出码 2 + 提示"需先完成步骤②"（RF#5）

- [ ] **Step 1: 失败测试（真实烧录，本机环境 OK）**——合成 fixture：make_video 6s + 手写 `_zh.json`（2 段窗口覆盖全片）→ 跑脚本 → 断言 `subs/*_final.srt` 可 parse_srt、`*_final.mp4` verify_output 无 error、报告含 `"timing_source": "tts_window"`；缺 `_zh.json` 目录 → 退出码 2 + stderr 提示步骤②
- [ ] **Step 2: 红→实现→绿**
- [ ] **Step 3: commit** `feat: 步骤③ 嵌入中文字幕 CLI`

### Task 6: GUI 工作台主窗（两入口）

**Files:**
- Create: `SmartSubtitleSync/app/ui/workflow_window.py`
- Test: `SmartSubtitleSync/tests/unit/test_workflow_window.py`（offscreen 构造 + 逻辑）

**Interfaces:**
- Consumes: Task 3 `v2_runner`、Task 5 脚本逻辑（抽 `app/core/workflow/embed.py::run_embed(task_dir, progress, cancel) -> dict` 供 GUI 调用）
- Produces: `WorkflowWindow(QMainWindow)`——左卡片「视频翻译工作流」（URL/本地文件输入 + 任务目录选择 + 三步按钮各带进度/取消 + 完成产物"打开目录"）+ 右卡片「讲稿对齐」（点击打开现有 MainWindow）；步骤按钮调 `PipelineWorker` 模式的 QThread（复用 `app/ui/worker.py` 结构，manager 换成 workflow 函数）；venv 失效/CLI 失败 → 弹窗展示 WorkflowError（RF#4）

- [ ] **Step 1: 失败测试**——offscreen 构造窗口：两入口卡片存在；fake workflow 函数注入下点步骤①按钮 → 进度信号转发、完成信号带产物路径；fake 抛 WorkflowError → failed 信号含错误文本；三步产物缺失时按钮仍可点（执行时报错由 run_embed 提示）
- [ ] **Step 2: 红→实现→绿**
- [ ] **Step 3: commit** `feat: 工作台主窗（两入口三步卡片）`

### Task 7: 步骤②译文编辑器

**Files:**
- Create: `SmartSubtitleSync/app/ui/translation_editor.py`
- Test: `SmartSubtitleSync/tests/unit/test_translation_model.py`

**Interfaces:**
- Consumes: Task 3 `run_step2`；`<stem>_zh.json`（读）与 `output/input_zh.json`（compose 格式 `{str(index): 译文}`，写）
- Produces: `TranslationModel`（纯逻辑：load `_zh.json` → 段列表(index/时间/原文/译文)；edit(index, new_text) 记录修改；save() 写 `input_zh.json` 合法 JSON（RF#6：手改损坏的 `_zh.json` → load 抛可读 ValueError））+ `TranslationEditorDialog(QDialog)`（4 列表格：时间/原文/译文/状态；保存并重新配音按钮 → run_step2 worker）

- [ ] **Step 1: 失败测试**——model：load/edit/save round-trip（保存文件 == compose 格式）；损坏 JSON → ValueError 含文件名；对话框 offscreen 构造 + 表格行数
- [ ] **Step 2: 红→实现→绿**
- [ ] **Step 3: commit** `feat: 译文编辑器与重配音触发`

### Task 8: 入口切换 + 手动验收清单

**Files:**
- Modify: `SmartSubtitleSync/main.py`（默认开 WorkflowWindow）
- Modify: `SmartSubtitleSync/tests/MANUAL_GUI.md`（工作台三步验收项）

- [ ] **Step 1: offscreen 冒烟**——`main.py` 构造 WorkflowWindow 成功；「讲稿对齐」入口能打开原 MainWindow
- [ ] **Step 2: MANUAL_GUI.md 增补**三步工作流验收清单（贴 URL→①→②改两段→③→检查 `_final.mp4/srt`；取消路径；venv 失效提示）
- [ ] **Step 3: commit** `feat: 主入口切换为工作台`

### Task 9: 环境统一（单 venv 3.12）

**Files:**
- Modify: `SmartSubtitleSync/requirements.in`（+pydantic/pydantic-settings/aiosqlite/loguru/pyyaml/openai/edge-tts==7.3.1/pypinyin/yt-dlp/pytesseract/Pillow/qasync）、`requirements.txt` 重锁
- Modify: `SmartSubtitleSync/app/core/workflow/v2_runner.py`（`v2_python()` 默认改本 venv；保留 env 覆盖）

**Interfaces:**
- Consumes: Task 1 结论（edge-tts 7.3.1 可用性；若需补丁则 postinstall 脚本 `scripts/patch_edge_tts.py` 并入 install.sh）
- Produces: 单 venv；子进程调用保留（同一 venv，隔离崩溃仍稳——设计 6.6"不再走子进程"降级为保留，记 ruling）

- [ ] **Step 1: 装依赖到 zimu venv 并锁版本**（保持 `av>=14,<15`；`uv pip compile`）
- [ ] **Step 2: 真机验证**——`v2_runner` 用本 venv 跑 `edge-tts` 合成冒烟 + v2 测试套件全绿（新 venv 下重跑 Task 2 Step 2 的命令，python 换 zimu venv）
- [ ] **Step 3: zimu 全量回归** `.venv/bin/pytest tests -q` 全绿
- [ ] **Step 4: commit** `feat: 统一运行环境至 Python 3.12 单 venv`

### Task 10: 全量回归 + 文档收尾

**Files:**
- Modify: `SmartSubtitleSync/README.md`、`SmartSubtitleSync/CLAUDE.md`、根 `CLAUDE.md`

- [ ] **Step 1: 全量测试**——zimu 套件 + v2 套件（各自命令）全绿
- [ ] **Step 2: 文档**——README 增"三步工作流"使用节（CLI+GUI）；CLAUDE.md 更新布局/命令/环境事实（v2 venv 说明、edge-tts 补丁状态、双配置体系）
- [ ] **Step 3: commit** `docs: 视频工作流使用说明与环境事实`

## Self-Review 结论

- 覆盖检查：spec §2 三步流程→Task 3/4/5/6/7；§6.1 布局→Task 2；§6.2 桥接→Task 4/5；§6.3 GUI→Task 6/7/8；§6.4 任务目录→Task 3/5；§6.5 双配置→不变（文档 Task 10）；§6.6 环境→Task 1/9；§7 阶段一一对应；§9 已决事项→Task 5（_final 命名+srt 默认保留）、Task 2（快照 ruling）
- 类型一致：WindowSegment/cues_from_windows 在 Task 4 定义、Task 5/7 按名引用；run_embed 在 Task 6 Interfaces 定义
- 比例：计划 10 任务，约为 spec 的 1.2 倍，无代码转写
