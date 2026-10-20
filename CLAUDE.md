# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 仓库结构

- `需求.txt` / `方案改进v1.txt` / `设计文档改进点.txt` — 原始需求与改进要求（验收以需求 §十九 15 条为准）
- `docs/superpowers/specs/` — 设计 spec（权威，实现冲突以它裁决）；`docs/superpowers/plans/` — 实施计划
- `SmartSubtitleSync/` — 全部代码（子目录有自己的 CLAUDE.md，含硬约束与环境事实）。
  含 `video_translator/` 子树（视频翻译配音，原 transfer_vedio_v2 快照）与
  三步工作流（下载翻译配音→人工润色→嵌入中文字幕），详见子目录 CLAUDE.md
- `.superpowers/sdd/` — 执行台账（Ruling 记录了所有对计划的偏离及理由）

## 常用命令（均在 SmartSubtitleSync/ 下执行，venv 为 uv 创建）

```bash
cd SmartSubtitleSync
.venv/bin/pytest tests -q                    # 全量（模型已缓存约 100s）
.venv/bin/pytest tests -m "not model" -q     # 快速（无模型/无 TTS）
.venv/bin/pytest tests/unit/test_x.py::test_name -q   # 单测
.venv/bin/pytest tests -m slow -q            # 长音频等慢测试
.venv/bin/python scripts/run_test_report.py  # 实测报告（tests/reports/，禁止手改数值）
./scripts/run.sh                             # 启动 GUI（stderr → logs/bootstrap.log）
```

pytest markers：model（需模型）/ slow / gui / integration / fault。`pythonpath=["."]` 在 pyproject 配置，`app`/`scripts`/`tests` 可直接导入。

## 架构大图（跨多文件才可见的部分）

**数据流**：`task_manager.STAGE_ORDER` 七阶段流水线 probe→extract→align→segment→srt→burn→verify，每阶段产物落盘 state.json（文件记路径、内存对象 pickle），恢复需 video/script/config 三哈希匹配，否则全重跑；同输出视频 flock 互斥（OutputLocked）。

**映射链（四层，禁止下标反推）**：原文 →`script_normalizer`(units: orig↔norm)→ 规范化文本 →`romanizer`(units: norm↔token)→ 罗马 token → 展平字符 DP 状态。每层 MappingUnit 显式携带索引，任何一层的时间/文本回投必须走 units 链，不得用字符串下标或比例反推。

**双引擎（aligner_service 八状态机）**：MMS CTC 主引擎（ctc_aligner：分块推理→memmap lp.bin→ctc-segmentation；按实测公式 states×min(8000,frames)×4B 分流整段/锚点两段式）→ 质量不达标（覆盖率/倒序/review 比，各自阈值）→ 局部重试≤2 → faster-whisper + 字符级 banded DP 备用（text_aligner）→ 跨引擎合并冲突双标 needs_review。状态轨迹全部写 `result.meta["state_history"]`。

**质量口径（三处调用方一致）**：覆盖率分母 = 可对齐字符（`CharSpan.method != ""`，即标点等 unmappable 不计）；raw_score 未校准且禁止跨引擎比较。

**GUI 分层**：可测逻辑一律在 app/core（如 EditorModel），app/ui 是 PySide6 薄层；PipelineWorker(QThread) 信号转发 TaskManager。

## 环境事实（本机）

- 烧录环境已修复（2026-10-19）：用 `ffmpeg-full`（含 libass）；曾因 x265 升级 dyld 断链被误读为缺 libass。常规 brew `ffmpeg` formula 不含 libass，勿用 `brew link ffmpeg` 覆盖
- `av` 锁定 `>=14,<15`：faster-whisper 1.2.1 需要 `metadata_errors`（PyAV 15+ 已移除），勿升级
- 中文 TTS 用 `say -v Tingting`；`say -o /dev/null` 不支持，探测用临时文件
- 模型缓存在 `SmartSubtitleSync/models_cache/`（HF_HOME 由代码指向），离线可复用
