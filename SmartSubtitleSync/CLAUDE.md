# CLAUDE.md — SmartSubtitleSync 项目须知

## 布局

- `app/core/` 纯逻辑核心（无 Qt 依赖）：normalizer→romanizer 映射链、双引擎
  （ctc_aligner/speech_recognizer/text_aligner）、aligner_service 状态机、
  切分/SRT/烧录/验证、task_manager、quality/report。
- `app/core/workflow/` 三步工作流编排：v2_runner（步骤①②子进程调 v2 CLI）、
  window_bridge（配音窗口→切分，段边界硬断点；span_fn 可注入）、
  dub_alignment（步骤③配音强制对齐：MMS CTC 逐窗口对齐配音音频替换比例估算，
  引擎/单窗口失败诚实回退 window-char-proportional 并记 Issue）、
  embed（步骤③：配音对齐→切分→SRT→烧录→验证→报告，产物 subs/<stem>_final.*；
  workflow.embed_forced_alignment=false 可关闭对齐）。
- `video_translator/` transfer_vedio_v2 子树（独立包+自带 tests，原样不动；
  例外①：download_service 加了 future annotations 修 3.12 导入崩溃；
  例外②：core/asr/sanitizer.py 新增 + pipeline_runner 接入——ASR 净化
  （超音频时长的幻觉行按剩余占比<30% 丢弃/截断 + 相邻重复行折叠，
  根治 8036 类 whisper 尾部重复幻觉导致的尾段 LONG/截断）。
- `app/ui/` PySide6 薄层：main_window/worker/subtitle_editor/settings_dialog。
  可测逻辑一律下沉 core（EditorModel 模式）。
- `tests/` unit（无模型）/ integration（模型或 ffmpeg）/ faults（故障注入）。
  markers: model/slow/gui/integration/fault。
- `resources/` 集中配置（default_config.json）与 spike 结论（mms_verification.md）。
- `scripts/` 安装/启动/验证/测试媒体/测试报告。

## 硬约束（违反即 bug）

1. 时间戳诚实性：禁止伪造/拉伸时间戳满足约束；估算必须
   `estimated=True` + `estimate_strategy`；未匹配片段 `needs_review=True`。
2. 映射链禁止下标反推——单元只能由构造过程显式生成（normalizer/romanizer）。
3. 覆盖率分母=可对齐字符（标点等 unmappable span `method=""` 不计）。
4. 阈值各引擎独立比较；raw_score 未校准，禁止跨引擎比较。
5. 重导出永远用编辑器内存数据；恢复必须三哈希（视频/讲稿/配置）匹配。
6. 报告必填 calibration/data_origin（report_writer 强制）。

## 常用命令

```bash
.venv/bin/pytest tests -q                        # 全量（模型已缓存 ~100s）
.venv/bin/pytest tests -m "not model" -q         # 快速
.venv/bin/python -m pytest video_translator/tests -q   # v2 子树套件（在 video_translator/ 下跑）
.venv/bin/python scripts/embed_subtitles.py <任务目录> # 工作流步骤③
.venv/bin/python scripts/run_test_report.py      # 实测报告（禁手改数值）
```

## 环境事实（本机）

- 烧录环境已修复（2026-10-19）：本机用 `ffmpeg-full`（含 libass），曾因
  x265 升级 dyld 断链导致 `-filters` 崩溃无输出、被误读为缺 libass；
  若再出现同类问题：`brew reinstall ffmpeg-full && brew unlink ffmpeg &&
  brew link ffmpeg-full`。常规 brew `ffmpeg` formula **不含 libass**，勿切换。
- av 锁定 `>=14,<15`（faster-whisper 1.2.1 需要 metadata_errors）。
- 中文 TTS 用 `say -v Tingting`（不支持 `-o /dev/null`，探测用临时文件）。
- v2 子树历史经 subtree 合入（快照 be88609）；v2 原仓库保留独立开发，
  zimu 内改动不回传。步骤①②经子进程调 v2 CLI（崩溃隔离），默认解释器
  sys.executable，TRANSFER_VENV_PYTHON 可覆盖。双配置体系：翻译链读 v2
  yaml+env（~/.video_translator/config.yaml、DEEPSEEK_API_KEY），字幕链读
  本项目 json。
- **环境重建必做**：`uv pip install -r requirements.txt` 之后还要
  `uv pip install -e video_translator`（子树包 editable 安装——步骤②的
  cwd 是任务目录，不装包则 ModuleNotFoundError；已有真实子进程冒烟测试
  tests/integration/test_v2_import_smoke.py 钉住）
- 视频工作流 P0 结论（2026-10-21 实测）：edge-tts **7.3.1** 原生内置
  msedgeservices 新端点，真实合成冒烟通过（v2 venv 里 7.2.8 的手工
  WSS_URL 补丁可退役，重建环境无需再补）；v2 全部依赖（pydantic/loguru/
  openai/edge-tts/yt-dlp/pytesseract/qasync 等）在 3.12 与本 venv 共存
  可解析，av 锁不受影响。
