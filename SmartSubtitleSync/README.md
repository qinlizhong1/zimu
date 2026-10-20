# SmartSubtitleSync 智能字幕同步

视频 + 中文讲稿 → 对齐时间戳 → SRT 字幕 →（可选）烧录字幕视频。
双引擎：MMS/wav2vec2 CTC 强制对齐（主）+ faster-whisper 字符级 banded DP（备），
质量不达标自动降级，全程产物留痕（对齐报告 JSON）。

## 安装

```bash
cd SmartSubtitleSync
./scripts/install.sh          # 检查 ffmpeg(libass)/brew/uv → venv → 锁定依赖 → import 自检
```

要求：macOS、Homebrew、带 libass 的 ffmpeg（烧录必需；缺失时安装脚本给修复指引）。
模型权重首次运行自动下载到 `models_cache/`（HF_HOME 指向应用目录，支持离线复用）。

## 启动

```bash
./scripts/run.sh              # stderr → logs/bootstrap.log，失败打印日志路径
```

## 使用

### 视频翻译工作流（三步，每步手工触发）

1. **① 下载翻译配音**：贴 URL（YouTube/B站/X/TikTok）或本地视频 + 任务目录 → 点按钮。产出 `output/*_zh.mp4`（无中文字幕）。CLI：
   `python -m video_translator.app.main <url> -o <任务目录> --subtitle-mode none`（在 `video_translator/` 下）
2. **② 润色译文重配音**：界面"打开译文编辑器"改译文 → 保存并重新配音（只重合成改动段）；或手工编辑 `output/input_zh.json`（**分段列表格式**，只改各段的 `translation` 字段，index/起止时间/原文勿动）后在任务目录跑 `--compose-only`
3. **③ 嵌入中文字幕**：一键 → `subs/<名>_final.mp4 + _final.srt + _final_report.json`。CLI：`python scripts/embed_subtitles.py <任务目录>`

时间戳直接用配音时段窗口（不重跑对齐）；字号按画面宽 5% 自适应，横竖屏一致。

### 讲稿对齐（原模式）

1. 主窗口选择 视频 / 讲稿（UTF-8 或 UTF-8-BOM 文本）/ 输出目录 → 开始。
2. 管线：探测 → 提取音频 → 对齐（主备引擎八状态机）→ 切分 → SRT → 烧录 → 验证。
3. 输出目录产物：`<name>.srt`、`<name>_subtitled.mp4`、`<name>_alignment_report.json`。

## 字幕检查 / 修改 / 重导出

- 任务完成后用字幕编辑器（6 列表格）检查 needs_review 标记与质量问题。
- 改文本/时间/删行/排序均记录修改历史（EditRecord），原稿切片永不被覆盖。
- 「保存并重生成 SRT」「重新烧录」使用编辑器**当前数据**，不重跑对齐，
  不会误用磁盘旧 SRT。

## 常见问题

- **烧录失败 / install 报缺 subtitles 滤镜**：ffmpeg 无 libass，
  `brew reinstall ffmpeg` 后重跑；期间仍可生成 SRT 与报告。
- **模型下载失败**：检查网络；或手动放置模型到 `models_cache/hub/`。
- **中断恢复**：同输入（视频/讲稿/配置三哈希）重启任务自动跳过已完成阶段；
  任一变化则全量重跑。
- **同输出并发**：第二个任务立即报 OutputLocked，不会互相覆盖。

## 已知限制

1. **真实语音精度未验证（L5）**：全部对齐精度证据来自合成语音（say TTS）；
   首次真实使用请人工抽查时间戳（编辑器可校正且留痕）。
2. **MMS 模型许可**：`MahmoudAshraf/mms-300m-1130-forced-aligner` 为
   **CC-BY-NC-4.0（非商业）**，使用本项目输出需遵守该许可。
3. 罗马化丢声调，同音句依赖 CTC 上下文消歧；重复句由锚点五维检查防御，
   仍不可靠时如实标 needs_review（不伪造时间戳）。
4. 分数未校准（uncalibrated），禁止跨引擎比较；报告已注明校准状态。
