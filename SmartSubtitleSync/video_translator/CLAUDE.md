# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

英文视频 → 中文字幕 + 中文配音的翻译工具（macOS Apple Silicon，CPU 推理）。CLI 为主（GUI 为 PySide6 半成品），核心链路：下载 → 提取音频 → Faster-Whisper ASR → 段落优化（15-35s）→ DeepSeek 翻译 → TTS 合成 → FFmpeg 合成。

## 常用命令

```bash
# 环境：仓库根目录 .venv（editable 安装）
source .venv/bin/activate            # 或直接用 .venv/bin/python、.venv/bin/pytest

# 跑完整翻译流水线（本地文件或 URL；需 DEEPSEEK_API_KEY 环境变量）
python -m video_translator.app.main ./video.mp4 -o ~/vedio_cs/<任务id>
python -m video_translator.app.main "https://www.youtube.com/watch?v=xxx" -o ~/vedio_cs/<任务id>

# 增量重合成：改了译文字幕后只重合成变化的 TTS + 重新合成视频（最常用的工作方式）
python -m video_translator.app.main --compose-only --tts-engine edge-tts \
  --tts-speed-up-limit 1.53 --subtitle-mode none --remove-original-subs off ./downloads/input.mp4
# 通常在数据目录（如 ~/vedio_cs/1315）内执行，自动读取 output/input_zh.json 和 tts/ 下的音频

# GUI（无参数或 --ui）
python -m video_translator.app.main

# 测试（全部 mock，不联网；asyncio_mode=auto）
pytest
pytest tests/test_edge_tts.py                          # 单文件
pytest tests/test_edge_tts.py -k test_speed_to_rate    # 单用例
```

## 架构

分层：`app/`（入口 + 插件注册表）→ `services/`（asyncio 编排）→ `core/`（各引擎，ABC 接口在各自 base.py）→ `models/`（Pydantic）+ `config/` + `utils/`。

关键事实（读代码前先知道，架构文档与现状有差距）：

- **真实流水线在 `services/pipeline_runner.py::run_full_pipeline`**，是线性步骤串联，引擎直接实例化，不经过 `app/container.py::PluginRegistry`（它存在但注册数为 0）。
- **`services/dag_executor.py` 和 `state_manager.py`（SQLite WAL + 节点版本脏检测）是按架构文档实现的地基，但 CLI 主链路目前未使用**。改流水线行为时以 pipeline_runner 为准。
- **`_run_compose_only`（app/main.py）是独立的增量路径**：用 `output/input_original.json` 快照对比当前翻译，只对变化的段重新 TTS，未变的复用 `tts/edge_tts_*.mp3`；快照在每次 compose 后更新。
- **EdgeTTSEngine（core/tts/edge_tts.py）两遍合成**：先全部按基准速度合成测实际时长，再对时长不匹配字幕窗口的段变速重合成（受 speed_up_limit 约束）。合成前做文本预处理：`tts.pronunciation_map`（default.yaml 里有数百条多音字/术语映射）+ 数字/分数/百分号转中文。
- **字幕三种模式**：`burn`（libass 硬字幕，SRT→ASS 转换 + 中文自动换行）、`soft`（外挂）、`none`（无中文字幕；`--remove-original-subs auto` 时用 `services/subtitle_detector.py` 采样帧 + tesseract OCR 检测原硬字幕，生成 delogo 滤镜去除）。
- **CosyVoice 走子进程调用独立 conda 环境**（路径在 config 的 engines.cosyvoice），Edge-TTS/Chat-TTS 进程内。
- **配置**：`config/default.yaml` 为默认值，支持 `${ENV_VAR}` 展开（如 DEEPSEEK_API_KEY）、`~/.video_translator/config.yaml` 覆盖、CLI 参数最高优先。ffmpeg 路径写死在 export.ffmpeg_path（homebrew ffmpeg-full）。
- 数据目录约定（每个任务一个）：`downloads/`（源视频）、`tasks/<视频名>/`（中间产物如 audio.wav）、`tts/`（每段 mp3，`edge_tts_XXXX.mp3` + `_adj.mp3` 变速版）、`output/`（input_zh.json/srt、成片 `*_zh.mp4`、汇总.txt）。

## ⚠️ 环境特有补丁

`.venv` 里 edge-tts 的 `constants.py` 打过本地补丁（WSS_URL 换成 `api.msedgeservices.com` 新端点，对应上游 rany2/edge-tts#491）。**任何 `pip install/reinstall edge-tts` 或重建 venv 都会冲掉补丁，导致 TTS 全球性 403 复发**；届时优先升级到含 #491 的官方版本。

## 工作流约定

- 直接在 main 分支开发，发版前打 tag 作为回滚锚点，不开特性分支。
