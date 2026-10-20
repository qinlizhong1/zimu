#!/bin/bash
# SmartSubtitleSync 安装脚本（spec §15）。--dry-run 只打印步骤不执行。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DRY_RUN="${1:-}"

say() { echo "[install] $*"; }
run() {
  if [ "$DRY_RUN" = "--dry-run" ]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

say "步骤 1/5: 系统检查（macOS）"
if [ "$(uname -s)" != "Darwin" ]; then
  echo "错误: 本项目当前仅支持 macOS（检测到 $(uname -s)）" >&2
  exit 2
fi

say "步骤 2/5: Homebrew 与 Python"
if ! command -v brew >/dev/null 2>&1; then
  echo "错误: 未找到 Homebrew。安装: /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\"" >&2
  exit 2
fi
if command -v uv >/dev/null 2>&1; then
  say "uv 可用: $(uv --version)"
else
  echo "指引: 未找到 uv，将使用 brew 安装: brew install uv" >&2
  [ "$DRY_RUN" = "--dry-run" ] || brew install uv
fi

say "步骤 3/5: FFmpeg/FFprobe 与 subtitles 滤镜（libass）"
for tool in ffmpeg ffprobe; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "错误: 缺少 $tool。修复: brew reinstall ffmpeg" >&2
    exit 2
  fi
done
if ! ffmpeg -hide_banner -filters 2>/dev/null | grep -q subtitles; then
  echo "错误: ffmpeg 缺 subtitles 滤镜（libass），无法烧录字幕。" >&2
  echo "修复指引: brew reinstall ffmpeg（重新编译含 libass 的版本）" >&2
  echo "说明: 不烧录仅生成 SRT 的场景可继续安装，运行时将自动降级并提示。" >&2
  exit 2
fi
say "ffmpeg subtitles 滤镜可用"

say "步骤 4/5: 创建 venv 并安装锁定依赖"
cd "$ROOT"
run uv venv --python 3.12 .venv
run uv pip install --python .venv/bin/python -r requirements.txt
run uv pip install --python .venv/bin/python -e video_translator

say "步骤 5/5: 关键模块 import 自检"
if [ "$DRY_RUN" = "--dry-run" ]; then
  echo "[dry-run] .venv/bin/python scripts/verify_env.py"
else
  .venv/bin/python scripts/verify_env.py
fi

say "安装完成。"
say "模型说明: 首次运行自动下载至 models_cache/（HF_HOME 已指向应用目录）；"
say "离线部署可手动将模型放入 SmartSubtitleSync/models_cache/hub/。"
say "启动: ./scripts/run.sh"
