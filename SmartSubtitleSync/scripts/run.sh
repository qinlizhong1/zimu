#!/bin/bash
# SmartSubtitleSync 启动脚本：venv/依赖检查 → PySide6 主窗口。
# stderr 重定向 logs/bootstrap.log，失败打印日志路径。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/bootstrap.log"

if [ ! -x ".venv/bin/python" ]; then
  echo "错误: venv 不存在，请先运行 ./scripts/install.sh" | tee -a "$LOG" >&2
  exit 2
fi

if ! .venv/bin/python -c "import PySide6, torch, transformers, faster_whisper" \
    >> "$LOG" 2>&1; then
  echo "错误: 依赖不完整，请重新运行 ./scripts/install.sh" >&2
  echo "详见日志: $LOG"
  exit 2
fi

echo "[run] 启动主窗口…（stderr → ${LOG}）"
if ! .venv/bin/python main.py >> "$LOG" 2>&1; then
  echo "错误: 启动失败，详见日志: $LOG" >&2
  exit 1
fi
