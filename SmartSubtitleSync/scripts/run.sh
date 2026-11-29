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

# macOS 系统代理 → 环境变量（Python 栈不读系统设置）；未启用或端口不通则不注入
PROXY_HOST="$(scutil --proxy | awk '/HTTPSEnable/{en=$3} /HTTPSProxy/{h=$3} /HTTPSPort/{p=$3} END{if(en==1&&h&&p)print h" "p}')"
if [ -n "$PROXY_HOST" ]; then
  set -- $PROXY_HOST
  if nc -z -w 1 "$1" "$2" >/dev/null 2>&1; then
    export http_proxy="http://$1:$2" https_proxy="http://$1:$2" \
           all_proxy="http://$1:$2" no_proxy="localhost,127.0.0.1"
    echo "[run] 检测到系统代理 $1:$2，已注入环境变量"
  fi
fi

echo "[run] 启动主窗口…（stderr → ${LOG}）"
if ! .venv/bin/python main.py >> "$LOG" 2>&1; then
  echo "错误: 启动失败，详见日志: $LOG" >&2
  exit 1
fi
