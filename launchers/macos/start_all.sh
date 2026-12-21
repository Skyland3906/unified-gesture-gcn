#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

PORT="${PORT:-8000}"
URL="http://localhost:${PORT}"
HEALTH_URL="http://127.0.0.1:${PORT}/api/status"
WS_EVENTS="ws://127.0.0.1:${PORT}/ws/events"
WS_OVERLAY="ws://127.0.0.1:${PORT}/ws/overlay"
APP_PROFILE="${APP_PROFILE:-auto}"

open_browser() {
  if command -v open >/dev/null 2>&1; then
    open "$1" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$1" >/dev/null 2>&1 || true
  fi
}

if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
else
  echo "[错误] 未找到 Python，请先安装 Python 3.10–3.12。"
  exit 1
fi

export PYTHONPATH="src${PYTHONPATH:+:${PYTHONPATH}}"

echo ""
echo "============================================================"
echo "  Unified Gesture GCN - 一键全套演示启动 (macOS / Linux)"
echo "  包含: 环境自检 + Web Studio + 控机端 + 桌面圆形悬浮球"
echo "  按 Ctrl+C 可一键安全停止全部组件"
echo "============================================================"
echo ""

# 1. 启动前自检
"${PYTHON_BIN}" scripts/preflight_check.py --port "${PORT}"

# 2. 自动补全缺失的离线 MediaPipe 资源
if [ ! -f "src/gesture_gcn/web/static/mediapipe/hands/hands.js" ] || [ ! -f "src/gesture_gcn/web/static/mediapipe/tasks/blaze_face_short_range.tflite" ]; then
  echo "[准备] 正在自动补全本地 MediaPipe 离线资源..."
  "${PYTHON_BIN}" scripts/download_assets.py
fi

PIDS=()
cleanup() {
  echo ""
  echo "[停止] 正在关闭全部演示组件..."
  for pid in "${PIDS[@]:-}"; do
    if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  echo "[完成] 全部组件已停止。"
}
trap cleanup INT TERM EXIT

# 3. 如 Web Studio 尚未运行，则在后台启动
if command -v curl >/dev/null 2>&1 && curl -fsS --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1; then
  echo "[1/3] 检测到 Web Studio 已在 ${URL} 运行，直接复用。"
else
  echo "[1/3] 正在启动 Web Studio (${URL})..."
  "${PYTHON_BIN}" scripts/run_web.py --host 127.0.0.1 --port "${PORT}" &
  PIDS+=("$!")

  READY=0
  for _ in $(seq 1 120); do
    if command -v curl >/dev/null 2>&1 && curl -fsS --max-time 1 "${HEALTH_URL}" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 0.5
  done
  if [ "${READY}" -ne 1 ]; then
    echo "[错误] Web Studio 启动超时，请检查上方日志。"
    exit 1
  fi
fi

open_browser "${URL}"

# 4. 启动桌面圆形悬浮窗
echo "[2/3] 正在启动桌面圆形状态悬浮窗..."
"${PYTHON_BIN}" scripts/gesture_overlay.py --ws-url "${WS_OVERLAY}" &
PIDS+=("$!")

# 5. 前台启动手势控电脑客户端（方便直接查看触发日志与 Ctrl+C 退出）
echo "[3/3] 正在启动手势控电脑客户端 (放映软件模式: ${APP_PROFILE})..."
echo ""
"${PYTHON_BIN}" scripts/pc_controller.py --ws-url "${WS_EVENTS}" --app "${APP_PROFILE}" --auto-profile "$@"
