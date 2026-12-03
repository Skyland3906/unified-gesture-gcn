@echo off
chcp 65001 >nul
cd /d "%~dp0..\.."
echo 正在启动左右手圆形半透明悬浮窗（订阅 ws://127.0.0.1:8000/ws/overlay）...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\gesture_overlay.py %*
) else (
    python scripts\gesture_overlay.py %*
)
