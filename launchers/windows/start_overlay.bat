@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0..\.."
set "PYTHONPATH=src"
echo 正在启动左右手圆形半透明悬浮窗（订阅 ws://127.0.0.1:8000/ws/overlay）...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\gesture_overlay.py %*
) else (
    python scripts\gesture_overlay.py %*
)
if errorlevel 1 (
    echo.
    echo [提示] 悬浮窗启动异常，请检查是否已安装 websockets 与 tkinter。
    pause
)
