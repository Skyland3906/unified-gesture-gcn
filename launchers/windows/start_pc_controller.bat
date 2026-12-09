@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0..\.."
set "PYTHONPATH=src"
echo 正在启动手势操控电脑客户端（订阅 ws://127.0.0.1:8000/ws/events，兼容 PowerPoint / WPS）...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\pc_controller.py %*
) else (
    python scripts\pc_controller.py %*
)
pause
