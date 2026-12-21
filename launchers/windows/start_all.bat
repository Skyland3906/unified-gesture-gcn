@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0..\.."

set "PORT=8000"
set "URL=http://localhost:%PORT%"
set "HEALTH_URL=http://127.0.0.1:%PORT%/api/status"
set "WS_EVENTS=ws://127.0.0.1:%PORT%/ws/events"
set "WS_OVERLAY=ws://127.0.0.1:%PORT%/ws/overlay"
set "PYTHONPATH=src"

echo.
echo ============================================================
echo   Unified Gesture GCN - Windows 一键全套演示启动
echo   包含: 环境自检 + Web Studio + 控机端 + 桌面圆形悬浮球
echo   3 步演示: 1.双击本脚本  2.浏览器允许摄像头  3.打开 PPT/科学案例
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_BIN=.venv\Scripts\python.exe"
) else (
    set "PYTHON_BIN=python"
)

rem 1. 启动前环境与端口自检
"%PYTHON_BIN%" scripts\preflight_check.py --port %PORT%
if errorlevel 1 (
    echo.
    echo [提示] 请先根据上方自检提示修复问题后再重试。
    pause
    exit /b 1
)

rem 2. 首次运行如缺少离线 MediaPipe 资源，自动下载
if not exist "src\gesture_gcn\web\static\mediapipe\hands\hands.js" (
    echo [准备] 检测到离线 MediaPipe 资源缺失，正在自动下载...
    "%PYTHON_BIN%" scripts\download_assets.py
)

rem 3. 启动 Web Studio（若尚未运行）
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%HEALTH_URL%' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if errorlevel 1 (
    echo [1/3] 正在新窗口启动 Web Studio 后端服务...
    start "Unified Gesture GCN - Web Studio" cmd /k "cd /d ""%CD%"" && set PYTHONPATH=src && ""%PYTHON_BIN%"" scripts\run_web.py --host 127.0.0.1 --port %PORT%"
    echo       等待后端服务就绪...
    powershell -NoProfile -Command "for ($i=0; $i -lt 120; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%HEALTH_URL%' -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } } catch {} Start-Sleep -Milliseconds 500 }; exit 1"
    if errorlevel 1 (
        echo [错误] Web Studio 启动超时，请查看 Web Studio 窗口报错。
        pause
        exit /b 1
    )
) else (
    echo [1/3] 检测到 Web Studio 已在 %URL% 运行，直接复用。
)

start "" "%URL%"

rem 4. 启动桌面圆形半透明状态悬浮窗
echo [2/3] 正在启动桌面圆形状态悬浮窗...
start "Unified Gesture GCN - 悬浮窗" /b "" "%PYTHON_BIN%" scripts\gesture_overlay.py --ws-url "%WS_OVERLAY%"

rem 5. 在当前窗口启动手势控电脑客户端（兼容 PowerPoint / WPS）
echo [3/3] 正在启动手势控电脑客户端（支持 PowerPoint / WPS 全屏放映）...
echo.
"%PYTHON_BIN%" scripts\pc_controller.py --ws-url "%WS_EVENTS%" --app auto --auto-profile %*

echo.
echo [已停止] 控机端已退出。如需关闭 Web Studio，请直接关闭对应终端窗口。
pause
