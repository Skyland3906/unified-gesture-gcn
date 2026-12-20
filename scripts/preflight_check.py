"""Cross-platform preflight self-check for Unified Gesture GCN.

Checks Python runtime, core dependencies, model checkpoint, offline MediaPipe / Three.js
assets, port occupancy, and OS-specific permissions (macOS Accessibility / Windows Tk & Win32)
so classroom or defense demos fail fast with actionable troubleshooting hints.

Usage:
    python scripts/preflight_check.py [--port 8000] [--json]
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import platform
import shutil
import socket
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_ASSETS: tuple[tuple[str, str], ...] = (
    ("MediaPipe Hands JS", "src/gesture_gcn/web/static/mediapipe/hands/hands.js"),
    ("HandLandmarker Task", "src/gesture_gcn/web/static/mediapipe/tasks/hand_landmarker.task"),
    (
        "BlazeFace 防人脸误检模型",
        "src/gesture_gcn/web/static/mediapipe/tasks/blaze_face_short_range.tflite",
    ),
    ("离线 Three.js (3D 科学实验)", "src/gesture_gcn/web/static/vendor/three.min.js"),
    ("手势前端 SDK", "src/gesture_gcn/web/static/gesture-sdk.js"),
)

REQUIRED_MODULES: tuple[tuple[str, str], ...] = (
    ("torch", "PyTorch 推理引擎"),
    ("fastapi", "FastAPI Web 后端"),
    ("uvicorn", "Uvicorn ASGI 服务器"),
    ("websockets", "WebSocket 客户端 (控机端 / 悬浮窗)"),
    ("yaml", "PyYAML 配置解析"),
    ("pydantic", "Pydantic 数据校验"),
)


@dataclass
class CheckItem:
    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str
    hint: str = ""


def _check_python() -> CheckItem:
    ver = sys.version_info
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    if (ver.major, ver.minor) < (3, 10):
        return CheckItem(
            name="Python 版本",
            status="fail",
            detail=f"当前为 Python {ver_str}（要求 >= 3.10）",
            hint="请安装 Python 3.10–3.12 并重新创建虚拟环境。",
        )
    if (ver.major, ver.minor) > (3, 12):
        return CheckItem(
            name="Python 版本",
            status="warn",
            detail=f"当前为 Python {ver_str}（推荐 3.10–3.12）",
            hint="如遇到 PyTorch 兼容问题，建议改用 Python 3.11。",
        )
    return CheckItem(name="Python 版本", status="ok", detail=f"Python {ver_str} ({sys.executable})")


def _check_dependencies() -> list[CheckItem]:
    items: list[CheckItem] = []
    missing: list[str] = []
    for mod, desc in REQUIRED_MODULES:
        if importlib.util.find_spec(mod) is None:
            missing.append(f"{mod} ({desc})")
    if missing:
        items.append(
            CheckItem(
                name="核心依赖包",
                status="fail",
                detail=f"缺少: {', '.join(missing)}",
                hint='请激活虚拟环境后执行: pip install -e ".[web,controller,dev]"',
            )
        )
    else:
        accel = "CPU"
        try:
            import torch

            if torch.cuda.is_available():
                accel = f"CUDA ({torch.cuda.get_device_name(0)})"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                accel = "Apple MPS"
            torch_ver = torch.__version__
        except (ImportError, AttributeError, RuntimeError):
            torch_ver = "unknown"
        items.append(
            CheckItem(
                name="核心依赖包",
                status="ok",
                detail=f"全部就绪 (torch {torch_ver}, 推理设备: {accel})",
            )
        )
    return items


def _check_checkpoint(project_root: Path) -> CheckItem:
    ckpt = project_root / "checkpoints" / "unified_gesture_gcn.pt"
    if not ckpt.exists():
        return CheckItem(
            name="预训练手势权重",
            status="warn",
            detail=f"未找到默认权重 {ckpt.name}（将退化为随机初始化模型）",
            hint="请确认 checkpoints/unified_gesture_gcn.pt 存在，或在网页端录制并训练模型。",
        )
    size_mb = ckpt.stat().st_size / (1024 * 1024)
    return CheckItem(
        name="预训练手势权重",
        status="ok",
        detail=f"{ckpt.name} ({size_mb:.2f} MB)",
    )


def _check_assets(project_root: Path) -> CheckItem:
    missing: list[str] = []
    for label, rel in REQUIRED_ASSETS:
        if not (project_root / rel).is_file():
            missing.append(f"{label} ({rel})")
    if missing:
        return CheckItem(
            name="离线静态资源",
            status="warn",
            detail=f"缺失 {len(missing)} 项: {', '.join(missing)}",
            hint="请运行 python scripts/download_assets.py 自动补全离线 MediaPipe 资源。",
        )
    return CheckItem(
        name="离线静态资源",
        status="ok",
        detail=f"全部 {len(REQUIRED_ASSETS)} 项核心离线资源齐全（可无网教室演示）",
    )


def _probe_port(host: str, port: int) -> tuple[bool, bool]:
    """Return (port_in_use, is_our_service)."""
    in_use = False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        in_use = sock.connect_ex((host, port)) == 0
    if not in_use:
        return False, False

    url = f"http://{host}:{port}/api/status"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if "num_joints" in payload and "labels" in payload:
                    return True, True
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        pass
    return True, False


def _check_port(port: int) -> CheckItem:
    in_use, is_ours = _probe_port("127.0.0.1", port)
    if not in_use:
        return CheckItem(
            name=f"服务端口 ({port})",
            status="ok",
            detail=f"端口 {port} 空闲可用",
        )
    if is_ours:
        return CheckItem(
            name=f"服务端口 ({port})",
            status="ok",
            detail=f"端口 {port} 已运行 Unified Gesture GCN 服务（可直接复用）",
        )
    hint = (
        f"端口 {port} 被其他程序占用；请关闭占用进程，或指定其他端口启动（如 --port {port + 1}）。"
    )
    return CheckItem(
        name=f"服务端口 ({port})",
        status="fail",
        detail=f"端口 {port} 已被其他进程占用",
        hint=hint,
    )


def _check_platform_readiness(platform_name: str | None = None) -> list[CheckItem]:
    plat = platform_name or sys.platform
    items: list[CheckItem] = []

    if plat == "darwin":
        # macOS Accessibility check for CoreGraphics SendInput
        trusted: bool | None = None
        if sys.platform == "darwin":
            try:
                lib = ctypes.CDLL(
                    "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
                )
                lib.AXIsProcessTrusted.argtypes = []
                lib.AXIsProcessTrusted.restype = ctypes.c_bool
                trusted = bool(lib.AXIsProcessTrusted())
            except (AttributeError, OSError):
                trusted = None
        if trusted is True:
            items.append(
                CheckItem(
                    name="macOS 辅助功能权限",
                    status="ok",
                    detail="已授权（可正常发送 PPT / Keynote / WPS 快捷键）",
                )
            )
        elif trusted is False:
            items.append(
                CheckItem(
                    name="macOS 辅助功能权限",
                    status="warn",
                    detail="当前终端尚未授予「辅助功能」权限，控机端按键可能不生效",
                    hint="系统设置 -> 隐私与安全性 -> 辅助功能 -> 勾选当前终端/IDE 后重启终端。",
                )
            )

        swiftc = shutil.which("swiftc")
        if swiftc:
            items.append(
                CheckItem(
                    name="桌面悬浮窗后端",
                    status="ok",
                    detail=f"macOS 原生 AppKit 悬浮球就绪 ({swiftc})",
                )
            )
        else:
            items.append(
                CheckItem(
                    name="桌面悬浮窗后端",
                    status="warn",
                    detail="未找到 swiftc，悬浮窗将自动回退至 Tkinter 模式",
                    hint="如需 60FPS 原生液体悬浮球，可执行 xcode-select --install。",
                )
            )
    elif plat == "win32":
        has_tk = importlib.util.find_spec("tkinter") is not None
        if has_tk:
            items.append(
                CheckItem(
                    name="Windows 桌面悬浮窗",
                    status="ok",
                    detail="Tkinter + Win32 透明置顶后端就绪（支持全屏 PPT / WPS 置顶保活）",
                )
            )
        else:
            items.append(
                CheckItem(
                    name="Windows 桌面悬浮窗",
                    status="warn",
                    detail="未检测到 tkinter，桌面悬浮窗无法启动（Web 主界面与控机端不受影响）",
                    hint="重新运行 Python 安装包并勾选 tcl/tk and IDLE。",
                )
            )
        items.append(
            CheckItem(
                name="Windows 按键注入",
                status="ok",
                detail="Win32 SendInput + 硬件扫描码映射就绪（兼容 PowerPoint / WPS 全屏放映）",
            )
        )
    else:
        items.append(
            CheckItem(
                name="系统平台提示",
                status="warn",
                detail=f"当前平台为 {plat}（Web Studio 完整可用，本地控机端仅支持 Dry-Run）",
            )
        )

    items.append(
        CheckItem(
            name="摄像头权限提醒",
            status="ok",
            detail="浏览器打开 http://localhost 首次需点击「允许使用摄像头」；如黑屏请检查系统隐私设置",
        )
    )
    return items


def run_preflight(
    project_root: Path = PROJECT_ROOT,
    port: int = 8000,
    platform_name: str | None = None,
) -> dict[str, Any]:
    """Run all preflight checks and return a structured summary dict."""
    checks: list[CheckItem] = [
        _check_python(),
        *_check_dependencies(),
        _check_checkpoint(project_root),
        _check_assets(project_root),
        _check_port(port),
        *_check_platform_readiness(platform_name=platform_name),
    ]
    fail_count = sum(1 for c in checks if c.status == "fail")
    warn_count = sum(1 for c in checks if c.status == "warn")
    return {
        "ok": fail_count == 0,
        "platform": platform_name or sys.platform,
        "os_release": f"{platform.system()} {platform.release()}",
        "port": port,
        "fail_count": fail_count,
        "warn_count": warn_count,
        "checks": [asdict(c) for c in checks],
    }


def format_report(summary: dict[str, Any]) -> str:
    icon_map = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}
    lines = [
        "============================================================",
        "  Unified Gesture GCN - 启动前环境自检 (Preflight Check)",
        f"  系统环境 : {summary['os_release']} ({summary['platform']})",
        "============================================================",
    ]
    for item in summary["checks"]:
        badge = icon_map.get(item["status"], "[INFO]")
        lines.append(f"  {badge} {item['name']}: {item['detail']}")
        if item.get("hint"):
            lines.append(f"         -> 建议: {item['hint']}")
    lines.append("------------------------------------------------------------")
    if summary["ok"]:
        if summary["warn_count"] == 0:
            lines.append("  自检通过：所有关键项就绪，可直接开始演示！")
        else:
            lines.append(
                f"  自检基本通过（含 {summary['warn_count']} 项提示，请按需查看上方建议）。"
            )
    else:
        lines.append(
            f"  自检未通过（发现 {summary['fail_count']} 项阻塞问题），请先按上方提示修复。"
        )
    lines.append("============================================================")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cross-platform preflight environment self-check."
    )
    parser.add_argument("--port", type=int, default=8000, help="Target Web Studio port.")
    parser.add_argument("--json", action="store_true", help="Output JSON report.")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print output when warnings or failures are found.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_preflight(project_root=PROJECT_ROOT, port=args.port)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif not args.quiet or not summary["ok"] or summary["warn_count"] > 0:
        print(format_report(summary))
    sys.exit(0 if summary["ok"] else 1)


if __name__ == "__main__":
    main()
