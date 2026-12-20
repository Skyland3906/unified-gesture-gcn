"""Air laser pointer overlay for slide talks — subscribes to the continuous `/ws/pointer` stream.

The dot follows the (1€-filtered) palm centre that the recognition server publishes every
camera frame, so it stays steady when the hand is held still and keeps up during a
sweep. Pinching tightens the halo — that is the "重点高亮" gesture.

Usage::

    python scripts/laser_pointer.py                 # Right hand, red dot, full screen
    python scripts/laser_pointer.py --hand Left --color "#00e5ff"
    python scripts/laser_pointer.py --ws-url ws://192.168.1.8:8000/ws/pointer

Requirements: Python 3.10+, ``websockets`` (same dependency the PC controller uses).
Windows: run with the desktop session (Tk), no admin rights needed.
macOS: transparent Tk window. Click-through requires the Windows backend.

Controls: ``Esc`` quit, ``M`` toggle mirror (camera sees you mirrored / not), ``H`` hide dot.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from typing import Any

try:  # websockets is a hard dependency of pc_controller.py, kept optional here
    import websockets
except Exception as exc:  # pragma: no cover - import guard
    raise SystemExit(
        f"缺少 websockets 依赖，请先执行：pip install websockets\n原始错误: {exc}"
    ) from exc

TRANSPARENT_KEY = "#0b0c0d"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAC_LASER_SRC = PROJECT_ROOT / "src" / "gesture_gcn" / "overlay" / "mac_laser.swift"
MAC_LASER_BIN = PROJECT_ROOT / "src" / "gesture_gcn" / "overlay" / ".bin" / "mac_laser_pointer"


def ensure_mac_laser_binary() -> Path | None:
    """Compile the native click-through macOS AppKit laser pointer binary if supported."""
    if sys.platform != "darwin" or not MAC_LASER_SRC.exists():
        return None
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None
    MAC_LASER_BIN.parent.mkdir(parents=True, exist_ok=True)
    if MAC_LASER_BIN.exists() and MAC_LASER_BIN.stat().st_mtime >= MAC_LASER_SRC.stat().st_mtime:
        return MAC_LASER_BIN
    cache_dir = Path("/tmp/gesture-gcn-swift-cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = MAC_LASER_BIN.with_suffix(".tmp")
    res = subprocess.run(
        [swiftc, "-O", "-module-cache-path", str(cache_dir), str(MAC_LASER_SRC), "-o", str(tmp_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not tmp_out.exists():
        sys.stderr.write(f"[laser] swiftc build failed, falling back to Tk:\n{res.stderr}\n")
        return None
    tmp_out.replace(MAC_LASER_BIN)
    MAC_LASER_BIN.chmod(0o755)
    return MAC_LASER_BIN


def resolve_screen_geometry(root: tk.Tk, screen_index: int) -> tuple[int, int, int, int]:
    """Return (x_offset, y_offset, width, height) for the selected monitor index."""
    if sys.platform == "win32" and screen_index > 0:
        try:
            from ctypes import wintypes

            monitors: list[tuple[int, int, int, int]] = []
            MonitorEnumProc = ctypes.WINFUNCTYPE(
                ctypes.c_int,
                wintypes.HMONITOR,
                wintypes.HDC,
                ctypes.POINTER(wintypes.RECT),
                wintypes.LPARAM,
            )

            def _cb(_hm: Any, _hdc: Any, lprc: Any, _lp: Any) -> int:
                rc = lprc.contents
                monitors.append((rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top))
                return 1

            ctypes.windll.user32.EnumDisplayMonitors(0, 0, MonitorEnumProc(_cb), 0)
            if monitors:
                return monitors[min(screen_index, len(monitors) - 1)]
        except (AttributeError, OSError):
            pass
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


class PointerFeed:
    """Thread-safe holder for the newest pointer frame per hand."""

    def __init__(self, hand: str = "Right") -> None:
        self.hand = hand
        self._lock = threading.Lock()
        self._frame: dict[str, Any] | None = None
        self._updated = 0.0
        self._connected = False
        self._error: str | None = None

    def update(self, frame: dict[str, Any]) -> None:
        with self._lock:
            self._frame = frame
            self._updated = time.time()

    def clear(self) -> None:
        with self._lock:
            self._frame = None

    def set_status(self, connected: bool, error: str | None = None) -> None:
        with self._lock:
            self._connected = connected
            self._error = error

    def snapshot(self) -> tuple[dict[str, Any] | None, float, bool, str | None]:
        with self._lock:
            return self._frame, self._updated, self._connected, self._error


def _stream_loop(feed: PointerFeed, ws_url: str, stop: threading.Event) -> None:
    async def runner() -> None:
        connect_kwargs: dict[str, Any] = {"ping_interval": 20, "ping_timeout": 20}
        try:  # websockets >= 15 proxies localhost by default, which breaks 127.0.0.1
            import inspect

            if "proxy" in inspect.signature(websockets.connect).parameters:
                connect_kwargs["proxy"] = None
        except (TypeError, ValueError):
            connect_kwargs.setdefault("ping_interval", 20)

        while not stop.is_set():
            try:
                async with websockets.connect(ws_url, **connect_kwargs) as ws:
                    feed.set_status(True)
                    # Register as a read-only listener: the overlay never pushes landmarks,
                    # it only mirrors what the browser tab already streams to the server.
                    await ws.send(json.dumps({"action": "subscribe"}))
                    async for raw in ws:
                        if stop.is_set():
                            return
                        try:
                            msg = json.loads(raw)
                        except ValueError:
                            continue
                        for frame in msg.get("frames", []):
                            if feed.hand != "Any" and frame.get("hand") != feed.hand:
                                continue
                            key = (msg.get("source"), frame.get("hand"))
                            current, updated, _, _ = feed.snapshot()
                            if (
                                current
                                and current.get("key") != key
                                and time.time() - updated < 0.45
                            ):
                                continue
                            if frame.get("type") == "pointer_lost":
                                feed.clear()
                            else:
                                feed.update({**frame, "key": key})
            except Exception as exc:  # noqa: BLE001 - keep retrying, surface in the HUD
                feed.set_status(False, str(exc))
                await asyncio.sleep(1.5)

    asyncio.run(runner())


def _enable_click_through(root: tk.Tk) -> None:
    """Windows: WS_EX_TRANSPARENT + WS_EX_TOOLWINDOW so clicks land on the app underneath."""
    if sys.platform != "win32":
        return
    try:
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOOLWINDOW = 0x00000080
        user32 = ctypes.windll.user32
        current = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(
            hwnd,
            GWL_EXSTYLE,
            current | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW,
        )
    except (AttributeError, OSError, tk.TclError) as exc:
        print(f"提示：Windows 鼠标穿透样式设置未生效 ({exc})", file=sys.stderr)


class LaserOverlay:
    def __init__(self, root: tk.Tk, feed: PointerFeed, args: argparse.Namespace) -> None:
        self.root = root
        self.feed = feed
        self.args = args
        self.mirror = not args.no_mirror
        self.hidden = False
        self._x = 0.0
        self._y = 0.0
        self._initialised = False

        root.title("Gesture Laser Pointer")
        background = "systemTransparent" if sys.platform == "darwin" else TRANSPARENT_KEY
        root.configure(bg=background)
        root.attributes("-topmost", True)
        root.overrideredirect(True)
        if sys.platform == "darwin":
            root.attributes("-transparent", True)
        else:
            try:
                root.attributes("-transparentcolor", background)
            except tk.TclError as exc:
                raise SystemExit("当前 Tk 不支持透明背景，请使用网页指针。") from exc
        ox, oy, self.w, self.h = resolve_screen_geometry(root, getattr(args, "screen", 0))
        root.geometry(f"{self.w}x{self.h}+{ox}+{oy}")

        self.canvas = tk.Canvas(
            root, width=self.w, height=self.h, bg=background, highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)

        self.trail_items: list[int] = []
        self.halo = self.canvas.create_oval(0, 0, 0, 0, outline=args.color, width=3, state="hidden")
        self.dot = self.canvas.create_oval(0, 0, 0, 0, fill=args.color, outline="", state="hidden")
        self.hud = self.canvas.create_text(
            24,
            24,
            anchor="nw",
            fill="#9aa0a6",
            text="",
            font=("Segoe UI", 11),
        )

        root.bind("<Escape>", lambda _e: self.quit())
        root.bind("<KeyPress-m>", lambda _e: self.toggle_mirror())
        root.bind("<KeyPress-h>", lambda _e: self.toggle_hidden())

        self._loop()

    # -- overlay geometry ---------------------------------------------------
    def _screen_xy(self, x: float, y: float) -> tuple[float, float]:
        sx = (1.0 - x) if self.mirror else x
        return sx * self.w, y * self.h

    def _loop(self) -> None:
        frame, updated, connected, _err = self.feed.snapshot()
        now = time.time()
        fresh = frame is not None and (now - updated) < self.args.timeout

        if fresh and frame and not self.hidden:
            fx = float(frame.get("xa", frame["x"]))
            fy = float(frame.get("ya", frame["y"]))
            tx, ty = self._screen_xy(fx, fy)
            if not self._initialised:
                self._x, self._y = tx, ty
                self._initialised = True
            # Light local interpolation: server already applies the 1€ filter, this only
            # smooths the 30 Hz -> 60 Hz repaint gap.
            alpha = self.args.follow
            self._x += (tx - self._x) * alpha
            self._y += (ty - self._y) * alpha

            pinching = bool(frame.get("pinching"))
            strength = float(frame.get("strength") or 0.0)
            core = self.args.size * (1.0 + 0.35 * strength)
            halo_r = core * (2.4 if pinching else 3.4)

            self.canvas.coords(
                self.dot, self._x - core, self._y - core, self._x + core, self._y + core
            )
            self.canvas.coords(
                self.halo,
                self._x - halo_r,
                self._y - halo_r,
                self._x + halo_r,
                self._y + halo_r,
            )
            self.canvas.itemconfigure(self.dot, state="normal")
            self.canvas.itemconfigure(self.halo, state="normal", width=4 if pinching else 2)
            self._update_trail(self._x, self._y, speed=(frame.get("vx", 0.0) or 0.0))
        else:
            self._initialised = False
            self.canvas.itemconfigure(self.dot, state="hidden")
            self.canvas.itemconfigure(self.halo, state="hidden")
            self._clear_trail()

        status = "已连接" if connected else "未连接 / 重连中"
        hint = "Esc 退出 · M 镜像 · H 隐藏"
        self.canvas.itemconfigure(self.hud, text=f"激光笔 · {status} · {hint}")

        self.root.after(16, self._loop)

    def _update_trail(self, x: float, y: float, speed: float) -> None:
        if self.args.trail <= 0:
            return
        self.trail_items.append(
            self.canvas.create_oval(
                x - 2,
                y - 2,
                x + 2,
                y + 2,
                fill=self.args.color,
                outline="",
                stipple="gray50",
            )
        )
        while len(self.trail_items) > self.args.trail:
            self.canvas.delete(self.trail_items.pop(0))

    def _clear_trail(self) -> None:
        for item in self.trail_items:
            self.canvas.delete(item)
        self.trail_items.clear()

    # -- actions ------------------------------------------------------------
    def toggle_mirror(self) -> None:
        self.mirror = not self.mirror
        self._initialised = False

    def toggle_hidden(self) -> None:
        self.hidden = not self.hidden

    def quit(self) -> None:
        self.root.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Air laser pointer overlay (/ws/pointer).")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8000/ws/pointer")
    parser.add_argument("--hand", default="Right", choices=["Right", "Left", "Any"])
    parser.add_argument("--color", default="#ff3b30", help="Laser colour (CSS hex).")
    parser.add_argument("--size", type=float, default=7.0, help="Core radius in px.")
    parser.add_argument("--trail", type=int, default=8, help="Trail dots kept on screen (0 = off).")
    parser.add_argument(
        "--follow", type=float, default=0.55, help="Local interpolation factor (0-1]."
    )
    parser.add_argument(
        "--timeout", type=float, default=0.45, help="Hide the dot after N idle seconds."
    )
    parser.add_argument(
        "--no-mirror", action="store_true", help="Do not flip X (camera already mirrored)."
    )
    parser.add_argument(
        "--screen",
        type=int,
        default=0,
        help="Target display index (0 = primary, 1+ = external projector/monitor).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "tk"),
        default="auto",
        help="Overlay backend (macOS defaults to native AppKit click-through via swiftc).",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Compile native macOS click-through laser binary and exit.",
    )
    return parser.parse_args()


_MUTEX_HANDLES: list[object] = []


def _acquire_single_instance() -> bool:
    """Windows named mutex so a double launch cannot show two overlapping laser dots."""
    if sys.platform != "win32":
        return True
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, "LocalGestureGCNLaserPointer")
        # Read the error before touching the heap: a Python allocation can clobber it.
        last_error = kernel32.GetLastError()
        _MUTEX_HANDLES.append(handle)  # keep alive for the process lifetime
        return last_error != 183  # ERROR_ALREADY_EXISTS
    except (AttributeError, OSError):
        return True


def main() -> None:
    args = parse_args()
    if args.compile_only:
        bin_path = ensure_mac_laser_binary()
        if sys.platform == "darwin" and bin_path is None:
            raise SystemExit(1)
        print(f"Laser overlay ready: {bin_path or 'tk-fallback'}")
        return
    if not _acquire_single_instance():
        print("激光笔已在运行，本次启动退出。")
        return
    if sys.platform == "darwin" and args.backend in ("auto", "native"):
        bin_path = ensure_mac_laser_binary()
        if bin_path is not None:
            exec_argv = [
                str(bin_path),
                "--ws-url",
                args.ws_url,
                "--hand",
                args.hand,
                "--color",
                args.color,
                "--size",
                str(args.size),
                "--trail",
                str(args.trail),
                "--follow",
                str(args.follow),
                "--timeout",
                str(args.timeout),
                "--screen",
                str(max(0, args.screen)),
            ]
            if args.no_mirror:
                exec_argv.append("--no-mirror")
            os.execv(str(bin_path), exec_argv)

    feed = PointerFeed(hand=args.hand)
    stop = threading.Event()
    worker = threading.Thread(
        target=_stream_loop, args=(feed, args.ws_url, stop), daemon=True, name="pointer-stream"
    )
    worker.start()

    root = tk.Tk()
    LaserOverlay(root, feed, args)
    _enable_click_through(root)
    try:
        root.mainloop()
    finally:
        stop.set()
        print("激光笔已退出。")


if __name__ == "__main__":
    main()
