"""Cross-platform translucent unified circular liquid orb desktop overlay.

Subscribes to ``ws://127.0.0.1:8000/ws/overlay`` and renders ONE always-on-top,
semi-transparent circular orb split into Left & Right hemispheres:
- Left semicircle (cyan liquid): Left hand gesture type & recognition accuracy
- Right semicircle (orange liquid): Right hand gesture type & recognition accuracy
- Exact center badge on two-hand combos (zoom in / zoom out / reset)

Backends:
- macOS (default): compiles & execs native Swift AppKit binary (`mac_overlay.swift`)
  with per-pixel transparency, 60 FPS CoreGraphics dual-wave liquid, non-activating
  floating panel over full-screen Keynote / WPS / PowerPoint Spaces.
- Windows / Linux / fallback (`--backend tk`): pure-Python Tkinter + Win32 layered
  chroma-key transparency (`-transparentcolor`) with exact semicircle-clipped wave polygons.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SWIFT_SRC = PROJECT_ROOT / "src" / "gesture_gcn" / "overlay" / "mac_overlay.swift"
SWIFT_BIN = PROJECT_ROOT / "src" / "gesture_gcn" / "overlay" / ".bin" / "mac_gesture_overlay"


def ensure_mac_overlay_binary() -> Path | None:
    """Compile the macOS native AppKit overlay binary if needed and return its path."""
    if sys.platform != "darwin" or not SWIFT_SRC.exists():
        return None
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None

    SWIFT_BIN.parent.mkdir(parents=True, exist_ok=True)
    if SWIFT_BIN.exists() and SWIFT_BIN.stat().st_mtime >= SWIFT_SRC.stat().st_mtime:
        return SWIFT_BIN

    cache_dir = Path("/tmp/gesture-gcn-swift-cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = SWIFT_BIN.with_suffix(".tmp")
    cmd = [
        swiftc,
        "-O",
        "-module-cache-path",
        str(cache_dir),
        str(SWIFT_SRC),
        "-o",
        str(tmp_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not tmp_out.exists():
        sys.stderr.write(f"[overlay] swiftc build failed, falling back to Tk:\n{res.stderr}\n")
        return None
    tmp_out.replace(SWIFT_BIN)
    SWIFT_BIN.chmod(0o755)
    return SWIFT_BIN


def build_semicircle_liquid_polygon(
    cx: float,
    cy: float,
    radius: float,
    side: str,
    level: float,
    phase: float,
    amplitude: float = 3.0,
    steps: int = 24,
) -> list[float]:
    """Build a flat [x0, y0, ...] liquid polygon clipped strictly to Left or Right semicircle."""
    lvl = max(0.0, min(1.0, level))
    if lvl <= 0.005:
        return []

    water_y = (cy + radius) - lvl * (2.0 * radius)
    edge_taper = math.sin(lvl * math.pi)
    amp = max(0.8, amplitude * (0.35 + 0.65 * edge_taper))
    k = (2.0 * math.pi) / max(16.0, radius * 1.4)

    u_start, u_end = (-1.0, 0.0) if side == "Left" else (0.0, 1.0)
    top_pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        u = u_start + (u_end - u_start) * (i / steps)
        x = cx + u * radius
        chord_half = math.sqrt(max(0.0, 1.0 - u * u)) * radius
        y_min = cy - chord_half
        y_max = cy + chord_half
        wy = water_y + math.sin((x - (cx - radius)) * k + phase) * amp
        if wy < y_max:
            top_pts.append((x, max(y_min, min(y_max, wy))))

    if len(top_pts) < 2:
        return []

    coords: list[float] = []
    for px, py in top_pts:
        coords.extend((px, py))

    arc_steps = 18
    if side == "Left":
        # Rightmost top point sits at or near x <= cx; go down vertical axis to bottom pole (pi/2)
        # then sweep clockwise along bottom-left arc back to top_pts[0]
        x_first, y_first = top_pts[0]
        a_end = math.atan2(y_first - cy, x_first - cx)
        a_start = 0.5 * math.pi
        if a_end < a_start:
            a_end += 2.0 * math.pi
        coords.extend((cx, cy + radius))
        for j in range(1, arc_steps):
            ang = a_start + (a_end - a_start) * (j / arc_steps)
            coords.extend((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    else:
        # Rightmost point lies on outer right arc; sweep clockwise down to bottom pole (pi/2)
        x_last, y_last = top_pts[-1]
        a_start = math.atan2(y_last - cy, x_last - cx)
        a_end = 0.5 * math.pi
        if a_end < a_start:
            a_end += 2.0 * math.pi
        for j in range(1, arc_steps):
            ang = a_start + (a_end - a_start) * (j / arc_steps)
            coords.extend((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
        coords.extend((cx, cy + radius))

    return coords


def build_circle_liquid_polygon(
    cx: float,
    cy: float,
    radius: float,
    level: float,
    phase: float,
    amplitude: float = 3.2,
    steps: int = 36,
) -> list[float]:
    """Build a flat [x0, y0, ...] polygon for liquid clipped inside a full circle."""
    lvl = max(0.0, min(1.0, level))
    if lvl <= 0.005:
        return []
    water_y = (cy + radius) - lvl * (2.0 * radius)
    edge_taper = math.sin(lvl * math.pi)
    amp = max(0.8, amplitude * (0.35 + 0.65 * edge_taper))
    k = (2.0 * math.pi) / max(16.0, radius * 1.65)

    top_pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        u = -1.0 + 2.0 * (i / steps)
        x = cx + u * radius
        chord_half = math.sqrt(max(0.0, 1.0 - u * u)) * radius
        y_min = cy - chord_half
        y_max = cy + chord_half
        wy = water_y + math.sin((x - (cx - radius)) * k + phase) * amp
        if wy < y_max:
            top_pts.append((x, max(y_min, min(y_max, wy))))

    if len(top_pts) < 2:
        return []

    x_left, y_left = top_pts[0]
    x_right, y_right = top_pts[-1]
    a_right = math.atan2(y_right - cy, x_right - cx)
    a_left = math.atan2(y_left - cy, x_left - cx)
    if a_left < a_right:
        a_left += 2.0 * math.pi

    coords: list[float] = []
    for px, py in top_pts:
        coords.extend((px, py))

    arc_steps = 28
    for j in range(1, arc_steps):
        ang = a_right + (a_left - a_right) * (j / arc_steps)
        coords.extend((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))

    return coords


def _enable_win32_dpi_awareness() -> bool:
    """Enable per-monitor/system DPI awareness on Windows for crisp circular orb rendering."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        # Prefer Per-Monitor v2 (Windows 10 1703+), fall back to shcore / user32
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            return True
        except (AttributeError, OSError):
            pass
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            return True
        except (AttributeError, OSError):
            pass
        ctypes.windll.user32.SetProcessDPIAware()
        return True
    except (AttributeError, OSError):
        return False


def _enforce_win32_topmost(hwnd: int) -> bool:
    """Keep the Windows overlay above full-screen PowerPoint / WPS without stealing focus."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        import ctypes

        hwnd_topmost = -1
        swp_nosize = 0x0001
        swp_nomove = 0x0002
        swp_noactivate = 0x0010
        swp_showwindow = 0x0040
        return bool(
            ctypes.windll.user32.SetWindowPos(
                hwnd,
                hwnd_topmost,
                0,
                0,
                0,
                0,
                swp_nomove | swp_nosize | swp_noactivate | swp_showwindow,
            )
        )
    except (AttributeError, OSError):
        return False


def run_tk_overlay(ws_url: str) -> None:
    """Pure-Python Tkinter + websockets translucent single-orb split floating window."""
    _enable_win32_dpi_awareness()
    import tkinter as tk

    import websockets

    state: dict[str, Any] = {
        "connected": False,
        "control_enabled": True,
        "alpha": 0.85,
        "display": {
            "show_function": True,
            "show_gesture": True,
            "show_liquid": True,
            "show_accuracy_text": True,
            "show_hand_title": True,
        },
        "two_hand_active": False,
        "two_hand_zh": "",
        "two_hand_func_zh": "",
        "Left": {
            "detected": False,
            "zh": "未检测",
            "func_zh": "--",
            "confidence": 0.0,
            "is_dynamic": False,
            "disp": 0.0,
        },
        "Right": {
            "detected": False,
            "zh": "未检测",
            "func_zh": "--",
            "confidence": 0.0,
            "is_dynamic": False,
            "disp": 0.0,
        },
    }
    state_lock = threading.Lock()
    stop_evt = threading.Event()
    out_queue: list[str] = []

    def ws_worker() -> None:
        async def loop() -> None:
            connect_kwargs: dict[str, Any] = {"ping_interval": 20, "ping_timeout": 20}
            try:
                import inspect

                if "proxy" in inspect.signature(websockets.connect).parameters:
                    connect_kwargs["proxy"] = None
            except (TypeError, ValueError):
                connect_kwargs.pop("proxy", None)

            while not stop_evt.is_set():
                try:
                    async with websockets.connect(ws_url, **connect_kwargs) as ws:
                        with state_lock:
                            state["connected"] = True
                        while not stop_evt.is_set():
                            while out_queue:
                                await ws.send(out_queue.pop(0))
                            try:
                                raw = await asyncio.wait_for(ws.recv(), timeout=0.25)
                            except asyncio.TimeoutError:
                                continue
                            msg = json.loads(raw)
                            if msg.get("event") != "overlay_state":
                                continue
                            with state_lock:
                                state["control_enabled"] = bool(msg.get("control_enabled", True))
                                disp = msg.get("display")
                                if isinstance(disp, dict):
                                    for k in state["display"]:
                                        if k in disp:
                                            state["display"][k] = bool(disp[k])
                                th = msg.get("two_hand") or {}
                                state["two_hand_active"] = bool(th.get("active", False))
                                state["two_hand_zh"] = str(th.get("zh", ""))
                                state["two_hand_func_zh"] = str(th.get("func_zh", ""))
                                for side in ("Left", "Right"):
                                    h = msg.get(side)
                                    if isinstance(h, dict):
                                        state[side]["detected"] = bool(h.get("detected", False))
                                        state[side]["zh"] = str(h.get("zh", "未检测"))
                                        state[side]["func_zh"] = str(h.get("func_zh", "--"))
                                        state[side]["confidence"] = float(h.get("confidence", 0.0))
                                        state[side]["is_dynamic"] = bool(h.get("is_dynamic", False))
                except (OSError, ValueError, websockets.WebSocketException):
                    with state_lock:
                        state["connected"] = False
                        state["two_hand_active"] = False
                        state["Left"]["detected"] = False
                        state["Right"]["detected"] = False
                    await asyncio.sleep(1.5)

        asyncio.run(loop())

    worker = threading.Thread(target=ws_worker, daemon=True)
    worker.start()

    root = tk.Tk()
    root.title("手势状态悬浮窗")
    root.overrideredirect(True)
    root.wm_attributes("-topmost", True)

    chroma_bg = "#010203"
    canvas_bg = chroma_bg
    if sys.platform == "win32":
        root.config(bg=chroma_bg)
        root.wm_attributes("-transparentcolor", chroma_bg)
        root.wm_attributes("-alpha", state["alpha"])
    elif sys.platform == "darwin":
        try:
            root.wm_attributes("-transparent", True)
            root.config(bg="systemTransparent")
            canvas_bg = "systemTransparent"
        except tk.TclError:
            canvas_bg = "#0b1120"
            root.config(bg=canvas_bg)
        root.wm_attributes("-alpha", state["alpha"])
    else:
        canvas_bg = "#0b1120"
        root.config(bg=canvas_bg)
        try:
            root.wm_attributes("-alpha", state["alpha"])
        except tk.TclError:
            pass

    win_w, win_h = 192, 192
    scr_w = root.winfo_screenwidth()
    root.geometry(f"{win_w}x{win_h}+{max(20, scr_w - win_w - 26)}+36")

    hwnd = 0
    if sys.platform == "win32":
        try:
            import ctypes

            root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
            gwl_exstyle = -20
            ws_ex_noactivate = 0x08000000
            ws_ex_toolwindow = 0x00000080
            cur_style = ctypes.windll.user32.GetWindowLongW(hwnd, gwl_exstyle)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, gwl_exstyle, cur_style | ws_ex_noactivate | ws_ex_toolwindow
            )
            _enforce_win32_topmost(hwnd)
        except (AttributeError, OSError):
            hwnd = 0

    canvas = tk.Canvas(
        root, width=win_w, height=win_h, bg=canvas_bg, highlightthickness=0, bd=0
    )
    canvas.pack(fill="both", expand=True)

    cx, cy, r = 96.0, 96.0, 82.0
    close_cx = cx + r * 0.707
    close_cy = cy - r * 0.707
    drag = {"x": 0, "y": 0}

    def on_press(event: Any) -> None:
        if math.hypot(event.x - close_cx, event.y - close_cy) <= 13.0:
            close_app()
            return
        drag["x"] = event.x_root - root.winfo_x()
        drag["y"] = event.y_root - root.winfo_y()

    def on_motion(event: Any) -> None:
        nx = event.x_root - drag["x"]
        ny = event.y_root - drag["y"]
        root.geometry(f"+{nx}+{ny}")

    def on_wheel(event: Any) -> None:
        delta = 0.04 if getattr(event, "delta", 0) > 0 else -0.04
        state["alpha"] = max(0.40, min(0.98, state["alpha"] + delta))
        try:
            root.wm_attributes("-alpha", state["alpha"])
        except tk.TclError:
            pass

    def close_app() -> None:
        stop_evt.set()
        root.destroy()

    menu = tk.Menu(root, tearoff=0)
    menu.add_command(
        label="切换手势操控开关",
        command=lambda: out_queue.append('{"action":"toggle_control"}'),
    )
    menu.add_separator()
    for lbl_txt, fld in (
        ("显示/隐藏：功能名称", "show_function"),
        ("显示/隐藏：手势类别(小字)", "show_gesture"),
        ("显示/隐藏：液体填充精度", "show_liquid"),
        ("显示/隐藏：精度数值", "show_accuracy_text"),
        ("显示/隐藏：左右手标签", "show_hand_title"),
    ):
        menu.add_command(
            label=lbl_txt,
            command=lambda f=fld: out_queue.append(
                json.dumps({"action": "toggle_display", "field": f})
            ),
        )
    menu.add_separator()
    menu.add_command(label="关闭圆形悬浮窗", command=close_app)

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<MouseWheel>", on_wheel)
    canvas.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))
    canvas.bind("<Button-2>", lambda e: menu.tk_popup(e.x_root, e.y_root))

    phase = 0.0
    last_ts = time.perf_counter()
    last_topmost_ts = 0.0

    def render_tick() -> None:
        nonlocal phase, last_ts, last_topmost_ts
        if stop_evt.is_set():
            return
        now = time.perf_counter()
        dt = min(0.1, max(0.005, now - last_ts))
        last_ts = now
        if sys.platform == "win32" and hwnd and (now - last_topmost_ts) >= 1.2:
            _enforce_win32_topmost(hwnd)
            last_topmost_ts = now

        with state_lock:
            conn = state["connected"]
            ctrl_on = state["control_enabled"]
            disp_cfg = dict(state["display"])
            th_active = state["two_hand_active"]
            th_zh = state["two_hand_zh"]
            th_func = state["two_hand_func_zh"]
            snap_l = dict(state["Left"])
            snap_r = dict(state["Right"])
            for side, sn in (("Left", snap_l), ("Right", snap_r)):
                tgt = (
                    min(1.0, max(0.03, sn["confidence"]))
                    if (conn and sn["detected"] and disp_cfg["show_liquid"])
                    else 0.0
                )
                cur = state[side]["disp"]
                cur += (tgt - cur) * min(1.0, dt * 10.0)
                state[side]["disp"] = cur
                sn["disp"] = cur

        dyn = snap_l["is_dynamic"] or snap_r["is_dynamic"]
        phase = (phase + dt * (5.0 if dyn else 3.2)) % (math.pi * 200.0)

        canvas.delete("all")
        font_family = "PingFang SC" if sys.platform == "darwin" else "Microsoft YaHei UI"

        # Unified sphere background
        canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#0f172a", outline="", width=0)

        # Left & Right semicircle liquid waves
        hemispheres = [
            ("Left", "左手", cx - 40.0, snap_l, "#0891b2", "#22d3ee", 0.0),
            ("Right", "右手", cx + 40.0, snap_r, "#ea580c", "#fb923c", 1.85),
        ]
        if disp_cfg["show_liquid"]:
            for side, _title, _tx, sn, col_main, col_light, p_off in hemispheres:
                back_poly = build_semicircle_liquid_polygon(
                    cx, cy, r - 1.5, side, sn["disp"], -phase * 0.85 + p_off + 2.0, amplitude=2.6
                )
                if back_poly:
                    canvas.create_polygon(back_poly, fill=col_main, outline="", smooth=False)
                front_poly = build_semicircle_liquid_polygon(
                    cx, cy, r - 1.5, side, sn["disp"], phase + p_off, amplitude=3.4 if dyn else 2.4
                )
                if front_poly:
                    canvas.create_polygon(front_poly, fill=col_light, outline="", smooth=False)

        # Center vertical divider
        canvas.create_line(cx, cy - r + 10, cx, cy + r - 10, fill="#334155", width=1)

        # Outer circular rim
        rim_col = (
            "#64748b"
            if not conn
            else (
                "#f59e0b"
                if not ctrl_on
                else ("#38bdf8" if (snap_l["detected"] or snap_r["detected"]) else "#475569")
            )
        )
        canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill="", outline=rim_col, width=2)

        # Configurable Left & Right hemisphere text stack
        for _side, title, tx, sn, _col_main, col_light, _p_off in hemispheres:
            active = conn and sn["detected"]
            rows: list[tuple[str, int, str, bool, float]] = []
            if disp_cfg["show_hand_title"]:
                rows.append((title, 9, col_light if active else "#94a3b8", True, 14.0))
            if disp_cfg["show_function"]:
                f_txt = "--" if not active else (sn["func_zh"] or "待命")
                f_sz = 11 if len(f_txt) >= 4 else (13 if len(f_txt) == 3 else 14)
                rows.append((f_txt, f_sz, "#ffffff" if active else "#94a3b8", True, 21.0))
            if disp_cfg["show_gesture"]:
                g_txt = "未连接" if not conn else (sn["zh"] if sn["detected"] else "未检测")
                rows.append((g_txt, 9, "#e2e8f0" if active else "#64748b", False, 14.0))
            if disp_cfg["show_accuracy_text"]:
                p_txt = f"{round(sn['confidence'] * 100)}%" if active else "--%"
                rows.append((p_txt, 9, "#f8fafc" if active else "#64748b", True, 14.0))

            if rows:
                gap = 2.5
                total_h = sum(it[4] for it in rows) + gap * (len(rows) - 1)
                cur_y = cy - total_h * 0.5
                for txt, f_sz, fg_col, is_bold, row_h in rows:
                    ymid = cur_y + row_h * 0.5
                    f_spec = (font_family, f_sz, "bold") if is_bold else (font_family, f_sz)
                    canvas.create_text(tx + 1, ymid + 1, text=txt, fill="#020617", font=f_spec)
                    canvas.create_text(tx, ymid, text=txt, fill=fg_col, font=f_spec)
                    cur_y += row_h + gap

        if not conn:
            canvas.create_text(cx, cy - 62, text="连接中", fill="#cbd5e1", font=(font_family, 8, "bold"))
        elif not ctrl_on:
            canvas.create_text(cx, cy - 62, text="⏸ 已暂停", fill="#fbbf24", font=(font_family, 8, "bold"))

        if conn and th_active:
            badge = th_func if (disp_cfg["show_function"] and th_func) else (th_zh if disp_cfg["show_gesture"] else "")
            if badge:
                canvas.create_rectangle(
                    cx - 36, cy - 12, cx + 36, cy + 12, fill="#0f172a", outline="#a78bfa", width=1
                )
                canvas.create_text(cx, cy, text=badge, fill="#ddd6fe", font=(font_family, 10, "bold"))

        # Top-right rim close button
        canvas.create_oval(
            close_cx - 9, close_cy - 9, close_cx + 9, close_cy + 9, fill="#1e293b", outline="#475569"
        )
        canvas.create_text(close_cx, close_cy, text="×", fill="#e2e8f0", font=(font_family, 10, "bold"))

        root.after(33, render_tick)

    root.protocol("WM_DELETE_WINDOW", close_app)
    render_tick()
    root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch translucent unified circular gesture status overlay."
    )
    parser.add_argument(
        "--ws-url",
        type=str,
        default="ws://127.0.0.1:8000/ws/overlay",
        help="Overlay WebSocket stream URL.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "tk"),
        default="auto",
        help="Rendering backend (macOS defaults to native AppKit via swiftc).",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Compile native overlay binary (if supported) and exit without opening GUI.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.compile_only:
        bin_path = ensure_mac_overlay_binary()
        if sys.platform == "darwin" and bin_path is None:
            sys.exit(1)
        print(f"Overlay ready: {bin_path or 'tk-fallback'}")
        return

    if sys.platform == "darwin" and args.backend in ("auto", "native"):
        bin_path = ensure_mac_overlay_binary()
        if bin_path is not None:
            os.execv(str(bin_path), [str(bin_path), "--ws-url", args.ws_url])

    run_tk_overlay(args.ws_url)


if __name__ == "__main__":
    main()
