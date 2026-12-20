"""Standalone decoupled Windows/macOS PC controller subscribing to the Gesture Event API (/ws/events).

Runs directly on Windows or macOS Python with zero PyTorch / pyautogui dependencies:
- Windows: native Win32 SendInput via user32.dll
- macOS:   native CoreGraphics CGEventPost via ApplicationServices.framework (+ osascript for audio)

Connects to the local or remote recognition server over WebSocket and executes mapped OS controls
such as PowerPoint / Keynote slide navigation, zoom in/out, and media/volume actions.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import fnmatch
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Protocol

import websockets
import yaml

# ---------------------------------------------------------------------------
# Windows native SendInput definitions (guarded so macOS/Linux import cleanly)
# ---------------------------------------------------------------------------
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120

EXTENDED_VKS: frozenset[int] = frozenset({0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E})

VK_MAP: dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "shift": 0x10,
    "alt": 0x12,
    "option": 0x12,
    "cmd": 0x5B,
    "command": 0x5B,
    "win": 0x5B,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "plus": 0xBB,
    "equal": 0xBB,
    "minus": 0xBD,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
    "volume_mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "media_play_pause": 0xB3,
    **{str(d): 0x30 + d for d in range(10)},
    **{chr(ord("a") + i): 0x41 + i for i in range(26)},
}

if sys.platform == "win32":
    from ctypes import wintypes

    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("_union",)
        _fields_ = [
            ("type", wintypes.DWORD),
            ("_union", _INPUT_UNION),
        ]


# ---------------------------------------------------------------------------
# macOS native CoreGraphics virtual keycodes & modifier masks (Carbon HIToolbox)
# ---------------------------------------------------------------------------
MAC_CG_HID_EVENT_TAP = 0

MAC_MODIFIER_FLAGS: dict[str, int] = {
    "shift": 1 << 17,     # kCGEventFlagMaskShift
    "ctrl": 1 << 18,      # kCGEventFlagMaskControl
    "control": 1 << 18,
    "alt": 1 << 19,       # kCGEventFlagMaskAlternate
    "option": 1 << 19,
    "cmd": 1 << 20,       # kCGEventFlagMaskCommand
    "command": 1 << 20,
    "meta": 1 << 20,
    "super": 1 << 20,
}

MAC_KEYCODE_MAP: dict[str, int] = {
    "a": 0x00,
    "s": 0x01,
    "d": 0x02,
    "f": 0x03,
    "h": 0x04,
    "g": 0x05,
    "z": 0x06,
    "x": 0x07,
    "c": 0x08,
    "v": 0x09,
    "b": 0x0B,
    "q": 0x0C,
    "w": 0x0D,
    "e": 0x0E,
    "r": 0x0F,
    "y": 0x10,
    "t": 0x11,
    "1": 0x12,
    "2": 0x13,
    "3": 0x14,
    "4": 0x15,
    "6": 0x16,
    "5": 0x17,
    "equal": 0x18,
    "plus": 0x18,
    "9": 0x19,
    "7": 0x1A,
    "minus": 0x1B,
    "8": 0x1C,
    "0": 0x1D,
    "o": 0x1F,
    "u": 0x20,
    "i": 0x22,
    "p": 0x23,
    "enter": 0x24,
    "return": 0x24,
    "l": 0x25,
    "j": 0x26,
    "k": 0x28,
    "n": 0x2D,
    "m": 0x2E,
    "tab": 0x30,
    "space": 0x31,
    "esc": 0x35,
    "escape": 0x35,
    "f1": 0x7A,
    "f2": 0x78,
    "f3": 0x63,
    "f4": 0x76,
    "f5": 0x60,
    "f6": 0x61,
    "f7": 0x62,
    "f8": 0x64,
    "f9": 0x65,
    "f10": 0x6D,
    "f11": 0x67,
    "f12": 0x6F,
    "home": 0x73,
    "pageup": 0x74,
    "end": 0x77,
    "pagedown": 0x79,
    "left": 0x7B,
    "right": 0x7C,
    "down": 0x7D,
    "up": 0x7E,
}


class ActionExecutor(Protocol):
    """Common interface for platform-specific OS action executors."""

    def execute(self, rule: dict[str, Any]) -> str: ...
    def note_foreground_process(self, process: str | None, title: str | None = None) -> None: ...


class Win32ActionExecutor:
    """Executes OS-level keyboard & zoom actions natively via Win32 SendInput."""

    def __init__(
        self,
        zoom_method: str = "ctrl_wheel",
        zoom_steps: int = 2,
        dry_run: bool = False,
        presentation_app: str = "auto",
    ) -> None:
        self.zoom_method = zoom_method
        self.zoom_steps = max(1, int(zoom_steps))
        self.dry_run = dry_run
        self.presentation_app = (presentation_app or "auto").strip().lower()
        self._ppt_showing = False
        self._cached_app: str = "powerpoint"
        self._cached_app_ts: float = 0.0
        self._user32 = (
            ctypes.WinDLL("user32", use_last_error=True) if sys.platform == "win32" else None
        )

    def note_foreground_process(self, process: str | None, title: str | None = None) -> None:
        blob = f"{process or ''} {title or ''}".lower()
        if not blob.strip():
            return
        self._cached_app = "wps" if ("wps" in blob or "wpp" in blob or "金山" in blob) else "powerpoint"
        self._cached_app_ts = time.monotonic()

    def _detect_presentation_app(self) -> str:
        """Detect foreground presentation app (PowerPoint / WPS) on Windows with 1.5s TTL cache."""
        if self.presentation_app != "auto":
            return self.presentation_app
        now = time.monotonic()
        if self._cached_app_ts > 0.0 and (now - self._cached_app_ts) <= 1.5:
            return self._cached_app
        if self.dry_run or self._user32 is None or sys.platform != "win32":
            return "powerpoint"
        try:
            hwnd = self._user32.GetForegroundWindow()
            if not hwnd:
                return "powerpoint"
            buf = ctypes.create_unicode_buffer(256)
            self._user32.GetWindowTextW(hwnd, buf, 256)
            title = buf.value.lower()
            app = "wps" if ("wps" in title or "wpp" in title or "金山" in title) else "powerpoint"
            self._cached_app = app
            self._cached_app_ts = now
            return app
        except (AttributeError, OSError, ValueError):
            return "powerpoint"

    def _send_inputs(self, inputs: list[Any]) -> None:
        if self.dry_run or self._user32 is None or sys.platform != "win32":
            return
        arr = (INPUT * len(inputs))(*inputs)
        self._user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))

    def _key_event(self, vk: int, key_up: bool = False) -> Any:
        flags = KEYEVENTF_KEYUP if key_up else 0
        if vk in EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        scan = 0
        if self._user32 is not None and sys.platform == "win32":
            try:
                scan = int(self._user32.MapVirtualKeyW(vk, 0)) & 0xFFFF
            except (AttributeError, OSError, TypeError, ValueError):
                scan = 0
        return INPUT(
            type=INPUT_KEYBOARD,
            ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0),
        )

    def press_hotkey(self, *key_names: str) -> None:
        if self.dry_run or self._user32 is None or sys.platform != "win32":
            return
        vks = [VK_MAP[k.lower()] for k in key_names if k.lower() in VK_MAP]
        if not vks:
            return
        events = [self._key_event(vk, key_up=False) for vk in vks]
        events.extend(self._key_event(vk, key_up=True) for vk in reversed(vks))
        self._send_inputs(events)

    def ctrl_wheel(self, notches: int) -> None:
        if self.dry_run or self._user32 is None or sys.platform != "win32":
            return
        ctrl_vk = VK_MAP["ctrl"]
        self._send_inputs([self._key_event(ctrl_vk, key_up=False)])
        time.sleep(0.015)
        try:
            step_delta = WHEEL_DELTA if notches > 0 else -WHEEL_DELTA
            for _ in range(abs(notches)):
                wheel_in = INPUT(
                    type=INPUT_MOUSE,
                    mi=MOUSEINPUT(
                        dx=0,
                        dy=0,
                        mouseData=ctypes.c_uint32(step_delta).value,
                        dwFlags=MOUSEEVENTF_WHEEL,
                        time=0,
                        dwExtraInfo=0,
                    ),
                )
                self._send_inputs([wheel_in])
                time.sleep(0.015)
        finally:
            self._send_inputs([self._key_event(ctrl_vk, key_up=True)])

    def execute(self, rule: dict[str, Any]) -> str:
        action = str(rule.get("action", "")).strip()
        if action == "ppt_next":
            self.press_hotkey("pagedown")
            return "PPT 下一页 (PageDown)"
        if action == "ppt_prev":
            self.press_hotkey("pageup")
            return "PPT 上一页 (PageUp)"
        if action == "ppt_next_arrow":
            self.press_hotkey("right")
            return "PPT 下一页 (Right)"
        if action == "ppt_prev_arrow":
            self.press_hotkey("left")
            return "PPT 上一页 (Left)"
        if action == "ppt_start":
            self._ppt_showing = True
            app = self._detect_presentation_app()
            self.press_hotkey("f5")
            tag = "WPS" if app == "wps" else "PPT"
            return f"开始 {tag} 放映 (F5)"
        if action == "ppt_current":
            self._ppt_showing = True
            app = self._detect_presentation_app()
            self.press_hotkey("shift", "f5")
            tag = "WPS" if app == "wps" else "PPT"
            return f"从当前页放映 {tag} (Shift+F5)"
        if action == "ppt_stop":
            self._ppt_showing = False
            self.press_hotkey("esc")
            return "退出 PPT 放映 (Esc)"
        if action == "ppt_toggle_show":
            self._ppt_showing = not self._ppt_showing
            if self._ppt_showing:
                app = self._detect_presentation_app()
                self.press_hotkey("shift", "f5")
                tag = "WPS" if app == "wps" else "PPT"
                return f"开始 {tag} 放映 (Shift+F5)"
            self.press_hotkey("esc")
            return "退出 PPT 放映 (Esc)"
        if action == "ppt_black_screen":
            self.press_hotkey("b")
            return "PPT/WPS 黑屏切换 (B)"
        if action == "ppt_white_screen":
            self.press_hotkey("w")
            return "PPT/WPS 白屏切换 (W)"
        if action == "zoom_in":
            if self.zoom_method == "ctrl_plus_minus":
                for _ in range(self.zoom_steps):
                    self.press_hotkey("ctrl", "plus")
                return f"放大 (Ctrl+'+' ×{self.zoom_steps})"
            self.ctrl_wheel(self.zoom_steps)
            return f"放大 (Ctrl+滚轮上 ×{self.zoom_steps})"
        if action == "zoom_out":
            if self.zoom_method == "ctrl_plus_minus":
                for _ in range(self.zoom_steps):
                    self.press_hotkey("ctrl", "minus")
                return f"缩小 (Ctrl+'-' ×{self.zoom_steps})"
            self.ctrl_wheel(-self.zoom_steps)
            return f"缩小 (Ctrl+滚轮下 ×{self.zoom_steps})"
        if action == "zoom_reset":
            self.press_hotkey("ctrl", "0")
            return "重置缩放 (Ctrl+0)"
        if action == "media_play_pause":
            self.press_hotkey("media_play_pause")
            return "播放/暂停媒体"
        if action == "volume_up":
            self.press_hotkey("volume_up")
            return "音量 +"
        if action == "volume_down":
            self.press_hotkey("volume_down")
            return "音量 -"
        if action == "volume_mute":
            self.press_hotkey("volume_mute")
            return "静音切换"
        if action == "key":
            key = str(rule.get("key", ""))
            self.press_hotkey(key)
            return f"按键 ({key})"
        if action == "hotkey":
            keys = [str(k) for k in rule.get("keys", [])]
            self.press_hotkey(*keys)
            return f"组合键 ({'+'.join(keys)})"
        return f"未识别动作: {action}"


class MacActionExecutor:
    """Executes OS-level keyboard, zoom & audio actions natively on macOS via CoreGraphics."""

    def __init__(
        self,
        zoom_method: str = "cmd_plus_minus",
        zoom_steps: int = 2,
        dry_run: bool = False,
        presentation_app: str = "auto",
    ) -> None:
        self.zoom_method = zoom_method
        self.zoom_steps = max(1, int(zoom_steps))
        self.dry_run = dry_run
        self.presentation_app = (presentation_app or "auto").strip().lower()
        self._ppt_showing = False
        self._cached_app: str = "powerpoint"
        self._cached_app_ts: float = 0.0
        self._app_services: Any = None
        self.accessibility_trusted: bool | None = None

        if sys.platform == "darwin":
            lib = ctypes.CDLL(
                "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
            )
            lib.CGEventCreateKeyboardEvent.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint16,
                ctypes.c_bool,
            ]
            lib.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
            lib.CGEventSetFlags.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            lib.CGEventSetFlags.restype = None
            lib.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            lib.CGEventPost.restype = None
            lib.CFRelease.argtypes = [ctypes.c_void_p]
            lib.CFRelease.restype = None
            lib.AXIsProcessTrusted.argtypes = []
            lib.AXIsProcessTrusted.restype = ctypes.c_bool
            self._app_services = lib
            self.accessibility_trusted = bool(lib.AXIsProcessTrusted())

    def _post_key(self, keycode: int, flags: int = 0) -> None:
        if self.dry_run or self._app_services is None:
            return
        lib = self._app_services
        ev_down = lib.CGEventCreateKeyboardEvent(None, keycode, True)
        if ev_down:
            if flags:
                lib.CGEventSetFlags(ev_down, flags)
            lib.CGEventPost(MAC_CG_HID_EVENT_TAP, ev_down)
            lib.CFRelease(ev_down)
        time.sleep(0.01)
        ev_up = lib.CGEventCreateKeyboardEvent(None, keycode, False)
        if ev_up:
            if flags:
                lib.CGEventSetFlags(ev_up, flags)
            lib.CGEventPost(MAC_CG_HID_EVENT_TAP, ev_up)
            lib.CFRelease(ev_up)

    def press_hotkey(self, *key_names: str) -> None:
        flags = 0
        keycodes: list[int] = []
        for raw_key in key_names:
            k = raw_key.lower().strip()
            if k in MAC_MODIFIER_FLAGS:
                flags |= MAC_MODIFIER_FLAGS[k]
            elif k in MAC_KEYCODE_MAP:
                keycodes.append(MAC_KEYCODE_MAP[k])
        for kc in keycodes:
            self._post_key(kc, flags)

    def note_foreground_process(self, process: str | None, title: str | None = None) -> None:
        name = f"{process or ''} {title or ''}".lower()
        if not name.strip():
            return
        if "keynote" in name:
            self._cached_app = "keynote"
        elif "wps" in name:
            self._cached_app = "wps"
        else:
            self._cached_app = "powerpoint"
        self._cached_app_ts = time.monotonic()

    def _detect_presentation_app(self) -> str:
        """Detect foreground presentation app (PowerPoint / Keynote / WPS) on macOS with 1.5s TTL cache."""
        if self.presentation_app != "auto":
            return self.presentation_app
        now = time.monotonic()
        if self._cached_app_ts > 0.0 and (now - self._cached_app_ts) <= 1.5:
            return self._cached_app
        if self.dry_run or sys.platform != "darwin":
            return "powerpoint"
        try:
            res = subprocess.run(
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to get name of first application process whose frontmost is true',
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=0.6,
            )
            name = (res.stdout or "").strip().lower()
            app = "keynote" if "keynote" in name else ("wps" if "wps" in name else "powerpoint")
            self._cached_app = app
            self._cached_app_ts = now
            return app
        except (OSError, subprocess.SubprocessError, ValueError):
            return "powerpoint"

    def _run_osascript(self, script: str) -> None:
        if self.dry_run or sys.platform != "darwin":
            return
        try:
            subprocess.run(
                ["osascript", "-e", script],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
        except (OSError, subprocess.SubprocessError):
            return

    def execute(self, rule: dict[str, Any]) -> str:
        action = str(rule.get("action", "")).strip()
        if action == "ppt_next":
            self.press_hotkey("pagedown")
            return "PPT/Keynote 下一页 (PageDown)"
        if action == "ppt_prev":
            self.press_hotkey("pageup")
            return "PPT/Keynote 上一页 (PageUp)"
        if action == "ppt_next_arrow":
            self.press_hotkey("right")
            return "PPT/Keynote 下一页 (Right)"
        if action == "ppt_prev_arrow":
            self.press_hotkey("left")
            return "PPT/Keynote 上一页 (Left)"
        if action == "ppt_start":
            self._ppt_showing = True
            app = self._detect_presentation_app()
            if app == "keynote":
                self.press_hotkey("cmd", "alt", "p")
                return "开始 Keynote 放映 (Cmd+Option+P)"
            if app == "wps":
                self.press_hotkey("f5")
                return "开始 WPS 放映 (F5)"
            self.press_hotkey("cmd", "shift", "return")
            return "开始 PPT 放映 (Cmd+Shift+Return)"
        if action == "ppt_current":
            self._ppt_showing = True
            app = self._detect_presentation_app()
            if app == "keynote":
                self.press_hotkey("cmd", "alt", "p")
                return "从当前页放映 Keynote (Cmd+Option+P)"
            if app == "wps":
                self.press_hotkey("shift", "f5")
                return "从当前页放映 WPS (Shift+F5)"
            self.press_hotkey("cmd", "return")
            return "从当前页放映 (Cmd+Return)"
        if action == "ppt_stop":
            self._ppt_showing = False
            self.press_hotkey("esc")
            return "退出放映 (Esc)"
        if action == "ppt_toggle_show":
            self._ppt_showing = not self._ppt_showing
            if self._ppt_showing:
                app = self._detect_presentation_app()
                if app == "keynote":
                    self.press_hotkey("cmd", "alt", "p")
                    return "开始 Keynote 放映 (Cmd+Option+P)"
                if app == "wps":
                    self.press_hotkey("shift", "f5")
                    return "开始 WPS 放映 (Shift+F5)"
                self.press_hotkey("cmd", "return")
                return "开始 PPT 放映 (Cmd+Return)"
            self.press_hotkey("esc")
            return "退出放映 (Esc)"
        if action == "ppt_black_screen":
            self.press_hotkey("b")
            return "PPT/Keynote 黑屏切换 (B)"
        if action == "ppt_white_screen":
            self.press_hotkey("w")
            return "PPT/Keynote 白屏切换 (W)"
        if action == "zoom_in":
            for _ in range(self.zoom_steps):
                self.press_hotkey("cmd", "plus")
                time.sleep(0.015)
            return f"放大 (Cmd+'+' ×{self.zoom_steps})"
        if action == "zoom_out":
            for _ in range(self.zoom_steps):
                self.press_hotkey("cmd", "minus")
                time.sleep(0.015)
            return f"缩小 (Cmd+'-' ×{self.zoom_steps})"
        if action == "zoom_reset":
            self.press_hotkey("cmd", "0")
            return "重置缩放 (Cmd+0)"
        if action == "media_play_pause":
            self.press_hotkey("space")
            return "播放/暂停 (Space)"
        if action == "volume_up":
            self._run_osascript(
                "set volume output volume ((output volume of (get volume settings)) + 6)"
            )
            return "音量 +"
        if action == "volume_down":
            self._run_osascript(
                "set volume output volume ((output volume of (get volume settings)) - 6)"
            )
            return "音量 -"
        if action == "volume_mute":
            self._run_osascript(
                "set volume output muted (not (output muted of (get volume settings)))"
            )
            return "静音切换"
        if action == "key":
            key = str(rule.get("key", ""))
            self.press_hotkey(key)
            return f"按键 ({key})"
        if action == "hotkey":
            keys = [str(k) for k in rule.get("keys", [])]
            self.press_hotkey(*keys)
            return f"组合键 ({'+'.join(keys)})"
        return f"未识别动作: {action}"


def create_executor(
    zoom_method: str = "ctrl_wheel",
    zoom_steps: int = 2,
    dry_run: bool = False,
    platform_name: str | None = None,
    presentation_app: str = "auto",
) -> ActionExecutor:
    """Create the appropriate OS action executor for the current (or requested) platform."""
    plat = platform_name or sys.platform
    if plat == "darwin":
        return MacActionExecutor(
            zoom_method=zoom_method,
            zoom_steps=zoom_steps,
            dry_run=dry_run,
            presentation_app=presentation_app,
        )
    return Win32ActionExecutor(
        zoom_method=zoom_method,
        zoom_steps=zoom_steps,
        dry_run=dry_run,
        presentation_app=presentation_app,
    )


DEFAULT_MAX_EVENT_AGE_SEC = 0.35


def http_base_from_ws(ws_url: str) -> str:
    """``ws://host:8000/ws/events`` -> ``http://host:8000``."""
    base = ws_url.split("/ws/", 1)[0]
    if base.startswith("wss://"):
        return "https://" + base[len("wss://"):]
    if base.startswith("ws://"):
        return "http://" + base[len("ws://"):]
    return base


def post_json(url: str, payload: dict[str, Any], timeout: float = 1.2) -> dict[str, Any] | None:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")
    except (urllib.error.URLError, OSError, ValueError):
        return None


def foreground_context() -> tuple[str | None, str | None]:
    """Read the foreground window only when --auto-profile is enabled."""
    if sys.platform == "darwin":
        script = """
        tell application "System Events"
            set frontApp to first application process whose frontmost is true
            set frontTitle to ""
            try
                set frontTitle to name of front window of frontApp
            end try
            return (name of frontApp) & linefeed & frontTitle
        end tell
        """
        try:
            result = subprocess.run(
                ["osascript", "-e", script], capture_output=True, text=True,
                timeout=1.0, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None, None
        app, _, title = result.stdout.strip().partition("\n")
        return app[:160] or None, title[:240] or None
    if sys.platform != "win32":
        return None, None
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        kernel32.OpenProcess.restype = ctypes.c_void_p
        hwnd = ctypes.c_void_p(user32.GetForegroundWindow())
        if not hwnd:
            return None, None

        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)

        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        handle = ctypes.c_void_p(kernel32.OpenProcess(0x1000, False, pid.value))
        exe = None
        if handle:
            try:
                size = ctypes.c_ulong(1024)
                path_buf = ctypes.create_unicode_buffer(1024)
                if kernel32.QueryFullProcessImageNameW(handle, 0, path_buf, ctypes.byref(size)):
                    exe = path_buf.value.replace("/", "\\").rsplit("\\", 1)[-1]
            finally:
                kernel32.CloseHandle(handle)
        return exe, (buf.value[:240] or None)
    except (AttributeError, OSError, TypeError, ValueError):
        return None, None


def profile_blocks(profile: dict[str, Any], action: str) -> bool:
    """Local mirror of ``ProfileManager.allows_action`` (this script stays dependency-free)."""
    if not profile:
        return False
    if not profile.get("system_control", True):
        return True
    for pattern in profile.get("blocked_actions") or []:
        if pattern == "*" or fnmatch.fnmatchcase(action, str(pattern)):
            return True
    return False


def load_controller_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def match_rule(mappings: dict[str, Any], hand: str, gesture: str) -> dict[str, Any] | None:
    rule = mappings.get(gesture)
    if not isinstance(rule, dict):
        return None
    req_hand = str(rule.get("hand", "Any"))
    if req_hand != "Any" and req_hand != hand:
        return None
    return rule


def action_timings(
    event: dict[str, Any], actuation_ms: float, finished_ms: float
) -> dict[str, float]:
    """Use the triggering frame timestamp, not a sum of unrelated stage percentiles."""
    samples = {"actuation": actuation_ms}
    for key, stage, scale in (
        ("timestamp", "event_to_key", 1000),
        ("frame_ts_ms", "frame_to_key", 1),
    ):
        start = event.get(key)
        if isinstance(start, (int, float)):
            duration = finished_ms - start * scale
            if 0 <= duration <= 60000:
                samples[stage] = duration
    return samples


async def run_controller(
    config_path: Path,
    ws_url_override: str | None,
    dry_run_override: bool | None,
    app_override: str | None = None,
    auto_profile: bool = False,
) -> None:
    cfg = load_controller_config(config_path)
    ws_url = ws_url_override or str(cfg.get("ws_url", "ws://127.0.0.1:8000/ws/events"))
    dry_run = cfg.get("dry_run", False) if dry_run_override is None else dry_run_override
    presentation_app = app_override or str(cfg.get("presentation_app", "auto"))
    mappings: dict[str, Any] = cfg.get("mappings", {})
    max_event_age = float(cfg.get("max_event_age_sec", DEFAULT_MAX_EVENT_AGE_SEC))
    http_base = http_base_from_ws(ws_url)
    # Latest scenario profile pushed by the server (used to veto conflicting shortcuts locally)
    profile_state: dict[str, Any] = {}
    telemetry: dict[str, list[float]] = {"actuation": [], "event_to_key": [], "frame_to_key": []}

    executor = create_executor(
        zoom_method=str(cfg.get("zoom_method", "ctrl_wheel")),
        zoom_steps=int(cfg.get("zoom_steps", 2)),
        dry_run=bool(dry_run),
        presentation_app=presentation_app,
    )

    platform_label = {"darwin": "macOS (CoreGraphics)", "win32": "Windows (Win32 SendInput)"}.get(
        sys.platform, f"{sys.platform} (仅日志/无本地输入后端)"
    )

    print("============================================================")
    print("  Unified Gesture GCN - 电脑操控客户端 (API 解耦模式)")
    print(f"  运行平台 : {platform_label}")
    print(f"  放映软件 : {presentation_app} (auto 自动识别 PowerPoint / WPS / Keynote)")
    print(f"  订阅地址 : {ws_url}")
    print(f"  配置文件 : {config_path}")
    print(f"  运行模式 : {'[模拟测试 Dry-Run，不发送真实按键]' if dry_run else '[实时操控模式]'}")
    if (
        isinstance(executor, MacActionExecutor)
        and executor.accessibility_trusted is False
        and not dry_run
    ):
        print("  [警告] 尚未授予 macOS「辅助功能」权限，模拟按键可能无法生效！")
        print("         请前往：系统设置 -> 隐私与安全性 -> 辅助功能，勾选当前终端/IDE 后重启。")
    print("  已加载规则:")
    for g, r in mappings.items():
        print(f"    - {g:22s} ({r.get('hand', 'Any'):5s}) => {r.get('description', r.get('action'))}")
    print(f"  事件防抖 : 丢弃迟到 >{max_event_age * 1000:.0f} ms 的过期事件")
    print(f"  场景联动 : {'自动跟随前台应用（PPT / 科学实验 / 纯演示）' if auto_profile else '关闭'}")
    print("  按 Ctrl+C 退出。")
    print("============================================================")

    connect_kwargs: dict[str, Any] = {"ping_interval": 20, "ping_timeout": 20}
    # websockets >= 15 defaults to proxy=True (reads system proxy like Clash/v2ray),
    # which breaks local 127.0.0.1 WebSocket connections with "did not receive a valid HTTP response".
    try:
        import inspect

        if "proxy" in inspect.signature(websockets.connect).parameters:
            connect_kwargs["proxy"] = None
    except (TypeError, ValueError):
        connect_kwargs.setdefault("ping_interval", 20)

    async def telemetry_loop() -> None:
        """Report the foreground app and every actuation latency once per second."""
        while True:
            await asyncio.sleep(1.0)
            if auto_profile:
                proc, title = await asyncio.to_thread(foreground_context)
                if proc:
                    executor.note_foreground_process(proc, title)
                    resp = await asyncio.to_thread(
                        post_json,
                        f"{http_base}/api/profiles/context",
                        {"process": proc, "title": title, "auto": True},
                    )
                    if resp and resp.get("switched"):
                        print(f"[场景切换] 前台 {proc} -> {resp.get('active')}")
            if any(telemetry.values()):
                batch = {key: list(values) for key, values in telemetry.items()}
                for values in telemetry.values():
                    values.clear()
                for stage, samples in batch.items():
                    if samples:
                        await asyncio.to_thread(
                            post_json,
                            f"{http_base}/api/latency",
                            {"stage": stage, "samples": samples},
                        )

    monitor = asyncio.create_task(telemetry_loop())
    try:
        while True:
            try:
                async with websockets.connect(ws_url, **connect_kwargs) as ws:
                    print(f"[已连接] 正在监听手势事件流 {ws_url} ...")
                    async for raw in ws:
                        msg = json.loads(raw)
                        if not isinstance(msg, dict):
                            continue
                        ev_type = msg.get("event")
                        if ev_type == "connected":
                            profile_state.clear()
                            profile_state.update(msg.get("profile") or {})
                            labels = msg.get("labels", [])
                            print(f"[握手成功] 当前模型已训练类别 ({len(labels)}): {', '.join(labels)}")
                            continue
                        if ev_type == "config_updated":
                            c = msg.get("config", {})
                            print(
                                f"[配置同步] enabled={c.get('enabled')} "
                                f"require_left_lock={c.get('require_left_lock')} "
                                f"cooldown={c.get('cooldown_sec')}s"
                            )
                            continue
                        if ev_type == "profile_changed":
                            active = msg.get("active_profile") or {}
                            if active:
                                profile_state.clear()
                                profile_state.update(active)
                                print(
                                    f"[场景同步] 当前场景: "
                                    f"{active.get('name', msg.get('active'))}"
                                )
                            continue
                        if ev_type != "gesture_triggered":
                            continue

                        hand = str(msg.get("hand", "Right"))
                        gesture = str(msg.get("gesture", ""))
                        conf = float(msg.get("confidence", 0.0))
                        evt_ts = msg.get("timestamp")
                        now = time.time()
                        # A backlogged socket must never replay a burst of stale key presses
                        if isinstance(evt_ts, (int, float)) and now - float(evt_ts) > max_event_age:
                            print(
                                f"[丢弃过期事件] {gesture} 迟到 "
                                f"{((now - float(evt_ts)) * 1000):.0f} ms"
                            )
                            continue

                        # Support hot-bound custom gesture PC actions pushed directly from the server
                        inline_rule = msg.get("pc_action")
                        rule: dict[str, Any] | None = None
                        if isinstance(inline_rule, dict) and inline_rule.get("action"):
                            req_hand = str(inline_rule.get("hand", "Any"))
                            if req_hand == "Any" or req_hand == hand:
                                rule = inline_rule
                        if rule is None:
                            rule = match_rule(mappings, hand, gesture)
                        if rule is None:
                            print(f"[忽略] {hand} · {gesture} ({conf * 100:.0f}%) — 未配置映射动作")
                            continue

                        action = str(rule.get("action", ""))
                        if profile_blocks(profile_state, action):
                            label = (
                                profile_state.get("name")
                                or profile_state.get("id")
                                or "当前场景"
                            )
                            print(f"[场景屏蔽] {gesture} -> {action} 已被「{label}」屏蔽")
                            continue

                        t0 = time.perf_counter()
                        action_desc = await asyncio.to_thread(executor.execute, rule)
                        actuation_ms = (time.perf_counter() - t0) * 1000.0
                        if (not dry_run and sys.platform in ("win32", "darwin")
                                and getattr(executor, "accessibility_trusted", None) is not False):
                            samples = action_timings(msg, actuation_ms, time.time() * 1000)
                            for stage, duration in samples.items():
                                telemetry[stage].append(duration)
                        prefix = "[模拟执行]" if dry_run else "[已执行]"
                        print(
                            f"{prefix} {hand} · {gesture} ({conf * 100:.0f}%) => {action_desc} "
                            f"[{actuation_ms:.0f} ms]"
                        )
            except (OSError, websockets.WebSocketException) as exc:
                print(f"[连接断开] {exc}，2 秒后自动重连...")
                await asyncio.sleep(2.0)
    finally:
        monitor.cancel()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decoupled Windows/macOS PC Controller via Gesture Event API."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "pc_control.yaml",
        help="Path to pc_control.yaml",
    )
    parser.add_argument("--ws-url", type=str, default=None, help="Override WebSocket event URL.")
    parser.add_argument(
        "--app",
        choices=("auto", "powerpoint", "wps", "keynote"),
        default=None,
        help="Presentation software shortcut profile (default: auto-detect foreground app).",
    )
    parser.add_argument(
        "--auto-profile",
        action="store_true",
        help="Report the foreground app once per second so the server can switch scenarios "
        "(PPT / 科学实验 / 纯演示) and mute conflicting shortcuts automatically.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only log matched actions without sending real keyboard/mouse inputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(
            run_controller(
                config_path=args.config,
                ws_url_override=args.ws_url,
                dry_run_override=True if args.dry_run else None,
                app_override=args.app,
                auto_profile=bool(args.auto_profile),
            )
        )
    except KeyboardInterrupt:
        print("\n已停止电脑操控客户端。")


if __name__ == "__main__":
    main()
