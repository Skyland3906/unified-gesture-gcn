"""Real-time dual-hand state hub, concise function mapper, and overlay process manager."""

from __future__ import annotations

import atexit
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

OVERLAY_ZH_MAP: dict[str, str] = {
    "static_open_palm": "张掌",
    "static_fist": "握拳",
    "static_ok_pinch": "捏合",
    "static_peace": "剪刀手",
    "static_thumb_up": "拇指↑",
    "static_thumb_down": "拇指↓",
    "dynamic_swipe_right": "右划",
    "dynamic_swipe_left": "左划",
    "dynamic_swipe_up": "上划",
    "dynamic_swipe_down": "下划",
    "dynamic_push": "前推",
    "dynamic_pull": "后拉",
    "dynamic_grab_close": "抓握",
    "static_idle": "静止",
    "combo_two_hand_zoom_in": "双手拉开",
    "combo_two_hand_zoom_out": "双手合拢",
    "combo_two_hand_fist_palm": "握拳张掌",
    "combo_two_hand_peace": "双剪刀",
    "combo_two_hand_ok": "双手OK",
    "open": "张掌",
    "fist": "握拳",
    "swipe": "挥动",
    "grab": "抓握",
}

ACTION_SHORT_ZH_MAP: dict[str, str] = {
    "ppt_next": "下一页",
    "ppt_next_arrow": "下一页",
    "ppt_prev": "上一页",
    "ppt_prev_arrow": "上一页",
    "ppt_start": "放映",
    "ppt_current": "放映",
    "ppt_stop": "退出",
    "ppt_toggle_show": "放映",
    "zoom_in": "放大",
    "zoom_out": "缩小",
    "zoom_reset": "重置",
    "media_play_pause": "播放",
    "volume_up": "音量+",
    "volume_down": "音量-",
    "volume_mute": "静音",
    "toggle_view": "切视图",
    "toggle_hand_direct": "跟手",
}

GUARD_REASON_ZH_MAP: dict[str, str] = {
    "out_of_zone": "区域外",
    "recovering": "回手中",
    "warmup": "预热中",
    "classroom_locked": "待唤醒",
}

HAND_STALE_SEC = 0.42


class OverlayDisplayConfig(BaseModel):
    """User-selectable information layers shown on the circular floating orb."""

    show_function: bool = True
    show_gesture: bool = True
    show_liquid: bool = True
    show_accuracy_text: bool = True
    show_hand_title: bool = True


def gesture_display_zh(label: str) -> str:
    """Return a concise 2-4 character Chinese gesture category name."""
    if not label:
        return "未检测"
    mapped = OVERLAY_ZH_MAP.get(label)
    if mapped is not None:
        return mapped
    return label[:5]


def _idle_hand_dict() -> dict[str, Any]:
    return {
        "detected": False,
        "label": "",
        "zh": "未检测",
        "func_zh": "--",
        "confidence": 0.0,
        "motion_energy": 0.0,
        "is_dynamic": False,
        "triggered": False,
    }


class OverlayStateHub:
    """Maintains latest continuous Left/Right hand recognition state & display settings."""

    def __init__(
        self,
        control_enabled: bool = True,
        pc_control_path: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._control_enabled = bool(control_enabled)
        self._display = OverlayDisplayConfig()
        self._pc_control_path = pc_control_path
        self._mappings_mtime: float = -1.0
        self._mappings: dict[str, dict[str, Any]] = {}
        self._custom_zh_map: dict[str, str] = {}
        self._custom_func_map: dict[str, str] = {}
        self._hands: dict[str, dict[str, Any]] = {
            "Left": _idle_hand_dict(),
            "Right": _idle_hand_dict(),
        }
        self._last_seen_ts: dict[str, float] = {"Left": 0.0, "Right": 0.0}
        self._two_hand: dict[str, Any] = {
            "active": False,
            "gesture": "",
            "zh": "",
            "func_zh": "",
        }

    def _get_mappings(self) -> dict[str, dict[str, Any]]:
        path = self._pc_control_path
        if path is None or not path.exists():
            return self._mappings
        try:
            mtime = path.stat().st_mtime
            if mtime != self._mappings_mtime:
                with path.open("r", encoding="utf-8") as fh:
                    raw = yaml.safe_load(fh) or {}
                loaded = raw.get("mappings")
                if isinstance(loaded, dict):
                    self._mappings = {
                        str(k): v for k, v in loaded.items() if isinstance(v, dict)
                    }
                self._mappings_mtime = mtime
        except OSError:
            return self._mappings
        return self._mappings

    def set_custom_metadata(
        self,
        zh_map: dict[str, str],
        func_map: dict[str, str],
    ) -> None:
        """Update display names and short function labels for user-enrolled custom gestures."""
        with self._lock:
            self._custom_zh_map = dict(zh_map)
            self._custom_func_map = dict(func_map)

    def _display_zh_unlocked(self, label: str) -> str:
        if label in self._custom_zh_map:
            return self._custom_zh_map[label][:5]
        return gesture_display_zh(label)

    def resolve_function_zh(
        self,
        hand: str,
        label: str,
        require_left_lock: bool = False,
        lock_gesture: str = "static_open_palm",
        two_hand_zoom: dict[str, Any] | None = None,
    ) -> str:
        """Resolve concise 2-3 char Chinese function name for a recognized gesture."""
        if not label:
            return "--"
        if label in ("static_idle", "idle", "none", "无动作"):
            return "待机"

        if two_hand_zoom:
            if two_hand_zoom.get("active"):
                last_g = str(two_hand_zoom.get("last_gesture", ""))
                if last_g in ACTION_SHORT_ZH_MAP:
                    return ACTION_SHORT_ZH_MAP[last_g]
                mapped_rule = self._get_mappings().get(last_g)
                if mapped_rule:
                    act = str(mapped_rule.get("action", ""))
                    if act in ACTION_SHORT_ZH_MAP:
                        return ACTION_SHORT_ZH_MAP[act]
                return "缩放"
            if two_hand_zoom.get("clutched") and label == "static_fist":
                return "离合"

        if require_left_lock and hand == "Left":
            return "解锁" if label == lock_gesture else "锁定"

        custom_func = self._custom_func_map.get(label)
        if custom_func:
            return custom_func

        rule = self._get_mappings().get(label)
        if rule is not None:
            req_hand = str(rule.get("hand", "Any"))
            if req_hand in ("Any", hand):
                act = str(rule.get("action", "")).strip()
                if act in ACTION_SHORT_ZH_MAP:
                    return ACTION_SHORT_ZH_MAP[act]
                if act == "key":
                    k = str(rule.get("key", "")).upper()
                    return f"键{k[:3]}" if k else "按键"
                if act == "hotkey":
                    return "快捷键"

        if label == "static_thumb_up":
            return "微调+"
        if label == "static_thumb_down":
            return "微调-"

        return "待命"

    def get_display_config(self) -> OverlayDisplayConfig:
        with self._lock:
            return self._display.model_copy()

    def set_display_config(self, cfg: OverlayDisplayConfig) -> dict[str, Any]:
        with self._lock:
            self._display = cfg.model_copy()
            return self._snapshot_unlocked()

    def toggle_display_field(self, field: str) -> dict[str, Any]:
        with self._lock:
            if field in OverlayDisplayConfig.model_fields:
                cur = getattr(self._display, field)
                setattr(self._display, field, not cur)
            return self._snapshot_unlocked()

    def set_control_enabled(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self._control_enabled = bool(enabled)
            return self._snapshot_unlocked()

    def reset(self, hand: str | None = None) -> dict[str, Any]:
        with self._lock:
            targets = ("Left", "Right") if hand is None else (hand,)
            for name in targets:
                if name in self._hands:
                    self._hands[name] = _idle_hand_dict()
                    self._last_seen_ts[name] = 0.0
            self._two_hand = {"active": False, "gesture": "", "zh": "", "func_zh": ""}
            return self._snapshot_unlocked()

    def update_frame(
        self,
        results_by_hand: dict[str, dict[str, Any]],
        control_enabled: bool,
        require_left_lock: bool = False,
        lock_gesture: str = "static_open_palm",
        two_hand_zoom: dict[str, Any] | None = None,
        two_hand_event: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._control_enabled = bool(control_enabled)
            for side in ("Left", "Right"):
                if side in results_by_hand:
                    r = results_by_hand[side]
                    lbl = str(r.get("label", ""))
                    guard_status = str(r.get("guard_status", ""))
                    func_zh = self.resolve_function_zh(
                        hand=side,
                        label=lbl,
                        require_left_lock=require_left_lock,
                        lock_gesture=lock_gesture,
                        two_hand_zoom=two_hand_zoom,
                    )
                    if guard_status in GUARD_REASON_ZH_MAP and r.get("triggered_event") is None:
                        func_zh = GUARD_REASON_ZH_MAP[guard_status]
                    self._hands[side] = {
                        "detected": True,
                        "label": lbl,
                        "zh": self._display_zh_unlocked(lbl),
                        "func_zh": func_zh,
                        "guard_status": guard_status,
                        "confidence": round(float(r.get("confidence", 0.0)), 4),
                        "motion_energy": round(float(r.get("motion_energy", 0.0)), 4),
                        "is_dynamic": bool(r.get("is_dynamic", False)),
                        "triggered": r.get("triggered_event") is not None,
                    }
                    self._last_seen_ts[side] = ts
                elif (ts - self._last_seen_ts[side]) > HAND_STALE_SEC:
                    self._hands[side] = _idle_hand_dict()

            if two_hand_event is not None:
                g = str(two_hand_event.get("gesture", ""))
                zh = gesture_display_zh(g)
                func_zh = self.resolve_function_zh("Both", g)
                if func_zh == "待命":
                    func_zh = {
                        "combo_two_hand_zoom_in": "放大",
                        "combo_two_hand_zoom_out": "缩小",
                        "combo_two_hand_fist_palm": "重置",
                        "combo_two_hand_peace": "切视图",
                        "combo_two_hand_ok": "跟手",
                    }.get(g, zh)
                conf = round(float(two_hand_event.get("confidence", 0.95)), 4)
                self._two_hand = {
                    "active": True,
                    "gesture": g,
                    "zh": zh,
                    "func_zh": func_zh,
                }
                for side in ("Left", "Right"):
                    self._hands[side]["func_zh"] = func_zh
                    self._hands[side]["zh"] = zh
                    self._hands[side]["confidence"] = max(self._hands[side]["confidence"], conf)
                    self._hands[side]["triggered"] = True
            elif two_hand_zoom and two_hand_zoom.get("active"):
                last_g = str(two_hand_zoom.get("last_gesture", ""))
                zh = gesture_display_zh(last_g) if last_g else "双手张掌"
                func_zh = (
                    {
                        "combo_two_hand_zoom_in": "放大",
                        "combo_two_hand_zoom_out": "缩小",
                        "combo_two_hand_fist_palm": "重置",
                    }.get(last_g, "缩放")
                )
                self._two_hand = {
                    "active": True,
                    "gesture": last_g or "two_hand_zoom",
                    "zh": zh,
                    "func_zh": func_zh,
                }
            else:
                self._two_hand = {"active": False, "gesture": "", "zh": "", "func_zh": ""}

            return self._snapshot_unlocked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> dict[str, Any]:
        return {
            "event": "overlay_state",
            "control_enabled": self._control_enabled,
            "display": self._display.model_dump(),
            "Left": dict(self._hands["Left"]),
            "Right": dict(self._hands["Right"]),
            "two_hand": dict(self._two_hand),
        }


class OverlayProcessManager:
    """Spawns and stops the local desktop circular floating overlay window."""

    def __init__(self, project_root: Path) -> None:
        self._project_root = project_root
        self._script_path = project_root / "scripts" / "gesture_overlay.py"
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        atexit.register(self.stop)

    def is_running(self) -> bool:
        with self._lock:
            if self._proc is None:
                return False
            if self._proc.poll() is not None:
                self._proc = None
                return False
            return True

    def start(self, ws_url: str) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {"running": True, "pid": self._proc.pid, "ws_url": ws_url}
            if not self._script_path.exists():
                raise FileNotFoundError(f"未找到悬浮窗脚本: {self._script_path}")

            cmd = [sys.executable, str(self._script_path), "--ws-url", ws_url]
            popen_kwargs: dict[str, Any] = {
                "cwd": str(self._project_root),
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if sys.platform == "win32":
                creation_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                popen_kwargs["creationflags"] = creation_no_window

            self._proc = subprocess.Popen(cmd, **popen_kwargs)
            return {"running": True, "pid": self._proc.pid, "ws_url": ws_url}

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is None or proc.poll() is not None:
                return {"running": False, "pid": None}
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            except OSError:
                return {"running": False, "pid": None}
            return {"running": False, "pid": None}

    def toggle(self, ws_url: str) -> dict[str, Any]:
        if self.is_running():
            return self.stop()
        return self.start(ws_url)
