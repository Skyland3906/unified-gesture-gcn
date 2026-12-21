"""Persistent registry for user-enrolled custom gestures and dual-target action bindings.

Each custom gesture stores:
- Identity & recognition metadata (``id``, ``name``, ``kind``, ``enabled``, ``threshold``)
- Optional Science Lab / Teaching Hub semantic action binding (``/ws/actions``)
- Optional PC / PPT controller action binding (``/ws/events`` -> ``pc_controller.py``)

Built-in 11 preset gestures are always protected and never overwritten.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

BUILTIN_GESTURE_IDS: frozenset[str] = frozenset(
    {
        "static_open_palm",
        "static_fist",
        "static_ok_pinch",
        "static_peace",
        "dynamic_swipe_right",
        "dynamic_swipe_left",
        "dynamic_swipe_up",
        "dynamic_swipe_down",
        "dynamic_push",
        "dynamic_pull",
        "dynamic_grab_close",
        "static_idle",
    }
)

# Available PC / PPT actions selectable in the enrollment UI
PC_ACTION_PRESETS: list[dict[str, Any]] = [
    {"action": "", "zh": "不绑定电脑/PPT 动作", "short_zh": ""},
    {"action": "ppt_next", "zh": "PPT 下一页 (PageDown)", "short_zh": "下一页"},
    {"action": "ppt_prev", "zh": "PPT 上一页 (PageUp)", "short_zh": "上一页"},
    {"action": "ppt_next_arrow", "zh": "PPT 下一页 (→ 方向键)", "short_zh": "下一页"},
    {"action": "ppt_prev_arrow", "zh": "PPT 上一页 (← 方向键)", "short_zh": "上一页"},
    {"action": "ppt_toggle_show", "zh": "开始 / 退出全屏放映", "short_zh": "放映"},
    {"action": "zoom_in", "zh": "放大页面 (Cmd/Ctrl +)", "short_zh": "放大"},
    {"action": "zoom_out", "zh": "缩小页面 (Cmd/Ctrl -)", "short_zh": "缩小"},
    {"action": "zoom_reset", "zh": "重置缩放 (Cmd/Ctrl 0)", "short_zh": "重置"},
    {"action": "media_play_pause", "zh": "媒体 播放 / 暂停", "short_zh": "播放"},
    {"action": "volume_up", "zh": "音量增大", "short_zh": "音量+"},
    {"action": "volume_down", "zh": "音量减小", "short_zh": "音量-"},
    {"action": "volume_mute", "zh": "一键静音", "short_zh": "静音"},
    {"action": "hotkey", "zh": "自定义快捷键组合 (如 cmd+c)", "short_zh": "快捷键"},
]

# Available Science Lab / Cases Hub semantic action presets selectable in the enrollment UI
SEMANTIC_ACTION_PRESETS: list[dict[str, Any]] = [
    {"id": "", "zh": "不绑定科学实验动作", "short_zh": "", "action": "", "params": {}},
    {
        "id": "navigate_next",
        "zh": "切换下一个对象 / 视角",
        "short_zh": "下一个",
        "action": "navigate",
        "params": {"dir": 1},
    },
    {
        "id": "navigate_prev",
        "zh": "切换上一个对象 / 视角",
        "short_zh": "上一个",
        "action": "navigate",
        "params": {"dir": -1},
    },
    {
        "id": "adjust_up",
        "zh": "增大参数 (升温 / 加速 / 增压)",
        "short_zh": "增大",
        "action": "adjust",
        "params": {"delta": 1},
    },
    {
        "id": "adjust_down",
        "zh": "减小参数 (降温 / 减速 / 减压)",
        "short_zh": "减小",
        "action": "adjust",
        "params": {"delta": -1},
    },
    {
        "id": "zoom_in",
        "zh": "放大细节 / 微观视角",
        "short_zh": "放大",
        "action": "zoom",
        "params": {"delta": 1},
    },
    {
        "id": "zoom_out",
        "zh": "缩小视角 / 全局视图",
        "short_zh": "缩小",
        "action": "zoom",
        "params": {"delta": -1},
    },
    {
        "id": "fine_tune_push",
        "zh": "精细调节 + (默认：大拇指向上 👍 · 视角 / 流速 / 焦距)",
        "short_zh": "微调+",
        "action": "fine_tune",
        "params": {"delta": 1},
    },
    {
        "id": "fine_tune_pull",
        "zh": "精细调节 - (默认：大拇指向下 👎 · 视角 / 流速 / 焦距)",
        "short_zh": "微调-",
        "action": "fine_tune",
        "params": {"delta": -1},
    },
    {
        "id": "toggle_play",
        "zh": "暂停 / 继续动画模拟",
        "short_zh": "启停",
        "action": "toggle_play",
        "params": {"state": "toggle"},
    },
    {
        "id": "toggle_info",
        "zh": "开关科学原理标注卡片",
        "short_zh": "标注",
        "action": "toggle_info",
        "params": {},
    },
    {
        "id": "confirm",
        "zh": "确认 / 记录实验观察点",
        "short_zh": "确认",
        "action": "confirm",
        "params": {},
    },
    {
        "id": "reset",
        "zh": "一键复位实验状态",
        "short_zh": "复位",
        "action": "reset",
        "params": {},
    },
]

_PC_SHORT_ZH: dict[str, str] = {
    item["action"]: item["short_zh"] for item in PC_ACTION_PRESETS if item["action"]
}
_SEMANTIC_SHORT_ZH: dict[str, str] = {
    "navigate": "切换",
    "adjust": "调参",
    "zoom": "缩放",
    "fine_tune": "微调",
    "toggle_play": "启停",
    "toggle_info": "标注",
    "confirm": "确认",
    "reset": "复位",
}


class SemanticActionBinding(BaseModel):
    action: str = Field(..., min_length=1, max_length=48)
    params: dict[str, Any] = Field(default_factory=dict)


class PcActionBinding(BaseModel):
    action: str = Field(..., min_length=1, max_length=48)
    hand: str = Field(default="Any", pattern="^(Any|Left|Right)$")
    keys: list[str] | None = None
    key: str | None = None
    description: str | None = None


class CustomGestureEntry(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=32)
    kind: str = Field(default="static", pattern="^(static|dynamic)$")
    enabled: bool = True
    mirror_hands: bool = True
    threshold: float = Field(default=0.78, ge=0.55, le=0.96)
    semantic_action: SemanticActionBinding | None = None
    pc_action: PcActionBinding | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)


def make_custom_gesture_id(name: str, existing_ids: set[str] | None = None) -> str:
    """Create a clean, URL-safe, collision-free custom gesture ID prefixed with ``custom_``."""
    clean = name.strip()
    ascii_slug = re.sub(r"[^a-zA-Z0-9]+", "_", clean).strip("_").lower()
    digest = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:6]
    base = f"custom_{ascii_slug[:20]}_{digest}" if ascii_slug else f"custom_{digest}"
    existing = existing_ids or set()
    candidate = base
    suffix = 2
    while candidate in existing or candidate in BUILTIN_GESTURE_IDS:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


class CustomGestureRegistry:
    """JSON-backed registry for user-enrolled custom gestures and their action bindings."""

    def __init__(self, registry_path: str | Path) -> None:
        self.path = Path(registry_path)
        self._entries: dict[str, CustomGestureEntry] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("gestures", []) if isinstance(raw, dict) else []
            for item in items:
                entry = CustomGestureEntry.model_validate(item)
                if entry.id not in BUILTIN_GESTURE_IDS:
                    self._entries[entry.id] = entry
        except (OSError, ValueError, json.JSONDecodeError):
            self._entries = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "gestures": [e.model_dump() for e in self.list_all()],
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def list_all(self) -> list[CustomGestureEntry]:
        return sorted(self._entries.values(), key=lambda e: e.created_at)

    def get(self, gesture_id: str) -> CustomGestureEntry | None:
        return self._entries.get(gesture_id)

    def create(
        self,
        *,
        name: str,
        kind: str = "static",
        threshold: float = 0.78,
        enabled: bool = True,
        mirror_hands: bool | None = None,
        semantic_action: SemanticActionBinding | None = None,
        pc_action: PcActionBinding | None = None,
        gesture_id: str | None = None,
    ) -> CustomGestureEntry:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("手势名称不能为空。")
        gid = (
            gesture_id.strip()
            if gesture_id and gesture_id.strip()
            else make_custom_gesture_id(clean_name, set(self._entries.keys()))
        )
        if gid in BUILTIN_GESTURE_IDS:
            raise ValueError(f"'{gid}' 为内置保留手势 ID，不可覆盖。")
        if gid in self._entries:
            raise ValueError(f"手势 ID '{gid}' 已存在。")
        now = time.time()
        effective_mirror = (kind == "static") if mirror_hands is None else bool(mirror_hands)
        entry = CustomGestureEntry(
            id=gid,
            name=clean_name,
            kind=kind,
            enabled=enabled,
            mirror_hands=effective_mirror,
            threshold=threshold,
            semantic_action=semantic_action,
            pc_action=pc_action,
            created_at=now,
            updated_at=now,
        )
        self._entries[gid] = entry
        self._save()
        return entry

    def update(self, gesture_id: str, **updates: Any) -> CustomGestureEntry:
        entry = self._entries.get(gesture_id)
        if entry is None:
            raise KeyError(f"自定义手势 '{gesture_id}' 不存在。")
        data = entry.model_dump()
        for key in ("name", "kind", "enabled", "mirror_hands", "threshold", "semantic_action", "pc_action"):
            if key in updates:
                val = updates[key]
                if key == "name" and isinstance(val, str):
                    val = val.strip()
                    if not val:
                        raise ValueError("手势名称不能为空。")
                data[key] = val
        data["updated_at"] = time.time()
        updated = CustomGestureEntry.model_validate(data)
        self._entries[gesture_id] = updated
        self._save()
        return updated

    def delete(self, gesture_id: str) -> bool:
        if gesture_id in self._entries:
            del self._entries[gesture_id]
            self._save()
            return True
        return False

    def zh_name_map(self) -> dict[str, str]:
        return {e.id: e.name for e in self._entries.values()}

    def kind_map(self) -> dict[str, str]:
        return {e.id: e.kind for e in self._entries.values()}

    def mirror_label_names(self) -> set[str]:
        return {e.id for e in self._entries.values() if e.enabled and e.mirror_hands}

    def semantic_action_map(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for e in self._entries.values():
            if e.enabled and e.semantic_action is not None:
                out[e.id] = {
                    "action": e.semantic_action.action,
                    "params": dict(e.semantic_action.params),
                }
        return out

    def pc_action_map(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for e in self._entries.values():
            if e.enabled and e.pc_action is not None:
                rule: dict[str, Any] = {
                    "action": e.pc_action.action,
                    "hand": e.pc_action.hand,
                    "description": e.pc_action.description or f"{e.name} -> {e.pc_action.action}",
                }
                if e.pc_action.keys:
                    rule["keys"] = list(e.pc_action.keys)
                if e.pc_action.key:
                    rule["key"] = e.pc_action.key
                out[e.id] = rule
        return out

    def func_short_zh(self, gesture_id: str) -> str | None:
        entry = self._entries.get(gesture_id)
        if entry is None:
            return None
        if entry.pc_action is not None:
            short = _PC_SHORT_ZH.get(entry.pc_action.action)
            if short:
                return short
        if entry.semantic_action is not None:
            short = _SEMANTIC_SHORT_ZH.get(entry.semantic_action.action)
            if short:
                return short
        return None
