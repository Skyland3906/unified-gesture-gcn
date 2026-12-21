"""Semantic interaction action abstraction layer decoupled from concrete gesture labels.

Translates low-level gesture recognition events (e.g. ``dynamic_swipe_right``,
``combo_two_hand_zoom_in``) into high-level, scene-agnostic semantic actions
(e.g. ``navigate``, ``adjust``, ``zoom``, ``fine_tune``, ``toggle_play``, ``toggle_info``, ``reset``)
so any HTML app, classroom model, or third-party client can bind to clean interaction
APIs without hardcoding model gesture labels.
"""

from __future__ import annotations

import time
from typing import Any

# Canonical gesture label -> concise Chinese display name
GESTURE_ZH_NAMES: dict[str, str] = {
    "static_idle": "无动作",
    "static_open_palm": "张开手掌",
    "static_fist": "握拳",
    "static_ok_pinch": "OK 捏合",
    "static_peace": "剪刀手",
    "static_thumb_up": "大拇指向上",
    "static_thumb_down": "大拇指向下",
    "dynamic_swipe_right": "向右划",
    "dynamic_swipe_left": "向左划",
    "dynamic_swipe_up": "向上划",
    "dynamic_swipe_down": "向下划",
    "dynamic_push": "前推",
    "dynamic_pull": "后拉",
    "dynamic_grab_close": "抓握",
    "combo_two_hand_zoom_in": "双手拉开",
    "combo_two_hand_zoom_out": "双手合拢",
    "combo_two_hand_fist_palm": "双手握拳→张掌",
    "combo_two_hand_peace": "双手剪刀手",
    "combo_two_hand_ok": "双手 OK",
}

# Public schema describing all supported semantic interaction actions
SEMANTIC_ACTIONS: list[dict[str, Any]] = [
    {
        "action": "navigate",
        "zh": "切换 / 浏览",
        "params": {"dir": "+1 (下一个) | -1 (上一个)"},
        "default_gestures": ["dynamic_swipe_right", "dynamic_swipe_left"],
        "description": "横向切换目标对象、关卡或演示视角",
    },
    {
        "action": "adjust",
        "zh": "调节参数",
        "params": {"delta": "+1 (增大/升温/加速) | -1 (减小/降温/减速)"},
        "default_gestures": ["dynamic_swipe_up", "dynamic_swipe_down"],
        "description": "纵向连续增减数值参数（温度、时间流速、电压等）",
    },
    {
        "action": "zoom",
        "zh": "连续缩放",
        "params": {"delta": "+1 (放大) | -1 (缩小)"},
        "default_gestures": [
            "combo_two_hand_zoom_in",
            "combo_two_hand_zoom_out",
        ],
        "description": "双手拉开/合拢放大观察细节或缩小回到全局视图",
    },
    {
        "action": "fine_tune",
        "zh": "精细调节",
        "params": {"delta": "+1 (大拇指向上 👍) | -1 (大拇指向下 👎)"},
        "default_gestures": ["static_thumb_up", "static_thumb_down"],
        "description": "竖大拇指向上/向下精细调节（支持按住连续微调）：观察视角、时间流速、光屏或细准焦螺旋，与普通缩放解绑",
    },
    {
        "action": "toggle_play",
        "zh": "暂停 / 继续",
        "params": {"state": "pause | play | toggle"},
        "default_gestures": ["static_fist", "static_open_palm", "dynamic_grab_close"],
        "description": "暂停或恢复动态模拟与动画播放",
    },
    {
        "action": "toggle_info",
        "zh": "原理标注开关",
        "params": {},
        "default_gestures": ["static_peace"],
        "description": "显示或隐藏科学原理标注、辅助线与知识卡片",
    },
    {
        "action": "confirm",
        "zh": "确认 / 记录",
        "params": {},
        "default_gestures": ["static_ok_pinch"],
        "description": "案例内正向确认：记录实验点、标记观察状态或切换标本，不再跳转其他实验",
    },
    {
        "action": "toggle_view",
        "zh": "视角 / 特写切换",
        "params": {},
        "default_gestures": ["combo_two_hand_peace"],
        "description": "切换主视图与特写视图（如显微镜的整机双联视角与目镜大视野特写）",
    },
    {
        "action": "toggle_hand_direct",
        "zh": "自由跟手开关",
        "params": {},
        "default_gestures": ["combo_two_hand_ok"],
        "description": "开启或关闭本地离线 MediaPipe 自由跟手直驱模式",
    },
    {
        "action": "reset",
        "zh": "一键复位",
        "params": {},
        "default_gestures": ["combo_two_hand_fist_palm"],
        "description": "将当前实验视角与参数恢复至初始默认状态",
    },
]

# Default mapping: raw gesture label -> (semantic_action, default_params)
DEFAULT_GESTURE_ACTION_MAP: dict[str, dict[str, Any]] = {
    "dynamic_swipe_right": {"action": "navigate", "params": {"dir": 1}},
    "dynamic_swipe_left": {"action": "navigate", "params": {"dir": -1}},
    "dynamic_swipe_up": {"action": "adjust", "params": {"delta": 1}},
    "dynamic_swipe_down": {"action": "adjust", "params": {"delta": -1}},
    "combo_two_hand_zoom_in": {"action": "zoom", "params": {"delta": 1}},
    "combo_two_hand_zoom_out": {"action": "zoom", "params": {"delta": -1}},
    "static_thumb_up": {"action": "fine_tune", "params": {"delta": 1}},
    "static_thumb_down": {"action": "fine_tune", "params": {"delta": -1}},
    "static_fist": {"action": "toggle_play", "params": {"state": "pause"}},
    "static_open_palm": {"action": "toggle_play", "params": {"state": "play"}},
    "dynamic_grab_close": {"action": "toggle_play", "params": {"state": "toggle"}},
    "static_peace": {"action": "toggle_info", "params": {}},
    "static_ok_pinch": {"action": "confirm", "params": {}},
    "combo_two_hand_peace": {"action": "toggle_view", "params": {}},
    "combo_two_hand_ok": {"action": "toggle_hand_direct", "params": {}},
    "combo_two_hand_fist_palm": {"action": "reset", "params": {}},
}


def build_action_event(
    action: str,
    params: dict[str, Any] | None = None,
    *,
    source_gesture: str = "api_trigger",
    source_gesture_zh: str | None = None,
    hand: str = "System",
    confidence: float = 1.0,
    timestamp: float | None = None,
) -> dict[str, Any]:
    """Create a canonical ``action_triggered`` payload suitable for WebSocket broadcast."""
    zh = source_gesture_zh or GESTURE_ZH_NAMES.get(source_gesture, source_gesture)
    return {
        "event": "action_triggered",
        "action": action,
        "params": dict(params or {}),
        "source_gesture": source_gesture,
        "source_gesture_zh": zh,
        "hand": hand,
        "confidence": round(float(confidence), 4),
        "timestamp": round(time.time() if timestamp is None else float(timestamp), 3),
    }


def translate_gesture_event(
    evt: dict[str, Any],
    custom_map: dict[str, dict[str, Any]] | None = None,
    *,
    extra_map: dict[str, dict[str, Any]] | None = None,
    zh_names: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Translate a raw ``gesture_triggered`` event into a semantic ``action_triggered`` event.

    Returns ``None`` if the event is not a gesture trigger or has no mapped semantic action.
    """
    if evt.get("event") != "gesture_triggered":
        return None
    gesture = str(evt.get("gesture") or "")
    spec: dict[str, Any] | None = None
    if extra_map and gesture in extra_map:
        spec = extra_map[gesture]
    else:
        mapping = custom_map if custom_map is not None else DEFAULT_GESTURE_ACTION_MAP
        spec = mapping.get(gesture)
    if spec is None:
        return None
    zh = (zh_names or {}).get(gesture) or GESTURE_ZH_NAMES.get(gesture, gesture)
    return build_action_event(
        action=str(spec["action"]),
        params=dict(spec.get("params") or {}),
        source_gesture=gesture,
        source_gesture_zh=zh,
        hand=str(evt.get("hand") or "Any"),
        confidence=float(evt.get("confidence", 1.0)),
        timestamp=evt.get("timestamp"),
    )


def get_actions_schema() -> dict[str, Any]:
    """Return the REST API discovery payload for ``GET /api/actions``."""
    return {
        "protocol_version": "1.1",
        "ws_endpoint": "/ws/actions",
        "raw_ws_endpoint": "/ws/events",
        "actions": SEMANTIC_ACTIONS,
        "default_gesture_map": DEFAULT_GESTURE_ACTION_MAP,
    }
