"""Real-time inference, sliding window buffering, and custom gesture recording.

Sub-modules are imported lazily (PEP 562) so that lightweight consumers such as the
event engine, the continuous pointer stream or the scenario-profile manager can be
imported without pulling in PyTorch. ``from gesture_gcn.inference import
GestureRecognizer`` keeps working exactly as before.
"""

from __future__ import annotations

from typing import Any

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "DEFAULT_GESTURE_ACTION_MAP": ("gesture_gcn.inference.actions", "DEFAULT_GESTURE_ACTION_MAP"),
    "SEMANTIC_ACTIONS": ("gesture_gcn.inference.actions", "SEMANTIC_ACTIONS"),
    "build_action_event": ("gesture_gcn.inference.actions", "build_action_event"),
    "get_actions_schema": ("gesture_gcn.inference.actions", "get_actions_schema"),
    "translate_gesture_event": ("gesture_gcn.inference.actions", "translate_gesture_event"),
    "SlidingWindowBuffer": ("gesture_gcn.inference.buffer", "SlidingWindowBuffer"),
    "GestureRecognizer": ("gesture_gcn.inference.recognizer", "GestureRecognizer"),
    "PredictionResult": ("gesture_gcn.inference.recognizer", "PredictionResult"),
    "CustomGestureStore": ("gesture_gcn.inference.recorder", "CustomGestureStore"),
    "LatencyMonitor": ("gesture_gcn.inference.latency", "LatencyMonitor"),
    "PointerStreamHub": ("gesture_gcn.inference.pointer", "PointerStreamHub"),
    "ProfileManager": ("gesture_gcn.inference.profiles", "ProfileManager"),
}

__all__ = [
    "DEFAULT_GESTURE_ACTION_MAP",
    "SEMANTIC_ACTIONS",
    "CustomGestureStore",
    "GestureRecognizer",
    "LatencyMonitor",
    "PointerStreamHub",
    "PredictionResult",
    "ProfileManager",
    "SlidingWindowBuffer",
    "build_action_event",
    "get_actions_schema",
    "translate_gesture_event",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(list(globals()) + __all__)
