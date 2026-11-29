"""Gesture catalog, debounced event trigger engine, and async WebSocket event broadcaster."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket
from pydantic import BaseModel, Field

from gesture_gcn.inference.recognizer import PredictionResult

# Canonical gesture catalog (internal label -> Chinese display metadata)
PRESET_GESTURES: list[dict[str, str]] = [
    {"id": "static_open_palm", "zh": "张开手掌", "kind": "static"},
    {"id": "static_fist", "zh": "握拳", "kind": "static"},
    {"id": "static_ok_pinch", "zh": "拇指食指捏合", "kind": "static"},
    {"id": "static_peace", "zh": "剪刀手", "kind": "static"},
    {"id": "dynamic_swipe_right", "zh": "向右划", "kind": "dynamic"},
    {"id": "dynamic_swipe_left", "zh": "向左划", "kind": "dynamic"},
    {"id": "dynamic_swipe_up", "zh": "向上划", "kind": "dynamic"},
    {"id": "dynamic_swipe_down", "zh": "向下划", "kind": "dynamic"},
    {"id": "dynamic_push", "zh": "前推", "kind": "dynamic"},
    {"id": "dynamic_pull", "zh": "后拉", "kind": "dynamic"},
    {"id": "dynamic_grab_close", "zh": "抓握", "kind": "dynamic"},
    {"id": "static_idle", "zh": "无动作", "kind": "static"},
]

IDLE_LABELS: frozenset[str] = frozenset({"static_idle", "idle", "none", "无动作"})

OPPOSITE_GESTURES: dict[str, str] = {
    "dynamic_swipe_right": "dynamic_swipe_left",
    "dynamic_swipe_left": "dynamic_swipe_right",
    "dynamic_swipe_up": "dynamic_swipe_down",
    "dynamic_swipe_down": "dynamic_swipe_up",
    "dynamic_push": "dynamic_pull",
    "dynamic_pull": "dynamic_push",
}


class ControlConfig(BaseModel):
    """Runtime configuration for gesture-to-event triggering (exposed via REST API)."""

    enabled: bool = True
    confidence_threshold: float = Field(default=0.72, ge=0.30, le=0.99)
    hold_frames: int = Field(default=3, ge=1, le=20)
    cooldown_sec: float = Field(default=0.55, ge=0.1, le=5.0)
    opposite_cooldown_sec: float = Field(default=1.25, ge=0.1, le=5.0)
    require_left_lock: bool = False
    lock_gesture: str = "static_open_palm"


@dataclass
class _HandTracker:
    streak_label: str = ""
    streak_count: int = 0
    last_trigger_ts: float = 0.0
    last_trigger_label: str = ""
    still_frames: int = 0
    latched_static_label: str = ""
    latest_label: str = ""
    latest_conf: float = 0.0
    latest_ts: float = 0.0
    combo_candidate: str = ""
    combo_candidate_frames: int = 0
    combo_history: list[tuple[str, float]] = field(default_factory=list)
    last_combo_ts: float = 0.0


# Two-hand continuous step zoom parameters (Plan A: spread apart -> zoom_in, pinch closer -> zoom_out)
TWO_HAND_OPEN_MIN: float = 1.20       # Both hands must be non-fist (fist open4 ~ 0.5-0.8, palm ~ 1.7)
TWO_HAND_ZOOM_STEP: float = 0.065     # Normalized 2D palm-center distance delta per zoom step
TWO_HAND_STEP_COOLDOWN: float = 0.16  # Min seconds between consecutive zoom steps (~6 steps/s cap)
TWO_HAND_GAP_RESET: float = 0.45      # Re-anchor if two-hand tracking was interrupted > 0.45s
TWO_HAND_EMA_ALPHA: float = 0.55      # Light EMA smoothing on 2D inter-palm distance


def _hand_open4_ratio(landmarks: list[list[float]]) -> float:
    """Average 2D fingertip-to-wrist distance normalized by wrist-to-middle-MCP palm scale."""
    wx, wy = float(landmarks[0][0]), float(landmarks[0][1])
    mx, my = float(landmarks[9][0]), float(landmarks[9][1])
    palm_scale = max(math.hypot(mx - wx, my - wy), 1e-3)
    return (
        sum(
            math.hypot(float(landmarks[tip][0]) - wx, float(landmarks[tip][1]) - wy) / palm_scale
            for tip in (8, 12, 16, 20)
        )
        / 4.0
    )


def _palm_center_2d(landmarks: list[list[float]]) -> tuple[float, float]:
    """Stable 2D palm center midpoint between wrist (0) and middle MCP (9)."""
    return (
        0.5 * (float(landmarks[0][0]) + float(landmarks[9][0])),
        0.5 * (float(landmarks[0][1]) + float(landmarks[9][1])),
    )


class GestureEventEngine:
    """Converts noisy per-frame predictions into clean, debounced gesture trigger events."""

    def __init__(self, config: ControlConfig | None = None) -> None:
        self.config = config or ControlConfig()
        self._trackers: dict[str, _HandTracker] = {}
        self._two_hand_anchor: float | None = None
        self._two_hand_smooth_dist: float | None = None
        self._two_hand_last_ts: float = 0.0
        self._two_hand_last_step_ts: float = 0.0
        self._two_hand_engage_frames: int = 0

    def update_config(self, new_cfg: ControlConfig) -> ControlConfig:
        self.config = new_cfg
        if not new_cfg.enabled or new_cfg.require_left_lock:
            self.reset_two_hand_zoom()
        return self.config

    def reset_two_hand_zoom(self) -> None:
        """Clear two-hand continuous zoom anchor & smoothing state."""
        self._two_hand_anchor = None
        self._two_hand_smooth_dist = None
        self._two_hand_last_ts = 0.0
        self._two_hand_engage_frames = 0

    def reset(self, hand: str | None = None) -> None:
        if hand is None:
            self._trackers.clear()
        else:
            self._trackers.pop(hand, None)
        self.reset_two_hand_zoom()

    def process_two_hand_zoom(
        self,
        left_landmarks: list[list[float]],
        right_landmarks: list[list[float]],
        left_pred: PredictionResult,
        right_pred: PredictionResult,
        now: float | None = None,
    ) -> tuple[bool, dict[str, Any] | None, dict[str, Any]]:
        """Process two-hand 2D palm distance for continuous step zoom.

        Returns:
            (suppress_single_hand, triggered_event, ui_state)
        """
        ts = time.time() if now is None else now
        if not self.config.enabled or self.config.require_left_lock:
            self.reset_two_hand_zoom()
            return False, None, {"active": False}

        if len(left_landmarks) < 21 or len(right_landmarks) < 21:
            self.reset_two_hand_zoom()
            return False, None, {"active": False}

        left_open = _hand_open4_ratio(left_landmarks)
        right_open = _hand_open4_ratio(right_landmarks)
        # Either hand clenched into a fist acts as a "clutch": disengages zoom & resets anchor
        # so the user can reposition hands without zooming in the opposite direction.
        if (
            left_open < TWO_HAND_OPEN_MIN
            or right_open < TWO_HAND_OPEN_MIN
            or left_pred.label == "static_fist"
            or right_pred.label == "static_fist"
        ):
            self.reset_two_hand_zoom()
            return False, None, {"active": False, "clutched": True}

        lx, ly = _palm_center_2d(left_landmarks)
        rx, ry = _palm_center_2d(right_landmarks)
        raw_dist = math.hypot(rx - lx, ry - ly)

        if self._two_hand_smooth_dist is None or (ts - self._two_hand_last_ts) > TWO_HAND_GAP_RESET:
            self._two_hand_smooth_dist = raw_dist
            self._two_hand_anchor = raw_dist
            self._two_hand_engage_frames = 1
        else:
            self._two_hand_smooth_dist = (
                TWO_HAND_EMA_ALPHA * raw_dist + (1.0 - TWO_HAND_EMA_ALPHA) * self._two_hand_smooth_dist
            )
            self._two_hand_engage_frames += 1

        self._two_hand_last_ts = ts

        # While two-hand zoom is engaged, clear single-hand streaks so spreading hands apart
        # never accidentally fires single-hand left/right swipes.
        for side, pred in (("Left", left_pred), ("Right", right_pred)):
            tr = self._trackers.setdefault(side, _HandTracker())
            tr.latest_label = pred.label
            tr.latest_conf = pred.confidence
            tr.latest_ts = ts
            tr.streak_label = ""
            tr.streak_count = 0
            tr.combo_candidate = ""
            tr.combo_candidate_frames = 0
            tr.combo_history.clear()

        assert self._two_hand_anchor is not None
        delta = self._two_hand_smooth_dist - self._two_hand_anchor
        ui_state: dict[str, Any] = {
            "active": True,
            "distance": round(self._two_hand_smooth_dist, 4),
            "delta": round(delta, 4),
            "step": TWO_HAND_ZOOM_STEP,
        }

        # Require at least 2 consecutive frames before emitting a step (filters 1-frame glitches)
        if self._two_hand_engage_frames < 2:
            return True, None, ui_state

        if abs(delta) >= TWO_HAND_ZOOM_STEP and (ts - self._two_hand_last_step_ts) >= TWO_HAND_STEP_COOLDOWN:
            gesture = "combo_two_hand_zoom_in" if delta > 0.0 else "combo_two_hand_zoom_out"
            self._two_hand_anchor = self._two_hand_smooth_dist
            self._two_hand_last_step_ts = ts
            ui_state["delta"] = 0.0
            ui_state["last_gesture"] = gesture
            conf = min(0.99, max(0.92, min(left_pred.confidence, right_pred.confidence)))
            evt: dict[str, Any] = {
                "event": "gesture_triggered",
                "hand": "Both",
                "gesture": gesture,
                "confidence": round(conf, 4),
                "is_dynamic": True,
                "motion_energy": round(max(left_pred.motion_energy, right_pred.motion_energy), 4),
                "timestamp": round(ts, 3),
            }
            return True, evt, ui_state

        return True, None, ui_state

    def _is_left_lock_active(self, now: float) -> bool:
        left = self._trackers.get("Left")
        if left is None:
            return False
        return (
            left.latest_label == self.config.lock_gesture
            and left.latest_conf >= self.config.confidence_threshold
            and (now - left.latest_ts) <= 0.65
        )

    def _update_fist_palm_combo(
        self,
        hand: str,
        tr: _HandTracker,
        pred: PredictionResult,
        ts: float,
    ) -> dict[str, Any] | None:
        """Detect 2 consecutive fist <-> open_palm cycles within 3.2s -> combo_fist_palm_x2."""
        pose: str | None = None
        if pred.confidence >= 0.55:
            if pred.label in ("static_fist", "dynamic_grab_close"):
                pose = "fist"
            elif pred.label == "static_open_palm":
                pose = "palm"
            elif pred.label in OPPOSITE_GESTURES and pred.confidence >= 0.65:
                # Unrelated directional swipe/push/pull resets any partial fist/palm combo
                tr.combo_history.clear()
                tr.combo_candidate = ""
                tr.combo_candidate_frames = 0
                return None

        if pose is None:
            tr.combo_candidate = ""
            tr.combo_candidate_frames = 0
            return None

        if pose == tr.combo_candidate:
            tr.combo_candidate_frames += 1
        else:
            tr.combo_candidate = pose
            tr.combo_candidate_frames = 1

        if tr.combo_candidate_frames < 2:
            return None

        # Prune stale transitions outside rolling 3.2s window
        tr.combo_history = [(p, t) for p, t in tr.combo_history if (ts - t) <= 3.2]
        if not tr.combo_history or tr.combo_history[-1][0] != pose:
            tr.combo_history.append((pose, ts))

        # 4 alternating states = 2 full fist<->palm cycles (e.g. fist->palm->fist->palm)
        if len(tr.combo_history) >= 4 and (ts - tr.last_combo_ts) >= 1.5:
            tr.combo_history.clear()
            tr.combo_candidate = ""
            tr.combo_candidate_frames = 0
            tr.last_combo_ts = ts
            tr.last_trigger_ts = ts
            tr.last_trigger_label = "combo_fist_palm_x2"
            tr.streak_count = 0
            tr.still_frames = 0
            return {
                "event": "gesture_triggered",
                "hand": hand,
                "gesture": "combo_fist_palm_x2",
                "confidence": round(pred.confidence, 4),
                "is_dynamic": True,
                "motion_energy": pred.motion_energy,
                "timestamp": round(ts, 3),
            }
        return None

    def process(
        self,
        hand: str,
        pred: PredictionResult,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """Feed one hand's PredictionResult and return a gesture_triggered event dict if fired."""
        ts = time.time() if now is None else now
        tr = self._trackers.setdefault(hand, _HandTracker())
        tr.latest_label = pred.label
        tr.latest_conf = pred.confidence
        tr.latest_ts = ts

        if not self.config.enabled:
            return None

        # Optional two-hand safety lock: Left hand acts as dead-man's switch for Right hand actions
        if self.config.require_left_lock:
            if hand == "Left":
                return None
            if not self._is_left_lock_active(ts):
                tr.streak_label = ""
                tr.streak_count = 0
                tr.combo_history.clear()
                tr.combo_candidate = ""
                tr.combo_candidate_frames = 0
                return None

        # Combo gesture detector: rapid 2x fist <-> open_palm alternation -> combo_fist_palm_x2 (zoom_reset)
        combo_evt = self._update_fist_palm_combo(hand, tr, pred, ts)
        if combo_evt is not None:
            return combo_evt

        # Brief stationary pause (~0.25s) clears the return-stroke opposite lock so intentional reverse works fast
        if pred.motion_energy < 0.05:
            tr.still_frames += 1
            if tr.still_frames >= 6:
                tr.last_trigger_label = ""
        else:
            tr.still_frames = 0

        # Ignore idle/background poses and release any latched static gesture
        if pred.label in IDLE_LABELS or pred.confidence < self.config.confidence_threshold:
            tr.streak_label = ""
            tr.streak_count = 0
            if pred.label in IDLE_LABELS:
                tr.latched_static_label = ""
            return None

        # Suppress immediate opposite-direction return stroke (e.g. swipe_right -> returning hand left)
        if (
            tr.last_trigger_label
            and pred.label == OPPOSITE_GESTURES.get(tr.last_trigger_label)
            and (ts - tr.last_trigger_ts) < self.config.opposite_cooldown_sec
        ):
            tr.streak_label = ""
            tr.streak_count = 0
            return None

        if (ts - tr.last_trigger_ts) < self.config.cooldown_sec:
            tr.streak_label = ""
            tr.streak_count = 0
            return None

        if pred.label == tr.streak_label:
            tr.streak_count += 1
        else:
            tr.streak_label = pred.label
            tr.streak_count = 1
            if tr.latched_static_label and pred.label != tr.latched_static_label:
                tr.latched_static_label = ""

        if tr.streak_count < self.config.hold_frames:
            return None

        is_dynamic_gesture = pred.is_dynamic or pred.label.startswith("dynamic_")

        # Static gestures latch until hand leaves or switches pose (avoids spamming F5/Esc)
        if not is_dynamic_gesture and tr.latched_static_label == pred.label:
            return None

        tr.last_trigger_ts = ts
        tr.last_trigger_label = pred.label
        tr.still_frames = 0
        tr.streak_count = 0
        if not is_dynamic_gesture:
            tr.latched_static_label = pred.label

        return {
            "event": "gesture_triggered",
            "hand": hand,
            "gesture": pred.label,
            "confidence": round(pred.confidence, 4),
            "is_dynamic": bool(is_dynamic_gesture),
            "motion_energy": pred.motion_energy,
            "timestamp": round(ts, 3),
        }


class EventBroadcaster:
    """Async pub/sub hub broadcasting gesture trigger events to external /ws/events clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    @property
    def subscriber_count(self) -> int:
        return len(self._clients)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._clients.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._clients.discard(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        dead: list[WebSocket] = []
        await asyncio.gather(
            *(self._safe_send(ws, payload, dead) for ws in list(self._clients))
        )
        for ws in dead:
            self._clients.discard(ws)

    async def _safe_send(
        self,
        ws: WebSocket,
        payload: dict[str, Any],
        dead: list[WebSocket],
    ) -> None:
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
