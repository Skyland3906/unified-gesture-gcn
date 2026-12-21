"""Gesture catalog, debounced event trigger engine, and async WebSocket event broadcaster."""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from gesture_gcn.inference.labels import IDLE_LABELS

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps this module importable without torch
    from fastapi import WebSocket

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

OPPOSITE_GESTURES: dict[str, str] = {
    "dynamic_swipe_right": "dynamic_swipe_left",
    "dynamic_swipe_left": "dynamic_swipe_right",
    "dynamic_swipe_up": "dynamic_swipe_down",
    "dynamic_swipe_down": "dynamic_swipe_up",
    "dynamic_push": "dynamic_pull",
    "dynamic_pull": "dynamic_push",
}

# Unit direction vectors in unmirrored image coordinates (screen-right is -x, screen-up is -y).
_SWIPE_DIR_VECTORS: dict[str, tuple[float, float]] = {
    "dynamic_swipe_right": (-1.0, 0.0),
    "dynamic_swipe_left": (1.0, 0.0),
    "dynamic_swipe_up": (0.0, -1.0),
    "dynamic_swipe_down": (0.0, 1.0),
}

# Best-effort mirror of the default `configs/pc_control.yaml` mappings.
# Scenario profiles filter on action names, so the server needs the same vocabulary
# even when the PC controller is not connected.
GESTURE_DEFAULT_ACTIONS: dict[str, str] = {
    "dynamic_swipe_down": "ppt_next",
    "dynamic_swipe_up": "ppt_prev",
    "dynamic_swipe_right": "ppt_next_arrow",
    "dynamic_swipe_left": "ppt_prev_arrow",
    "combo_two_hand_zoom_in": "zoom_in",
    "combo_two_hand_zoom_out": "zoom_out",
    "combo_two_hand_fist_palm": "zoom_reset",
    "static_peace": "ppt_toggle_show",
    "static_ok_pinch": "ppt_current",
    "static_fist": "ppt_stop",
}


def action_for_gesture(gesture: str) -> str:
    """Resolve the default action name used by scenario-profile filtering."""
    return GESTURE_DEFAULT_ACTIONS.get(gesture, gesture)


class ControlConfig(BaseModel):
    """Runtime configuration for gesture-to-event triggering (exposed via REST API).

    The ``dynamic_*`` / ``fast_path_*`` / ``max_triggers_per_sec`` fields are opt-in
    responsiveness knobs: leaving them at ``None`` reproduces the classic behaviour,
    while the server boots with the low-latency preset (see ``DEFAULT_RESPONSIVE_CONFIG``).
    """

    enabled: bool = True
    confidence_threshold: float = Field(default=0.72, ge=0.30, le=0.99)
    # Dynamic swipes are short and transient: accept a lower bar than static poses (P0-6)
    dynamic_confidence_threshold: float = Field(default=0.65, ge=0.30, le=0.99)
    hold_frames: int = Field(default=4, ge=1, le=20)
    cooldown_sec: float = Field(default=0.55, ge=0.1, le=5.0)
    opposite_cooldown_sec: float = Field(default=1.25, ge=0.1, le=5.0)
    require_left_lock: bool = False
    lock_gesture: str = "static_open_palm"

    # --- P0 responsiveness knobs (None = inherit the classic value above) -------
    intent_filter: bool = False
    swipe_min_palms: float | None = Field(default=None, ge=0.0, le=3.0)
    dynamic_hold_frames: int | None = Field(default=None, ge=1, le=20)
    dynamic_cooldown_sec: float | None = Field(default=None, ge=0.05, le=5.0)
    dynamic_opposite_cooldown_sec: float | None = Field(default=None, ge=0.05, le=5.0)
    # Tiered confirmation: require extra frames when confidence is below confirm_conf_high
    confirm_conf_high: float | None = Field(default=None, ge=0.30, le=0.999)
    hold_frames_mid: int | None = Field(default=None, ge=1, le=20)
    # Fire on the very first confirmation frame when the model is both confident and fast
    fast_path_confidence: float | None = Field(default=None, ge=0.50, le=0.999)
    fast_path_motion: float | None = Field(default=None, ge=0.0, le=1.0)
    # Burst guard: hard cap on triggers per rolling second (protects against runaway loops)
    max_triggers_per_sec: int | None = Field(default=None, ge=1, le=30)
    # Anti-conflict guards for single-hand static poses that share a shape with two-hand combos
    dual_conflict_static_dwell_sec: float | None = Field(default=None, ge=0.0, le=2.0)
    post_two_hand_cooldown_sec: float = Field(default=0.60, ge=0.0, le=3.0)
    # Stricter gating for static_open_palm / static_fist (toggle_play) so raising/lowering hands
    # does not accidentally pause or resume interactive simulations.
    play_pause_confidence_threshold: float | None = Field(default=None, ge=0.30, le=0.99)
    play_pause_hold_frames: int | None = Field(default=None, ge=1, le=30)
    play_pause_dwell_sec: float | None = Field(default=None, ge=0.0, le=3.0)
    play_pause_cooldown_sec: float | None = Field(default=None, ge=0.1, le=5.0)
    # --- Gentle false-trigger protection (opt-in on bare ControlConfig; on in DEFAULT_RESPONSIVE_CONFIG) ---
    return_stroke_guard: bool = False
    recovery_opposite_cooldown_sec: float | None = Field(default=None, ge=0.05, le=5.0)
    recovery_static_holdoff_sec: float | None = Field(default=None, ge=0.0, le=3.0)
    recovery_rest_frames: int | None = Field(default=None, ge=1, le=60)
    recovery_dot_cutoff: float | None = Field(default=None, ge=-1.0, le=1.0)
    recovery_rearm_speed_ratio: float | None = Field(default=None, ge=0.1, le=2.0)
    recovery_max_sec: float | None = Field(default=None, ge=0.2, le=5.0)
    entry_min_buffer_frames: int | None = Field(default=None, ge=1, le=30)
    entry_static_holdoff_frames: int | None = Field(default=None, ge=0, le=60)
    active_zone_margin_x: float | None = Field(default=None, ge=0.0, le=0.4)
    active_zone_margin_top: float | None = Field(default=None, ge=0.0, le=0.4)
    active_zone_margin_bottom: float | None = Field(default=None, ge=0.0, le=0.4)
    # Legacy Z-axis push/pull (retained in model/recognizer, disabled by default in live preset
    # now that fine_tune is driven by static_thumb_up / static_thumb_down).
    enable_depth_push_pull: bool = True
    # Hold-to-repeat fine-tune parameters for static_thumb_up (👍) / static_thumb_down (👎).
    thumb_hold_frames: int | None = Field(default=None, ge=1, le=30)
    thumb_dwell_sec: float | None = Field(default=None, ge=0.0, le=3.0)
    thumb_repeat_initial_delay_sec: float | None = Field(default=None, ge=0.1, le=5.0)
    thumb_repeat_interval_sec: float | None = Field(default=None, ge=0.1, le=5.0)

    def hold_frames_for(self, is_dynamic: bool) -> int:
        if is_dynamic and self.dynamic_hold_frames is not None:
            return int(self.dynamic_hold_frames)
        return int(self.hold_frames)

    def required_frames(self, is_dynamic: bool, confidence: float | None = None) -> int:
        """Confidence-tiered confirmation frames (single entry point for hold policy)."""
        required = self.hold_frames_for(is_dynamic)
        if (
            confidence is not None
            and self.confirm_conf_high is not None
            and self.hold_frames_mid is not None
            and confidence < self.confirm_conf_high
        ):
            return max(required, int(self.hold_frames_mid))
        return required

    def cooldown_for(self, is_dynamic: bool) -> float:
        if is_dynamic and self.dynamic_cooldown_sec is not None:
            return float(self.dynamic_cooldown_sec)
        return float(self.cooldown_sec)

    def opposite_cooldown_for(self, is_dynamic: bool) -> float:
        if is_dynamic and self.dynamic_opposite_cooldown_sec is not None:
            return float(self.dynamic_opposite_cooldown_sec)
        return float(self.opposite_cooldown_sec)


# Low-latency preset used by the running server: two confirmation frames instead of four,
# a 240 ms dynamic cooldown so consecutive page flips stay crisp, and a burst cap.
DEFAULT_RESPONSIVE_CONFIG = ControlConfig(
    intent_filter=True,
    swipe_min_palms=0.40,
    dynamic_hold_frames=2,
    dynamic_cooldown_sec=0.24,
    dynamic_opposite_cooldown_sec=0.55,
    confirm_conf_high=0.88,
    hold_frames_mid=3,
    fast_path_confidence=0.93,
    fast_path_motion=0.18,
    max_triggers_per_sec=6,
    return_stroke_guard=True,
    recovery_opposite_cooldown_sec=0.95,
    recovery_static_holdoff_sec=0.45,
    recovery_rest_frames=10,
    recovery_dot_cutoff=0.25,
    recovery_rearm_speed_ratio=0.75,
    recovery_max_sec=1.60,
    entry_min_buffer_frames=6,
    entry_static_holdoff_frames=12,
    active_zone_margin_x=0.08,
    active_zone_margin_top=0.04,
    active_zone_margin_bottom=0.16,
    play_pause_confidence_threshold=0.86,
    play_pause_hold_frames=8,
    play_pause_dwell_sec=0.45,
    play_pause_cooldown_sec=1.20,
    enable_depth_push_pull=False,
    thumb_hold_frames=4,
    thumb_dwell_sec=0.22,
    thumb_repeat_initial_delay_sec=0.55,
    thumb_repeat_interval_sec=0.42,
)


@dataclass
class _HandTracker:
    streak_label: str = ""
    streak_count: int = 0
    streak_start_ts: float = 0.0
    last_trigger_ts: float = 0.0
    last_trigger_label: str = ""
    stroke: str = ""
    rest_frames: int = 0
    still_frames: int = 0
    entry_frames: int = 0
    neutral_seen: bool = False
    recovery_active: bool = False
    recovery_rest_frames: int = 0
    last_trigger_dir: tuple[float, float] | None = None
    last_trigger_speed: float = 0.0
    last_dynamic_trigger_ts: float = 0.0
    last_guard_reason: str = ""
    latched_static_label: str = ""
    thumb_repeat_count: int = 0
    thumb_last_repeat_ts: float = 0.0
    latest_label: str = ""
    latest_conf: float = 0.0
    latest_ts: float = 0.0


# Two-hand continuous step zoom & in-place reset parameters (Plan A)
TWO_HAND_OPEN_MIN: float = 1.20            # Both hands must be non-fist for zoom (fist ~ 0.5-0.8, palm ~ 1.7)
TWO_HAND_FIST_MAX: float = 1.05            # Both hands clearly clenched for in-place fist->palm reset
TWO_HAND_PALM_MIN: float = 1.45            # Mean 4-finger openness for full open palm reset release
TWO_HAND_PALM_MIN_FINGER: float = 1.22     # Shortest of the 4 fingers must also be extended (blocks peace/pinch)
TWO_HAND_ZOOM_STEP: float = 0.065          # Normalized 2D palm-center distance delta per zoom step
TWO_HAND_STEP_COOLDOWN: float = 0.16       # Min seconds between consecutive zoom steps (~6 steps/s cap)
TWO_HAND_GAP_RESET: float = 0.45           # Re-anchor if two-hand tracking was interrupted > 0.45s
TWO_HAND_EMA_ALPHA: float = 0.55           # Light EMA smoothing on 2D inter-palm distance
TWO_HAND_RESET_WINDOW_SEC: float = 1.10    # Max time between both-fist hold and both-palm open
TWO_HAND_RESET_MAX_SHIFT: float = 0.085    # Hands moving >= 0.085 during fist counts as clutch, not reset
TWO_HAND_RESET_COOLDOWN: float = 1.20      # Min seconds between consecutive zoom_reset triggers
TWO_HAND_POST_RESET_HOLDOFF: float = 0.35  # Grace window after reset so settling hands don't immediately zoom
TWO_HAND_PEACE_HOLD_FRAMES: int = 3        # Consecutive frames of both-hand peace (✌️✌️) to trigger toggle_view
TWO_HAND_PEACE_COOLDOWN: float = 1.20      # Min seconds between consecutive two-hand peace triggers
TWO_HAND_OK_HOLD_FRAMES: int = 3           # Consecutive frames of both-hand OK pinch (👌👌) to trigger toggle_hand_direct
TWO_HAND_OK_COOLDOWN: float = 1.20         # Min seconds between consecutive two-hand OK triggers
DUAL_CONFLICT_STATIC_GESTURES: frozenset[str] = frozenset({"static_peace", "static_ok_pinch"})
PLAY_PAUSE_STATIC_GESTURES: frozenset[str] = frozenset({"static_open_palm", "static_fist"})
THUMB_FINE_TUNE_GESTURES: frozenset[str] = frozenset({"static_thumb_up", "static_thumb_down"})
LEGACY_DEPTH_GESTURES: frozenset[str] = frozenset({"dynamic_push", "dynamic_pull"})
THUMB_SWITCH_COOLDOWN_SEC: float = 0.30
OK_PINCH_STATIC_MAX_MOTION_ENERGY: float = 0.06  # Moving pinch = air-drag rotation, not static OK toggle


def _hand_open4_stats(landmarks: list[list[float]]) -> tuple[float, float]:
    """Return (mean_open4, min_open4) 2D fingertip-to-wrist ratios normalized by palm scale."""
    wx, wy = float(landmarks[0][0]), float(landmarks[0][1])
    mx, my = float(landmarks[9][0]), float(landmarks[9][1])
    palm_scale = max(math.hypot(mx - wx, my - wy), 1e-3)
    ratios = [
        math.hypot(float(landmarks[tip][0]) - wx, float(landmarks[tip][1]) - wy) / palm_scale
        for tip in (8, 12, 16, 20)
    ]
    return sum(ratios) / 4.0, min(ratios)


def _is_hand_peace_shape(landmarks: list[list[float]]) -> bool:
    """True when index (8) & middle (12) clearly extend beyond curled ring (16) & pinky (20)."""
    wx, wy = float(landmarks[0][0]), float(landmarks[0][1])
    mx, my = float(landmarks[9][0]), float(landmarks[9][1])
    palm_scale = max(math.hypot(mx - wx, my - wy), 1e-3)
    r_idx = math.hypot(float(landmarks[8][0]) - wx, float(landmarks[8][1]) - wy) / palm_scale
    r_mid = math.hypot(float(landmarks[12][0]) - wx, float(landmarks[12][1]) - wy) / palm_scale
    r_ring = math.hypot(float(landmarks[16][0]) - wx, float(landmarks[16][1]) - wy) / palm_scale
    r_pinky = math.hypot(float(landmarks[20][0]) - wx, float(landmarks[20][1]) - wy) / palm_scale
    front2 = 0.5 * (r_idx + r_mid)
    back2 = 0.5 * (r_ring + r_pinky)
    return min(r_idx, r_mid) >= 1.20 and (front2 - back2) >= 0.32


def _is_hand_ok_shape(landmarks: list[list[float]]) -> bool:
    """True when thumb tip (4) & index tip (8) form a pinch loop while middle/ring/pinky extend."""
    wx, wy = float(landmarks[0][0]), float(landmarks[0][1])
    mx, my = float(landmarks[9][0]), float(landmarks[9][1])
    palm_scale = max(math.hypot(mx - wx, my - wy), 1e-3)
    pinch = math.hypot(float(landmarks[4][0]) - float(landmarks[8][0]), float(landmarks[4][1]) - float(landmarks[8][1])) / palm_scale
    r_mid = math.hypot(float(landmarks[12][0]) - wx, float(landmarks[12][1]) - wy) / palm_scale
    r_ring = math.hypot(float(landmarks[16][0]) - wx, float(landmarks[16][1]) - wy) / palm_scale
    r_pinky = math.hypot(float(landmarks[20][0]) - wx, float(landmarks[20][1]) - wy) / palm_scale
    return pinch <= 0.45 and min(r_mid, r_ring, r_pinky) >= 1.15


def _combo_hand_evidence(
    pred: Any,
    landmarks: list[list[float]],
    label: str,
    conf_bar: float,
    shape_fn: Any,
) -> tuple[bool, float, str]:
    """Judge one hand for a two-hand combo and report an *honest* confidence.

    Returns ``(matched, confidence, evidence)`` where ``evidence`` is
    ``"model"`` / ``"geometry"`` / ``"none"``.

    Confidence is always the model's own probability for ``label`` — geometry only
    decides *whether* the shape matched, never *how sure* we are. The previous
    implementation clamped the reported value into ``[0.90, 0.99]``, which made a
    geometric fallback with a 0.05 model probability look like a 0.90 detection.
    """
    probs = getattr(pred, "probabilities", None)
    if isinstance(probs, dict) and label in probs:
        model_conf = float(probs[label])
    elif getattr(pred, "label", "") == label:
        model_conf = float(getattr(pred, "confidence", 0.0))
    else:
        model_conf = 0.0

    model_hit = getattr(pred, "label", "") == label and float(getattr(pred, "confidence", 0.0)) >= conf_bar
    geo_hit = bool(shape_fn(landmarks))

    if model_hit:
        return True, model_conf, "model"
    if geo_hit:
        return True, model_conf, "geometry"
    return False, model_conf, "none"


def _combo_evidence_label(left_src: str, right_src: str) -> str:
    """Summarise how a two-hand combo was confirmed, for UI/debugging."""
    if left_src == right_src:
        return left_src
    return "mixed"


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
        self._two_hand_zoom_holdoff_until: float = 0.0
        # Two-hand in-place fist -> open_palm reset state
        self._two_hand_fist_frames: int = 0
        self._two_hand_fist_start_pos: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._two_hand_fist_start_dist: float = 0.0
        self._two_hand_fist_max_shift: float = 0.0
        self._two_hand_fist_ts: float = 0.0
        self._two_hand_palm_frames: int = 0
        self._two_hand_last_reset_ts: float = 0.0
        # Rolling trigger timestamps for the burst guard (max_triggers_per_sec)
        self._trigger_times: deque[float] = deque(maxlen=64)
        # Two-hand peace sign (✌️✌️) -> toggle_view (eyepiece closeup)
        self._two_hand_peace_frames: int = 0
        self._two_hand_peace_latched: bool = False
        self._two_hand_last_peace_ts: float = 0.0
        # Two-hand OK pinch (👌👌) -> toggle_hand_direct (free hand tracking)
        self._two_hand_ok_frames: int = 0
        self._two_hand_ok_latched: bool = False
        self._two_hand_last_ok_ts: float = 0.0
        # Exit cooldown after two-hand activity so async release never triggers single-hand static poses
        self._two_hand_exit_holdoff_until: float = 0.0

    def update_config(self, new_cfg: ControlConfig) -> ControlConfig:
        self.config = new_cfg
        if not new_cfg.enabled:
            self.reset()
        elif new_cfg.require_left_lock:
            self.reset_two_hand_zoom()
        return self.config

    def _clear_two_hand_zoom_anchor(self) -> None:
        """Clear only the two-hand zoom anchor/EMA while preserving fist->palm reset arming."""
        self._two_hand_anchor = None
        self._two_hand_smooth_dist = None
        self._two_hand_engage_frames = 0

    def _clear_two_hand_fist_state(self) -> None:
        """Clear two-hand in-place fist->palm reset tracking state."""
        self._two_hand_fist_frames = 0
        self._two_hand_fist_start_pos = None
        self._two_hand_fist_start_dist = 0.0
        self._two_hand_fist_max_shift = 0.0
        self._two_hand_fist_ts = 0.0
        self._two_hand_palm_frames = 0

    def reset_two_hand_zoom(self) -> None:
        """Clear all two-hand zoom and two-hand fist->palm reset state."""
        self._clear_two_hand_zoom_anchor()
        self._two_hand_last_ts = 0.0
        self._two_hand_zoom_holdoff_until = 0.0
        self._clear_two_hand_fist_state()
        self._two_hand_peace_frames = 0
        self._two_hand_peace_latched = False
        self._two_hand_ok_frames = 0
        self._two_hand_ok_latched = False

    def reset(self, hand: str | None = None) -> None:
        if hand is None:
            self._trackers.clear()
            self._trigger_times.clear()
            self._two_hand_exit_holdoff_until = 0.0
        else:
            self._trackers.pop(hand, None)
        self.reset_two_hand_zoom()

    def _arm_two_hand_exit_holdoff(self, ts: float) -> None:
        self._two_hand_exit_holdoff_until = max(
            self._two_hand_exit_holdoff_until,
            ts + self.config.post_two_hand_cooldown_sec,
        )

    def _clear_single_hand_streaks(
        self,
        left_pred: PredictionResult,
        right_pred: PredictionResult,
        ts: float,
    ) -> None:
        for side, pred in (("Left", left_pred), ("Right", right_pred)):
            tr = self._trackers.setdefault(side, _HandTracker())
            tr.latest_label = pred.label
            tr.latest_conf = pred.confidence
            tr.latest_ts = ts
            tr.streak_label = ""
            tr.streak_count = 0
            tr.streak_start_ts = 0.0

    def _record_fist_shift(
        self,
        lc: tuple[float, float],
        rc: tuple[float, float],
        raw_dist: float,
    ) -> float:
        if self._two_hand_fist_start_pos is None:
            return 0.0
        start_l, start_r = self._two_hand_fist_start_pos
        shift_l = math.hypot(lc[0] - start_l[0], lc[1] - start_l[1])
        shift_r = math.hypot(rc[0] - start_r[0], rc[1] - start_r[1])
        dist_delta = abs(raw_dist - self._two_hand_fist_start_dist)
        self._two_hand_fist_max_shift = max(self._two_hand_fist_max_shift, shift_l, shift_r, dist_delta)
        return self._two_hand_fist_max_shift

    def process_two_hand_zoom(
        self,
        left_landmarks: list[list[float]],
        right_landmarks: list[list[float]],
        left_pred: PredictionResult,
        right_pred: PredictionResult,
        now: float | None = None,
    ) -> tuple[bool, dict[str, Any] | None, dict[str, Any]]:
        """Process two-hand 2D palm distance for continuous step zoom & in-place fist->palm reset.

        - Both hands open & spreading/pinching -> continuous `combo_two_hand_zoom_in` / `combo_two_hand_zoom_out`.
        - Both hands clenched in place then opened in place (shift < 0.085) -> `combo_two_hand_fist_palm` (`zoom_reset`).
        - Clenching either/both hands and moving noticeably (>= 0.085) acts as a clutch to reposition without zooming or resetting.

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

        if self._two_hand_last_ts > 0.0 and (ts - self._two_hand_last_ts) > TWO_HAND_GAP_RESET:
            self.reset_two_hand_zoom()
        self._two_hand_last_ts = ts

        left_open, left_min4 = _hand_open4_stats(left_landmarks)
        right_open, right_min4 = _hand_open4_stats(right_landmarks)
        lc = _palm_center_2d(left_landmarks)
        rc = _palm_center_2d(right_landmarks)
        raw_dist = math.hypot(rc[0] - lc[0], rc[1] - lc[1])

        left_is_thumb = bool(getattr(getattr(left_pred, "motion", None), "thumb_pose", None))
        right_is_thumb = bool(getattr(getattr(right_pred, "motion", None), "thumb_pose", None))
        is_both_fist = (
            left_open <= TWO_HAND_FIST_MAX
            and right_open <= TWO_HAND_FIST_MAX
            and not left_is_thumb
            and not right_is_thumb
        )
        is_either_fist = (
            left_open < TWO_HAND_OPEN_MIN
            or right_open < TWO_HAND_OPEN_MIN
            or left_pred.label == "static_fist"
            or right_pred.label == "static_fist"
        )
        is_both_open_palm = (
            left_open >= TWO_HAND_PALM_MIN
            and left_min4 >= TWO_HAND_PALM_MIN_FINGER
            and right_open >= TWO_HAND_PALM_MIN
            and right_min4 >= TWO_HAND_PALM_MIN_FINGER
        )
        peace_conf_bar = max(0.55, self.config.confidence_threshold - 0.12)
        left_peace_hit, left_peace_conf, left_peace_src = _combo_hand_evidence(
            left_pred, left_landmarks, "static_peace", peace_conf_bar, _is_hand_peace_shape
        )
        right_peace_hit, right_peace_conf, right_peace_src = _combo_hand_evidence(
            right_pred, right_landmarks, "static_peace", peace_conf_bar, _is_hand_peace_shape
        )
        # Each hand may be confirmed by either the model or the geometric fallback,
        # and the two hands do NOT need to agree on which source confirmed them.
        # Requiring a single shared source made the fallback dead code whenever one
        # hand was model-confident and the other only matched geometrically.
        is_both_peace = (
            left_peace_hit
            and right_peace_hit
            and not is_both_fist
            and not is_both_open_palm
        )

        # 0. Both hands showing peace sign (✌️✌️) -> toggle_view (eyepiece closeup)
        if is_both_peace:
            self._clear_single_hand_streaks(left_pred, right_pred, ts)
            self._arm_two_hand_exit_holdoff(ts)
            self._two_hand_peace_frames += 1
            if (
                not self._two_hand_peace_latched
                and self._two_hand_peace_frames >= TWO_HAND_PEACE_HOLD_FRAMES
                and (ts - self._two_hand_last_peace_ts) >= TWO_HAND_PEACE_COOLDOWN
            ):
                self._two_hand_peace_latched = True
                self._two_hand_last_peace_ts = ts
                # Only tear down zoom/reset state once the combo actually fires.
                self._clear_two_hand_zoom_anchor()
                self._clear_two_hand_fist_state()
                self._two_hand_zoom_holdoff_until = ts + TWO_HAND_POST_RESET_HOLDOFF
                conf = min(0.99, max(0.0, min(left_peace_conf, right_peace_conf)))
                evt = {
                    "event": "gesture_triggered",
                    "hand": "Both",
                    "gesture": "combo_two_hand_peace",
                    "confidence": round(conf, 4),
                    "is_dynamic": False,
                    "motion_energy": round(max(left_pred.motion_energy, right_pred.motion_energy), 4),
                    "timestamp": round(ts, 3),
                    "evidence": _combo_evidence_label(left_peace_src, right_peace_src),
                }
                return True, evt, {
                    "active": False,
                    "peace_armed": True,
                    "last_gesture": "combo_two_hand_peace",
                }
            # Still accumulating hold frames: keep the zoom anchored to the current
            # distance instead of clearing it, so a transient peace shape mid-zoom
            # neither kills the zoom nor makes it jump when the hands reopen.
            self._two_hand_smooth_dist = raw_dist
            self._two_hand_anchor = raw_dist
            self._two_hand_engage_frames = 1
            return True, None, {"active": False, "peace_armed": True}

        self._two_hand_peace_frames = 0
        self._two_hand_peace_latched = False

        # 0b. Both hands showing OK pinch (👌👌) -> toggle_hand_direct (free hand tracking)
        ok_conf_bar = max(0.55, self.config.confidence_threshold - 0.12)
        left_ok_hit, left_ok_conf, left_ok_src = _combo_hand_evidence(
            left_pred, left_landmarks, "static_ok_pinch", ok_conf_bar, _is_hand_ok_shape
        )
        right_ok_hit, right_ok_conf, right_ok_src = _combo_hand_evidence(
            right_pred, right_landmarks, "static_ok_pinch", ok_conf_bar, _is_hand_ok_shape
        )
        # Mirror the peace guard: an open palm must never be read as an OK pinch.
        is_both_ok = (
            left_ok_hit
            and right_ok_hit
            and not is_both_fist
            and not is_both_open_palm
        )
        # Motion/static separation, mirroring the single-hand guard in process():
        # a moving pinch is an air-drag rotation, not a static OK toggle. Without this,
        # dragging with both hands pinched still fired toggle_hand_direct.
        if is_both_ok and self.config.dual_conflict_static_dwell_sec is not None:
            ok_moving = False
            for ok_pred in (left_pred, right_pred):
                ok_motion = (
                    getattr(ok_pred, "motion", None) if self.config.intent_filter else None
                )
                if (ok_motion is not None and not ok_motion.resting) or (
                    ok_pred.motion_energy >= OK_PINCH_STATIC_MAX_MOTION_ENERGY
                ):
                    ok_moving = True
                    break
            if ok_moving:
                # Fall through to the 0c dual-pose guard below: it pins the zoom
                # anchor and suppresses single-hand triggers, which is exactly what
                # a moving two-hand pinch should do.
                is_both_ok = False
        if is_both_ok:
            self._clear_single_hand_streaks(left_pred, right_pred, ts)
            self._arm_two_hand_exit_holdoff(ts)
            self._two_hand_ok_frames += 1
            if (
                not self._two_hand_ok_latched
                and self._two_hand_ok_frames >= TWO_HAND_OK_HOLD_FRAMES
                and (ts - self._two_hand_last_ok_ts) >= TWO_HAND_OK_COOLDOWN
            ):
                self._two_hand_ok_latched = True
                self._two_hand_last_ok_ts = ts
                # Only tear down zoom/reset state once the combo actually fires.
                self._clear_two_hand_zoom_anchor()
                self._clear_two_hand_fist_state()
                self._two_hand_zoom_holdoff_until = ts + TWO_HAND_POST_RESET_HOLDOFF
                conf = min(0.99, max(0.0, min(left_ok_conf, right_ok_conf)))
                evt = {
                    "event": "gesture_triggered",
                    "hand": "Both",
                    "gesture": "combo_two_hand_ok",
                    "confidence": round(conf, 4),
                    "is_dynamic": False,
                    "motion_energy": round(max(left_pred.motion_energy, right_pred.motion_energy), 4),
                    "timestamp": round(ts, 3),
                    "evidence": _combo_evidence_label(left_ok_src, right_ok_src),
                }
                return True, evt, {
                    "active": False,
                    "ok_armed": True,
                    "last_gesture": "combo_two_hand_ok",
                }
            # Same as peace: hold the zoom anchor steady while accumulating.
            self._two_hand_smooth_dist = raw_dist
            self._two_hand_anchor = raw_dist
            self._two_hand_engage_frames = 1
            return True, None, {"active": False, "ok_armed": True}

        self._two_hand_ok_frames = 0
        self._two_hand_ok_latched = False

        # 0c. Two hands are in frame and either hand is forming peace or OK:
        # suppress single-hand triggers while the second hand settles into pose.
        # The zoom anchor is pinned to the current distance rather than cleared:
        # a transient one-hand shape mid-zoom must not kill the zoom or make it
        # jump when both hands reopen (same reasoning as the peace/OK branches).
        if (
            left_peace_hit or right_peace_hit or left_ok_hit or right_ok_hit
        ) and not is_both_fist:
            self._two_hand_smooth_dist = raw_dist
            self._two_hand_anchor = raw_dist
            self._two_hand_engage_frames = 1
            self._clear_single_hand_streaks(left_pred, right_pred, ts)
            self._arm_two_hand_exit_holdoff(ts)
            return True, None, {"active": False, "dual_pose_guard": True}

        # 1. Both hands clenched into fists -> arm in-place reset (unless hands move significantly = clutch)
        if is_both_fist:
            self._clear_two_hand_zoom_anchor()
            self._clear_single_hand_streaks(left_pred, right_pred, ts)
            if self._two_hand_fist_frames == 0:
                self._two_hand_fist_start_pos = (lc, rc)
                self._two_hand_fist_start_dist = raw_dist
                self._two_hand_fist_max_shift = 0.0
            else:
                self._record_fist_shift(lc, rc, raw_dist)
            self._two_hand_fist_frames += 1
            if self._two_hand_fist_frames >= 2:
                self._arm_two_hand_exit_holdoff(ts)
            self._two_hand_fist_ts = ts
            self._two_hand_palm_frames = 0
            return True, None, {
                "active": False,
                "clutched": True,
                "reset_armed": self._two_hand_fist_frames >= 2 and self._two_hand_fist_max_shift < TWO_HAND_RESET_MAX_SHIFT,
            }

        # Expire stale fist arming if user didn't open within the reset window
        if self._two_hand_fist_frames > 0 and (ts - self._two_hand_fist_ts) > TWO_HAND_RESET_WINDOW_SEC:
            self._clear_two_hand_fist_state()

        # 2. Only one hand is a fist (either single-hand clutch or 1-2 frame async opening after both-fist)
        if is_either_fist:
            self._clear_two_hand_zoom_anchor()
            if self._two_hand_fist_frames > 0:
                # Preserve arming across brief asynchronous opening while still tracking hand movement
                self._record_fist_shift(lc, rc, raw_dist)
                self._two_hand_palm_frames = 0
            return False, None, {"active": False, "clutched": True}

        # 3. Both hands are now open! First check if an armed in-place both-fist just opened into both-palm
        self._clear_single_hand_streaks(left_pred, right_pred, ts)
        if self._two_hand_fist_frames >= 2:
            max_shift = self._record_fist_shift(lc, rc, raw_dist)
            if max_shift >= TWO_HAND_RESET_MAX_SHIFT:
                # Hands moved noticeably while clenched -> treat strictly as clutch repositioning, no reset!
                self._clear_two_hand_fist_state()
            elif is_both_open_palm:
                self._two_hand_palm_frames += 1
                if (
                    self._two_hand_palm_frames >= 2
                    and (ts - self._two_hand_last_reset_ts) >= TWO_HAND_RESET_COOLDOWN
                    and self._burst_allows(ts)
                ):
                    self._clear_two_hand_fist_state()
                    self._trigger_times.append(ts)
                    self._two_hand_last_reset_ts = ts
                    self._two_hand_smooth_dist = raw_dist
                    self._two_hand_anchor = raw_dist
                    self._two_hand_engage_frames = 1
                    self._two_hand_zoom_holdoff_until = ts + TWO_HAND_POST_RESET_HOLDOFF
                    self._arm_two_hand_exit_holdoff(ts)
                    evt: dict[str, Any] = {
                        "event": "gesture_triggered",
                        "hand": "Both",
                        "gesture": "combo_two_hand_fist_palm",
                        "confidence": 0.96,
                        "is_dynamic": True,
                        "motion_energy": round(max(left_pred.motion_energy, right_pred.motion_energy), 4),
                        "timestamp": round(ts, 3),
                    }
                    return True, evt, {
                        "active": True,
                        "distance": round(raw_dist, 4),
                        "delta": 0.0,
                        "step": TWO_HAND_ZOOM_STEP,
                        "last_gesture": "combo_two_hand_fist_palm",
                    }
                # Wait for 2nd confirmation frame of open palm without prematurely firing zoom
                self._two_hand_smooth_dist = raw_dist
                self._two_hand_anchor = raw_dist
                self._two_hand_engage_frames = 1
                return True, None, {
                    "active": True,
                    "distance": round(raw_dist, 4),
                    "delta": 0.0,
                    "step": TWO_HAND_ZOOM_STEP,
                }

        # 4. Post-reset grace period: keep re-anchoring so fingers settling open never fire an unintended zoom step
        if ts < self._two_hand_zoom_holdoff_until:
            self._two_hand_smooth_dist = raw_dist
            self._two_hand_anchor = raw_dist
            self._two_hand_engage_frames = 1
            return True, None, {
                "active": True,
                "distance": round(raw_dist, 4),
                "delta": 0.0,
                "step": TWO_HAND_ZOOM_STEP,
            }

        # 5. Normal two-hand continuous step zoom
        if self._two_hand_smooth_dist is None:
            self._two_hand_smooth_dist = raw_dist
            self._two_hand_anchor = raw_dist
            self._two_hand_engage_frames = 1
        else:
            self._two_hand_smooth_dist = (
                TWO_HAND_EMA_ALPHA * raw_dist + (1.0 - TWO_HAND_EMA_ALPHA) * self._two_hand_smooth_dist
            )
            self._two_hand_engage_frames += 1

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

        if (
            abs(delta) >= TWO_HAND_ZOOM_STEP
            and (ts - self._two_hand_last_step_ts) >= TWO_HAND_STEP_COOLDOWN
            and self._burst_allows(ts)
        ):
            self._trigger_times.append(ts)
            gesture = "combo_two_hand_zoom_in" if delta > 0.0 else "combo_two_hand_zoom_out"
            self._two_hand_anchor = self._two_hand_smooth_dist
            self._two_hand_last_step_ts = ts
            self._clear_two_hand_fist_state()
            self._arm_two_hand_exit_holdoff(ts)
            ui_state["delta"] = 0.0
            ui_state["last_gesture"] = gesture
            conf = min(0.99, max(0.92, min(left_pred.confidence, right_pred.confidence)))
            evt = {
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

    @staticmethod
    def _reset_streak(tr: _HandTracker) -> None:
        tr.streak_label = ""
        tr.streak_count = 0
        tr.streak_start_ts = 0.0

    def _in_active_zone(self, xy: tuple[float, float]) -> bool:
        x, y = xy
        mx = self.config.active_zone_margin_x or 0.0
        mt = self.config.active_zone_margin_top or 0.0
        mb = self.config.active_zone_margin_bottom or 0.0
        return (mx <= x <= 1.0 - mx) and (mt <= y <= 1.0 - mb)

    def _has_active_zone(self) -> bool:
        return bool(
            self.config.active_zone_margin_x
            or self.config.active_zone_margin_top
            or self.config.active_zone_margin_bottom
        )

    def guard_reason(self, hand: str) -> str:
        """Return latest non-trigger guard reason ('out_of_zone' | 'recovering' | 'warmup' | '')."""
        tr = self._trackers.get(hand)
        return tr.last_guard_reason if tr is not None else ""

    def process(
        self,
        hand: str,
        pred: PredictionResult,
        now: float | None = None,
        *,
        buffer_frames: int | None = None,
    ) -> dict[str, Any] | None:
        """Feed one hand's PredictionResult and return a gesture_triggered event dict if fired."""
        ts = time.time() if now is None else now
        tr = self._trackers.setdefault(hand, _HandTracker())
        tr.latest_label = pred.label
        tr.latest_conf = pred.confidence
        tr.latest_ts = ts
        tr.entry_frames += 1
        tr.last_guard_reason = ""

        if not self.config.enabled:
            return None

        # Optional two-hand safety lock: Left hand acts as dead-man's switch for Right hand actions
        if self.config.require_left_lock:
            if hand == "Left":
                return None
            if not self._is_left_lock_active(ts):
                self._reset_streak(tr)
                return None

        motion = getattr(pred, "motion", None) if self.config.intent_filter else None
        has_kinematics = motion is not None and getattr(motion, "move_vec", None) is not None
        rec_rest_need = (
            self.config.recovery_rest_frames
            if self.config.recovery_rest_frames is not None
            else 10
        )

        # Brief stationary pause clears the return-stroke opposite lock; real-kinematics streams
        # under return_stroke_guard require a longer genuine rest so a 0.2 s hesitation mid-retract
        # does not unlock the opposite swipe.
        if pred.motion_energy < 0.05:
            tr.still_frames += 1
            still_clear = rec_rest_need if (self.config.return_stroke_guard and has_kinematics) else 6
            if tr.still_frames >= still_clear:
                tr.last_trigger_label = ""
        else:
            tr.still_frames = 0

        if motion is not None:
            tr.rest_frames = tr.rest_frames + 1 if motion.resting else 0

        # Track whether the hand has visited a neutral state since entering frame.
        # Do not count a geometric thumbs-up/down pose (which the 12-class GCN maps to static_idle)
        # as neutral, so entering the frame already forming 👍/👎 still honours entry holdoff.
        has_thumb_pose = (
            motion is not None and motion.thumb_pose in THUMB_FINE_TUNE_GESTURES
        )
        if not has_thumb_pose and (
            pred.label in IDLE_LABELS
            or pred.confidence < self.config.confidence_threshold
            or (motion is not None and motion.resting and pred.label == "static_open_palm")
        ):
            tr.neutral_seen = True

        # Update dynamic recovery state even while gated by entry warmup or edge margins.
        if self.config.return_stroke_guard and tr.recovery_active and has_kinematics and motion is not None:
            rec_elapsed = ts - tr.last_dynamic_trigger_ts
            rec_max_sec = self.config.recovery_max_sec if self.config.recovery_max_sec is not None else 1.60
            if rec_elapsed >= rec_max_sec:
                tr.recovery_active = False
                tr.recovery_rest_frames = 0
            elif motion.resting:
                tr.recovery_rest_frames += 1
                if tr.recovery_rest_frames >= rec_rest_need:
                    tr.recovery_active = False
                    tr.recovery_rest_frames = 0
            else:
                tr.recovery_rest_frames = 0

        # Prevent first-frame front-padded windows from triggering immediately on hand entry.
        if (
            buffer_frames is not None
            and self.config.entry_min_buffer_frames is not None
            and buffer_frames < self.config.entry_min_buffer_frames
        ):
            tr.last_guard_reason = "warmup"
            self._reset_streak(tr)
            return None

        early = False
        thumb_geo = False
        if motion is not None:
            # One physical stroke must not repeatedly trigger as windows slide.
            if tr.rest_frames >= 3 and tr.stroke.startswith("dynamic_swipe_"):
                tr.stroke = ""
            if tr.stroke == "dynamic_grab_close" and motion.open_hand:
                tr.stroke = ""
            if tr.stroke in ("dynamic_push", "dynamic_pull") and abs(motion.scale_change) < 0.08:
                tr.stroke = ""
            if (
                motion.thumb_pose in THUMB_FINE_TUNE_GESTURES
                and motion.resting
                and (
                    pred.label in IDLE_LABELS
                    or pred.label in ("static_fist", "dynamic_grab_close")
                    or pred.label in THUMB_FINE_TUNE_GESTURES
                )
            ):
                thumb_geo = True
                pred = replace(
                    pred,
                    label=motion.thumb_pose,
                    confidence=max(float(motion.thumb_score), 0.90),
                    is_dynamic=False,
                )
            elif (
                motion.swipe and motion.swipe in pred.probabilities
                and (pred.label == "static_open_palm" or pred.label.startswith("dynamic_swipe_"))
                and pred.label not in IDLE_LABELS
                and self.config.swipe_min_palms is not None
                and motion.travel >= self.config.swipe_min_palms
            ):
                # Score this event by measured path straightness. Leave the
                # model probabilities and displayed classification untouched.
                early = True
                pred = replace(pred, label=motion.swipe, confidence=motion.straightness,
                               is_dynamic=True, swipe_travel_palms=motion.travel)
            blocked = (
                (pred.label.startswith("dynamic_swipe_") and (
                    not motion.open_hand or motion.swipe != pred.label
                ))
                or (pred.label == "static_peace" and not motion.peace)
                or (pred.label in THUMB_FINE_TUNE_GESTURES and (
                    not motion.resting or motion.thumb_pose != pred.label
                ))
                or (pred.label == "static_open_palm" and (
                    tr.rest_frames < 9 or not motion.open_hand
                    or abs(motion.scale_change) > 0.10
                ))
                or (pred.label == "dynamic_push" and (not motion.open_hand or motion.scale_change < 0.20))
                or (pred.label == "dynamic_pull" and (not motion.open_hand or motion.scale_change > -0.20))
                or (pred.label == "dynamic_grab_close" and (not motion.curled or pred.confidence < 0.8))
                or pred.label == tr.stroke
            )
            if blocked:
                self._reset_streak(tr)
                if tr.latched_static_label in THUMB_FINE_TUNE_GESTURES:
                    tr.latched_static_label = ""
                    tr.thumb_repeat_count = 0
                    tr.thumb_last_repeat_ts = 0.0
                return None

        # Legacy Z-axis push/pull gate: retained in model & recognizer, disabled when
        # enable_depth_push_pull is False (default in live server preset).
        if not self.config.enable_depth_push_pull and pred.label in LEGACY_DEPTH_GESTURES:
            self._reset_streak(tr)
            return None

        # Ignore idle/background poses and release any latched static gesture
        # P0-6: dynamic swipes use a lower acceptance bar than static poses
        # Motion alone must never put a static pose on the fast path.
        is_dynamic_pred = pred.label.startswith("dynamic_") or (
            pred.is_dynamic and not pred.label.startswith("static_")
        )

        # Active-zone edge guard: static poses must sit inside the core zone; dynamic swipes
        # may finish past the margin as long as either their origin or current palm is inside.
        palm_xy = getattr(motion, "palm_xy", None) if motion is not None else None
        if palm_xy is not None and self._has_active_zone():
            origin_xy = getattr(motion, "origin_xy", None) if motion is not None else None
            if is_dynamic_pred:
                zone_ok = self._in_active_zone(palm_xy) or (
                    origin_xy is not None and self._in_active_zone(origin_xy)
                )
            else:
                zone_ok = self._in_active_zone(palm_xy)
            if not zone_ok:
                tr.last_guard_reason = "out_of_zone"
                self._reset_streak(tr)
                return None

        # Commit-based half-plane recovery guard: blocks straight reversals, diagonal downward
        # drops, retracting pulls/grabs, and accidental static poses until the hand settles or
        # performs a deliberately fast, wide open-hand reversal.
        if self.config.return_stroke_guard and tr.recovery_active and has_kinematics and motion is not None:
            rec_elapsed = ts - tr.last_dynamic_trigger_ts
            static_holdoff = (
                self.config.recovery_static_holdoff_sec
                if self.config.recovery_static_holdoff_sec is not None
                else 0.45
            )
            opp_window = (
                self.config.recovery_opposite_cooldown_sec
                if self.config.recovery_opposite_cooldown_sec is not None
                else 0.95
            )
            dot_cutoff = (
                self.config.recovery_dot_cutoff
                if self.config.recovery_dot_cutoff is not None
                else 0.25
            )
            speed_ratio = (
                self.config.recovery_rearm_speed_ratio
                if self.config.recovery_rearm_speed_ratio is not None
                else 0.75
            )
            if not is_dynamic_pred:
                if rec_elapsed < static_holdoff:
                    tr.last_guard_reason = "recovering"
                    self._reset_streak(tr)
                    return None
            else:
                if (
                    tr.last_trigger_label.startswith("dynamic_swipe_")
                    and pred.label in ("dynamic_pull", "dynamic_push", "dynamic_grab_close")
                    and rec_elapsed < static_holdoff
                ):
                    tr.last_guard_reason = "recovering"
                    self._reset_streak(tr)
                    return None
                move_vec = motion.move_vec
                assert move_vec is not None
                cur_speed = math.hypot(move_vec[0], move_vec[1])
                cur_dir = (
                    (move_vec[0] / cur_speed, move_vec[1] / cur_speed)
                    if cur_speed > 1e-4
                    else _SWIPE_DIR_VECTORS.get(pred.label)
                )
                if (
                    tr.last_trigger_dir is not None
                    and cur_dir is not None
                    and pred.label != tr.last_trigger_label
                ):
                    dot = (
                        cur_dir[0] * tr.last_trigger_dir[0]
                        + cur_dir[1] * tr.last_trigger_dir[1]
                    )
                    if dot < dot_cutoff and rec_elapsed < opp_window:
                        intentional_fast_reverse = (
                            pred.label.startswith("dynamic_swipe_")
                            and motion.open_hand
                            and rec_elapsed >= 0.35
                            and motion.travel >= 0.50
                            and cur_speed >= speed_ratio * max(tr.last_trigger_speed, 0.45)
                        )
                        if not intentional_fast_reverse:
                            tr.last_guard_reason = "recovering"
                            self._reset_streak(tr)
                            return None

        # Entry neutral holdoff: a hand appearing already shaped as fist/peace/OK must dwell
        # steadily before firing, unless it has already passed through a neutral state.
        if (
            not is_dynamic_pred
            and pred.label != "static_open_palm"
            and pred.label not in IDLE_LABELS
            and motion is not None
            and self.config.entry_static_holdoff_frames is not None
            and not tr.neutral_seen
            and (tr.entry_frames < self.config.entry_static_holdoff_frames or not motion.resting)
        ):
            tr.last_guard_reason = "warmup"
            self._reset_streak(tr)
            return None
        # Exit cooldown after two-hand combos so asymmetric hand lowering never triggers single-hand static poses
        if not is_dynamic_pred and ts < self._two_hand_exit_holdoff_until:
            tr.streak_label = ""
            tr.streak_count = 0
            tr.streak_start_ts = 0.0
            return None
        # Motion/static separation for static_ok_pinch: moving pinch = air-grab rotation, not static OK toggle
        if (
            pred.label == "static_ok_pinch"
            and self.config.dual_conflict_static_dwell_sec is not None
            and (
                (motion is not None and not motion.resting)
                or pred.motion_energy >= OK_PINCH_STATIC_MAX_MOTION_ENERGY
            )
        ):
            tr.streak_label = ""
            tr.streak_count = 0
            tr.streak_start_ts = 0.0
            return None
        travel = getattr(pred, "swipe_travel_palms", None)
        if (
            self.config.swipe_min_palms is not None
            and travel is not None
            and travel < self.config.swipe_min_palms
        ):
            tr.streak_label = ""
            tr.streak_count = 0
            tr.streak_start_ts = 0.0
            return None
        eff_threshold = self.config.confidence_threshold
        if is_dynamic_pred:
            eff_threshold = min(eff_threshold, self.config.dynamic_confidence_threshold)
        is_play_pause_pose = pred.label in PLAY_PAUSE_STATIC_GESTURES
        if is_play_pause_pose and self.config.play_pause_confidence_threshold is not None:
            eff_threshold = max(eff_threshold, float(self.config.play_pause_confidence_threshold))
        if pred.label in IDLE_LABELS or pred.confidence < eff_threshold:
            tr.streak_label = ""
            tr.streak_count = 0
            tr.streak_start_ts = 0.0
            if pred.label in IDLE_LABELS:
                tr.latched_static_label = ""
                tr.thumb_repeat_count = 0
                tr.thumb_last_repeat_ts = 0.0
            return None

        is_thumb_pose = pred.label in THUMB_FINE_TUNE_GESTURES
        # Hold-to-repeat for thumbs-up / thumbs-down (👍 / 👎): once the initial trigger has
        # latched, keeping the pose steady repeats fine-tune steps at a controlled cadence.
        if is_thumb_pose and tr.latched_static_label == pred.label:
            repeat_delay = (
                self.config.thumb_repeat_initial_delay_sec
                if tr.thumb_repeat_count <= 1
                else self.config.thumb_repeat_interval_sec
            )
            if repeat_delay is None or repeat_delay <= 0.0:
                return None
            if (ts - tr.thumb_last_repeat_ts) < float(repeat_delay):
                return None
            if not self._burst_allows(ts):
                return None
            tr.thumb_repeat_count += 1
            tr.thumb_last_repeat_ts = ts
            tr.last_trigger_ts = ts
            tr.last_trigger_label = pred.label
            tr.still_frames = 0
            self._trigger_times.append(ts)
            return {
                "event": "gesture_triggered",
                "hand": hand,
                "gesture": pred.label,
                "confidence_source": "geometry" if thumb_geo else "model",
                "confidence": round(pred.confidence, 4),
                "is_dynamic": False,
                "motion_energy": pred.motion_energy,
                "repeat": tr.thumb_repeat_count - 1,
                "timestamp": round(ts, 3),
            }

        # Suppress immediate opposite-direction return stroke (e.g. swipe_right -> returning hand left).
        # Dynamic gestures get a shorter opposite lock so an intentional reversal is not swallowed.
        if (
            tr.last_trigger_label
            and pred.label == OPPOSITE_GESTURES.get(tr.last_trigger_label)
            and (ts - tr.last_trigger_ts) < self.config.opposite_cooldown_for(is_dynamic_pred)
        ):
            tr.streak_label = ""
            tr.streak_count = 0
            tr.streak_start_ts = 0.0
            return None

        if (
            is_play_pause_pose
            and tr.last_trigger_label in PLAY_PAUSE_STATIC_GESTURES
            and self.config.play_pause_cooldown_sec is not None
            and (ts - tr.last_trigger_ts) < float(self.config.play_pause_cooldown_sec)
        ):
            tr.streak_label = ""
            tr.streak_count = 0
            tr.streak_start_ts = 0.0
            return None

        eff_cooldown = self.config.cooldown_for(is_dynamic_pred)
        if (
            is_thumb_pose
            and tr.last_trigger_label in THUMB_FINE_TUNE_GESTURES
            and pred.label != tr.last_trigger_label
        ):
            eff_cooldown = min(eff_cooldown, THUMB_SWITCH_COOLDOWN_SEC)
        if (ts - tr.last_trigger_ts) < eff_cooldown:
            tr.streak_label = ""
            tr.streak_count = 0
            tr.streak_start_ts = 0.0
            return None

        if pred.label == tr.streak_label:
            tr.streak_count += 1
        else:
            tr.streak_label = pred.label
            tr.streak_count = 1
            tr.streak_start_ts = ts
            if tr.latched_static_label and pred.label != tr.latched_static_label:
                tr.latched_static_label = ""
                tr.thumb_repeat_count = 0
                tr.thumb_last_repeat_ts = 0.0

        required = self.config.required_frames(is_dynamic_pred, pred.confidence)
        if is_play_pause_pose and self.config.play_pause_hold_frames is not None:
            required = max(required, int(self.config.play_pause_hold_frames))
        if is_thumb_pose and self.config.thumb_hold_frames is not None:
            required = max(required, int(self.config.thumb_hold_frames))
        if tr.streak_count < required and not self._fast_path_allows(pred, is_dynamic_pred):
            return None

        if (
            is_thumb_pose
            and self.config.thumb_dwell_sec is not None
            and self.config.thumb_dwell_sec > 0.0
            and (ts - tr.streak_start_ts) < float(self.config.thumb_dwell_sec)
        ):
            return None

        if (
            is_play_pause_pose
            and self.config.play_pause_dwell_sec is not None
            and self.config.play_pause_dwell_sec > 0.0
            and (ts - tr.streak_start_ts) < float(self.config.play_pause_dwell_sec)
        ):
            return None

        dwell_sec = self.config.dual_conflict_static_dwell_sec
        if (
            not is_dynamic_pred
            and dwell_sec is not None
            and dwell_sec > 0.0
            and pred.label in DUAL_CONFLICT_STATIC_GESTURES
            and (ts - tr.streak_start_ts) < dwell_sec
        ):
            return None

        # Defer confirmation during gradual depth changes without losing
        # the pose streak to a brief, noisy scale estimate.
        if motion is not None and pred.label == "static_open_palm" and motion.depth_motion:
            return None

        if not self._burst_allows(ts):
            tr.streak_label = ""
            tr.streak_count = 0
            return None

        is_dynamic_gesture = is_dynamic_pred

        # Static gestures latch until hand leaves or switches pose (avoids spamming F5/Esc)
        if not is_dynamic_gesture and tr.latched_static_label == pred.label:
            return None

        if motion is not None and (pred.label in OPPOSITE_GESTURES or pred.label == "dynamic_grab_close"):
            tr.stroke = pred.label
        if is_dynamic_gesture:
            tr.last_dynamic_trigger_ts = ts
            if self.config.return_stroke_guard and has_kinematics and motion is not None:
                move_vec = motion.move_vec
                assert move_vec is not None
                spd = math.hypot(move_vec[0], move_vec[1])
                tr.recovery_active = True
                tr.recovery_rest_frames = 0
                tr.last_trigger_speed = spd
                tr.last_trigger_dir = _SWIPE_DIR_VECTORS.get(pred.label) or (
                    (move_vec[0] / spd, move_vec[1] / spd) if spd > 1e-4 else None
                )
        tr.last_trigger_ts = ts
        tr.last_trigger_label = pred.label
        tr.still_frames = 0
        tr.streak_count = 0
        tr.streak_start_ts = 0.0
        if not is_dynamic_gesture:
            tr.latched_static_label = pred.label
            if is_thumb_pose:
                tr.thumb_repeat_count = 1
                tr.thumb_last_repeat_ts = ts
            else:
                tr.thumb_repeat_count = 0
                tr.thumb_last_repeat_ts = 0.0
        self._trigger_times.append(ts)

        return {
            "event": "gesture_triggered",
            "hand": hand,
            "gesture": pred.label,
            "confidence_source": "trajectory" if early else ("geometry" if thumb_geo else "model"),
            "confidence": round(pred.confidence, 4),
            "is_dynamic": bool(is_dynamic_gesture),
            "motion_energy": pred.motion_energy,
            "timestamp": round(ts, 3),
        }

    def _fast_path_allows(self, pred: PredictionResult, is_dynamic: bool) -> bool:
        """Allow the first confirmation frame when the model is confident *and* clearly moving.

        This trims one camera frame (~33 ms at 30 fps) off every swipe, but only for
        high-confidence dynamic gestures, so static poses keep their dwell time.
        """
        if not is_dynamic:
            return False
        conf_gate = self.config.fast_path_confidence
        motion_gate = self.config.fast_path_motion
        if conf_gate is None or motion_gate is None:
            return False
        return pred.confidence >= conf_gate and pred.motion_energy >= motion_gate

    def _burst_allows(self, ts: float) -> bool:
        """Rolling one-second cap that stops runaway trigger loops from a stuck label."""
        cap = self.config.max_triggers_per_sec
        if not cap:
            return True
        recent = [t for t in self._trigger_times if ts - t < 1.0]
        self._trigger_times = deque(recent, maxlen=64)
        return len(recent) < int(cap)


BROADCASTER_SEND_TIMEOUT_S: float = 0.5


class EventBroadcaster:
    """Async pub/sub hub broadcasting JSON events with bounded per-subscriber timeout."""

    def __init__(self, send_timeout_s: float = BROADCASTER_SEND_TIMEOUT_S) -> None:
        self._clients: set[WebSocket] = set()
        self._send_timeout_s = max(0.05, float(send_timeout_s))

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
            await asyncio.wait_for(ws.send_json(payload), timeout=self._send_timeout_s)
        except (TimeoutError, asyncio.TimeoutError):
            dead.append(ws)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(ws.close(code=1013), timeout=1.0)
        except Exception:  # noqa: BLE001 - disconnect or broken pipe evicts subscriber
            dead.append(ws)
