"""Unit tests for thumbs-up/down (👍/👎) fine_tune detection, hold-to-repeat, and legacy Z-axis gating."""

from __future__ import annotations

import math

import torch

from gesture_gcn.inference.actions import translate_gesture_event
from gesture_gcn.inference.events import (
    DEFAULT_RESPONSIVE_CONFIG,
    GestureEventEngine,
)
from gesture_gcn.inference.motion import HandMotion, measure_motion
from gesture_gcn.inference.recognizer import PredictionResult
from gesture_gcn.overlay.manager import OverlayStateHub, gesture_display_zh


def _side_thumb_pts(direction: str = "up") -> dict[int, tuple[float, float]]:
    """Realistic side-view thumbs-up / thumbs-down landmarks in palm units (+y upward)."""
    base: dict[int, tuple[float, float]] = {
        0: (0.00, 0.00),
        1: (0.20, 0.25),
        2: (0.35, 0.55),
        3: (0.40, 0.90),
        4: (0.42, 1.25),
        5: (0.85, 0.30),
        6: (1.05, 0.25),
        7: (0.82, 0.18),
        8: (0.65, 0.15),
        9: (0.95, 0.00),
        10: (1.12, -0.02),
        11: (0.85, -0.05),
        12: (0.65, -0.06),
        13: (0.90, -0.25),
        14: (1.05, -0.27),
        15: (0.80, -0.26),
        16: (0.62, -0.24),
        17: (0.78, -0.48),
        18: (0.92, -0.48),
        19: (0.72, -0.44),
        20: (0.58, -0.40),
    }
    if direction == "down":
        return {j: (x, -y) for j, (x, y) in base.items()}
    if direction == "horizontal":
        # Rotate 90 deg so thumb points horizontally (should NOT trigger up/down)
        return {j: (y, -x) for j, (x, y) in base.items()}
    return base


def _to_seq(
    pts: dict[int, tuple[float, float]],
    *,
    seq_len: int = 24,
    scale: float = 0.14,
    offset: tuple[float, float] = (0.48, 0.52),
    angle_deg: float = 0.0,
) -> torch.Tensor:
    cos_a = math.cos(math.radians(angle_deg))
    sin_a = math.sin(math.radians(angle_deg))
    seq = torch.zeros(3, seq_len, 21, dtype=torch.float32)
    for j, (x, y) in pts.items():
        rx = x * cos_a - y * sin_a
        ry = x * sin_a + y * cos_a
        seq[0, :, j] = rx * scale + offset[0]
        seq[1, :, j] = -ry * scale + offset[1]
    return seq


def test_measure_motion_detects_thumb_up_and_down_across_distances() -> None:
    for scale in (0.24, 0.13, 0.068):  # 0.5m, 1.5m, 2.5m
        m_up = measure_motion(_to_seq(_side_thumb_pts("up"), scale=scale))
        assert m_up is not None
        assert m_up.resting is True
        assert m_up.thumb_pose == "static_thumb_up"
        assert m_up.thumb_score >= 0.88

        m_down = measure_motion(_to_seq(_side_thumb_pts("down"), scale=scale))
        assert m_down is not None
        assert m_down.resting is True
        assert m_down.thumb_pose == "static_thumb_down"
        assert m_down.thumb_score >= 0.88


def test_measure_motion_rejects_fist_bent_horizontal_and_extended_fingers() -> None:
    # 1. Horizontal thumb (rotated 90 deg) must be rejected
    m_horiz = measure_motion(_to_seq(_side_thumb_pts("horizontal")))
    assert m_horiz is not None and m_horiz.thumb_pose is None

    # 2. Tight fist with thumb tucked against index MCP/PIP must be rejected
    fist_pts = _side_thumb_pts("up")
    fist_pts[2] = (0.45, 0.28)
    fist_pts[3] = (0.65, 0.30)
    fist_pts[4] = (0.78, 0.30)  # resting against index MCP (0.85, 0.30)
    m_fist = measure_motion(_to_seq(fist_pts))
    assert m_fist is not None and m_fist.thumb_pose is None

    # 3. Bent/folded thumb must be rejected
    bent_pts = _side_thumb_pts("up")
    bent_pts[2] = (0.35, 0.55)
    bent_pts[3] = (0.55, 0.85)
    bent_pts[4] = (0.20, 0.65)
    m_bent = measure_motion(_to_seq(bent_pts))
    assert m_bent is not None and m_bent.thumb_pose is None

    # 4. Extended index finger alongside thumb (L-shape / pointing) must be rejected
    l_pts = _side_thumb_pts("up")
    l_pts[6] = (1.45, 0.32)
    l_pts[7] = (1.95, 0.34)
    l_pts[8] = (2.35, 0.36)
    m_l = measure_motion(_to_seq(l_pts))
    assert m_l is not None and m_l.thumb_pose is None


def test_thumb_hold_to_repeat_and_quick_reversal_in_event_engine() -> None:
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())

    idle_m = HandMotion(
        resting=True,
        open_hand=True,
        scale_change=0.0,
        peace=False,
        curled=False,
        palm_xy=(0.50, 0.50),
        origin_xy=(0.50, 0.50),
        move_vec=(0.0, 0.0),
        palm_scale=0.14,
    )
    idle_p = PredictionResult("static_idle", 0.90, {"static_idle": 0.90}, 0.01, False, 3.0, motion=idle_m)
    # Seed neutral state after hand enters frame
    for i in range(6):
        assert engine.process("Right", idle_p, now=1.0 + i * 0.03, buffer_frames=i + 1) is None

    up_m = HandMotion(
        resting=True,
        open_hand=False,
        scale_change=0.0,
        peace=False,
        curled=True,
        palm_xy=(0.50, 0.50),
        origin_xy=(0.50, 0.50),
        move_vec=(0.0, 0.0),
        palm_scale=0.14,
        thumb_pose="static_thumb_up",
        thumb_score=0.95,
    )
    # Neural recognizer maps thumbs-up to static_idle (OOD); event engine promotes via geometry.
    up_p = PredictionResult("static_idle", 0.70, {"static_idle": 0.70}, 0.01, False, 3.0, motion=up_m)

    # Hold steadily for 1.8 seconds at ~25 fps -> initial trigger + hold-to-repeat ticks
    fired: list[tuple[float, dict]] = []
    t = 2.0
    while t <= 3.80:
        ev = engine.process("Right", up_p, now=t, buffer_frames=24)
        if ev is not None:
            fired.append((round(t, 2), ev))
        t += 0.04

    assert len(fired) >= 3, fired
    assert all(ev["gesture"] == "static_thumb_up" for _, ev in fired)
    assert fired[0][1]["confidence_source"] == "geometry"
    # Initial dwell >= 0.22s, first repeat >= 0.55s after initial, subsequent repeats >= 0.42s
    assert fired[0][0] >= 2.22
    assert fired[1][0] - fired[0][0] >= 0.54
    assert fired[2][0] - fired[1][0] >= 0.41

    # Translating the first event produces semantic fine_tune +1
    act = translate_gesture_event(fired[0][1])
    assert act is not None
    assert act["action"] == "fine_tune"
    assert act["params"] == {"delta": 1}
    assert act["source_gesture_zh"] == "大拇指向上"

    # Flipping directly from 👍 to 👎 reverses promptly without long opposite lock
    down_m = HandMotion(
        resting=True,
        open_hand=False,
        scale_change=0.0,
        peace=False,
        curled=True,
        palm_xy=(0.50, 0.50),
        origin_xy=(0.50, 0.50),
        move_vec=(0.0, 0.0),
        palm_scale=0.14,
        thumb_pose="static_thumb_down",
        thumb_score=0.94,
    )
    down_p = PredictionResult("static_idle", 0.70, {"static_idle": 0.70}, 0.01, False, 3.0, motion=down_m)

    rev_ev = None
    t_rev = fired[-1][0] + 0.05
    while t_rev <= fired[-1][0] + 0.90:
        ev = engine.process("Right", down_p, now=t_rev, buffer_frames=24)
        if ev is not None:
            rev_ev = ev
            break
        t_rev += 0.04
    assert rev_ev is not None
    assert rev_ev["gesture"] == "static_thumb_down"
    act_down = translate_gesture_event(rev_ev)
    assert act_down is not None and act_down["action"] == "fine_tune" and act_down["params"] == {"delta": -1}


def test_legacy_depth_push_pull_disabled_by_default_in_live_preset_and_reenableable() -> None:
    assert DEFAULT_RESPONSIVE_CONFIG.enable_depth_push_pull is False
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())

    push_m = HandMotion(
        resting=False,
        open_hand=True,
        scale_change=0.35,
        peace=False,
        curled=False,
        depth_motion=True,
        palm_xy=(0.50, 0.50),
        origin_xy=(0.50, 0.50),
        move_vec=(0.0, 0.0),
        palm_scale=0.16,
    )
    push_p = PredictionResult("dynamic_push", 0.96, {"dynamic_push": 0.96}, 0.22, True, 3.0, motion=push_m)
    for i in range(6):
        assert engine.process("Right", push_p, now=5.0 + i * 0.03, buffer_frames=24) is None

    # Explicitly re-enabling enable_depth_push_pull restores Z-axis triggering
    enabled_cfg = DEFAULT_RESPONSIVE_CONFIG.model_copy(update={"enable_depth_push_pull": True})
    engine2 = GestureEventEngine(enabled_cfg)
    ev = None
    for i in range(4):
        ev = engine2.process("Right", push_p, now=5.0 + i * 0.03, buffer_frames=24)
        if ev is not None:
            break
    assert ev is not None and ev["gesture"] == "dynamic_push"


def test_overlay_displays_thumb_fine_tune_labels() -> None:
    hub = OverlayStateHub(control_enabled=True)
    assert gesture_display_zh("static_thumb_up") == "拇指↑"
    assert gesture_display_zh("static_thumb_down") == "拇指↓"
    assert hub.resolve_function_zh("Right", "static_thumb_up") == "微调+"
    assert hub.resolve_function_zh("Right", "static_thumb_down") == "微调-"
