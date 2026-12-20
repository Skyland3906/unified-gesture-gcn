"""Fast, dependency-light tests for the P0/P1 additions.

These cover the low-latency event-engine knobs, the continuous pointer stream
(1€ filter + pinch hysteresis), the scenario-profile manager and the latency
monitor. None of them need PyTorch, so they run in a bare virtualenv with only
``pydantic`` / ``pyyaml`` / ``pytest`` installed.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from gesture_gcn.inference.events import (
    DEFAULT_RESPONSIVE_CONFIG,
    ControlConfig,
    GestureEventEngine,
    action_for_gesture,
)
from gesture_gcn.inference.latency import LatencyMonitor
from gesture_gcn.inference.pointer import (
    OneEuroFilter,
    PinchTracker,
    PointerStreamHub,
    PointerTracker,
    pointer_schema,
)
from gesture_gcn.inference.profiles import ProfileManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class StubPrediction:
    """Duck-typed stand-in for ``recognizer.PredictionResult`` (keeps torch out of the tests)."""

    def __init__(
        self,
        label: str,
        confidence: float = 0.95,
        motion_energy: float = 0.0,
        is_dynamic: bool = False,
    ) -> None:
        self.label = label
        self.confidence = confidence
        self.motion_energy = motion_energy
        self.is_dynamic = is_dynamic
        self.latency_ms = 0.0
        self.probabilities: dict[str, float] = {label: confidence}


# --------------------------------------------------------------------- P0 ---
def test_fast_path_fires_on_first_confident_dynamic_frame() -> None:
    engine = GestureEventEngine(ControlConfig(**DEFAULT_RESPONSIVE_CONFIG.model_dump()))
    pred = StubPrediction(
        "dynamic_swipe_left", confidence=0.96, motion_energy=0.31, is_dynamic=True
    )

    evt = engine.process("Right", pred, now=10.0)

    assert evt is not None
    assert evt["gesture"] == "dynamic_swipe_left"
    assert evt["is_dynamic"] is True


def test_fast_path_not_taken_without_motion_or_confidence() -> None:
    engine = GestureEventEngine(ControlConfig(**DEFAULT_RESPONSIVE_CONFIG.model_dump()))
    slow = StubPrediction(
        "dynamic_swipe_right", confidence=0.97, motion_energy=0.01, is_dynamic=True
    )

    assert engine.process("Right", slow, now=20.0) is None
    # While moving briskly it fires on the very next frame
    moving = StubPrediction(
        "dynamic_swipe_right", confidence=0.97, motion_energy=0.4, is_dynamic=True
    )
    assert engine.process("Right", moving, now=20.04) is not None


def test_legacy_defaults_still_require_hold_frames() -> None:
    """The default config must keep the historical 4-frame dwell (backwards compatibility)."""
    engine = GestureEventEngine()
    pred = StubPrediction("static_open_palm", confidence=0.99, is_dynamic=False)

    for i in range(3):
        assert engine.process("Right", pred, now=1.0 + i * 0.03) is None
    assert engine.process("Right", pred, now=1.09) is not None


def test_dynamic_gestures_use_shorter_opposite_cooldown() -> None:
    engine = GestureEventEngine(ControlConfig(**DEFAULT_RESPONSIVE_CONFIG.model_dump()))
    left = StubPrediction("dynamic_swipe_left", confidence=0.95, motion_energy=0.4, is_dynamic=True)
    right = StubPrediction(
        "dynamic_swipe_right", confidence=0.95, motion_energy=0.4, is_dynamic=True
    )

    assert engine.process("Right", left, now=30.0) is not None
    # 0.70 s later the return stroke is still inside the *classic* 1.25 s opposite lock,
    # but the responsive profile allows it at 0.55 s.
    assert engine.process("Right", right, now=30.70) is not None


def test_burst_guard_caps_triggers_per_second() -> None:
    cfg = ControlConfig(
        dynamic_hold_frames=1,
        dynamic_cooldown_sec=0.05,
        dynamic_opposite_cooldown_sec=0.05,
        max_triggers_per_sec=2,
    )
    engine = GestureEventEngine(cfg)
    up = StubPrediction("dynamic_swipe_up", confidence=0.95, motion_energy=0.4, is_dynamic=True)
    down = StubPrediction("dynamic_swipe_down", confidence=0.95, motion_energy=0.4, is_dynamic=True)

    assert engine.process("Right", up, now=40.0) is not None
    assert engine.process("Right", down, now=40.10) is not None
    # Third trigger inside the same rolling second is refused
    assert engine.process("Right", up, now=40.20) is None
    # ... and accepted once the window has moved on
    assert engine.process("Right", up, now=41.20) is not None


def test_action_for_gesture_maps_default_controller_actions() -> None:
    assert action_for_gesture("dynamic_swipe_down") == "ppt_next"
    assert action_for_gesture("combo_two_hand_zoom_in") == "zoom_in"
    assert action_for_gesture("custom_whatever") == "custom_whatever"


def test_legacy_engine_sequence_unchanged() -> None:
    """Mirror of the original debounce/cooldown/latch test, importable without torch."""
    engine = GestureEventEngine(
        ControlConfig(
            enabled=True,
            confidence_threshold=0.75,
            hold_frames=2,
            cooldown_sec=1.0,
            require_left_lock=False,
        )
    )
    push = StubPrediction("dynamic_push", 0.90, 0.15, True)
    peace = StubPrediction("static_peace", 0.90, 0.02, False)
    idle = StubPrediction("static_idle", 0.95, 0.01, False)

    assert engine.process("Right", push, now=10.0) is None
    ev1 = engine.process("Right", push, now=10.05)
    assert ev1 is not None and ev1["gesture"] == "dynamic_push"

    assert engine.process("Right", push, now=10.20) is None
    assert engine.process("Right", push, now=10.25) is None
    assert engine.process("Right", push, now=11.10) is None
    ev2 = engine.process("Right", push, now=11.15)
    assert ev2 is not None and ev2["gesture"] == "dynamic_push"

    assert engine.process("Right", peace, now=12.50) is None
    ev3 = engine.process("Right", peace, now=12.55)
    assert ev3 is not None and ev3["gesture"] == "static_peace"
    assert engine.process("Right", peace, now=15.00) is None
    assert engine.process("Right", peace, now=15.05) is None
    assert engine.process("Right", idle, now=15.10) is None
    assert engine.process("Right", peace, now=15.20) is None
    ev4 = engine.process("Right", peace, now=15.25)
    assert ev4 is not None and ev4["gesture"] == "static_peace"


# --------------------------------------------------------------------- P1 ---
def test_one_euro_filter_smooths_jitter_but_follows_motion() -> None:
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.02)
    t = 0.0
    stable = []
    for i in range(60):
        t += 1 / 30
        noisy = 0.5 + (0.004 if i % 2 else -0.004)
        stable.append(filt(noisy, t))

    jitter = max(stable[-20:]) - min(stable[-20:])
    assert jitter < 0.004, f"resting jitter not attenuated: {jitter}"

    fast = OneEuroFilter(min_cutoff=1.0, beta=6.0)
    t = 0.0
    followed = 0.0
    for step in range(30):
        t += 1 / 30
        followed = fast(0.1 + step * 0.02, t)
    # A fast ramp must be tracked with little lag
    assert abs(followed - (0.1 + 29 * 0.02)) < 0.15


def test_pinch_tracker_hysteresis_and_dwell() -> None:
    tracker = PinchTracker(enter_ratio=0.42, exit_ratio=0.62, dwell_frames=2)

    assert tracker.update(0.40)[0] is False
    assert tracker.update(0.40)[0] is True

    # A single noisy frame inside the hysteresis band keeps the pinch latched
    assert tracker.update(0.50)[0] is True
    # Crossing the release threshold needs two frames before releasing
    assert tracker.update(0.70)[0] is True
    assert tracker.update(0.70)[0] is False

    with pytest.raises(ValueError):
        PinchTracker(enter_ratio=0.6, exit_ratio=0.4)


def _hand(palm_x: float, palm_y: float = 0.5, pinch_ratio: float = 1.4) -> list[list[float]]:
    """Build a synthetic 21-landmark hand with a controllable palm centre and pinch gap."""
    lm = [[0.0, 0.0, 0.0] for _ in range(21)]
    lm[0] = [palm_x, palm_y, 0.0]  # wrist
    lm[9] = [palm_x, palm_y + 0.14, 0.0]  # middle MCP -> palm scale 0.14
    gap = pinch_ratio * 0.14
    lm[4] = [palm_x, palm_y + 0.10, 0.0]  # thumb tip
    lm[8] = [palm_x, palm_y + 0.10 + gap, 0.0]  # index tip
    return lm


def test_pointer_tracker_reports_position_and_pinch() -> None:
    tracker = PointerTracker("Right")
    frame = tracker.update(_hand(0.4), ts=1.0, gesture="static_open_palm")
    assert frame is not None
    assert frame.hand == "Right"
    assert 0.0 <= frame.x <= 1.0 and 0.0 <= frame.y <= 1.0
    assert frame.pinching is False

    for i in range(4):
        tight = tracker.update(_hand(0.4, pinch_ratio=0.2), ts=1.0 + (i + 1) / 30)

    assert tight is not None and tight.pinching is True
    assert tight.strength > 0.9


def test_pointer_hub_isolates_connections() -> None:
    hub = PointerStreamHub()
    a = hub.update("connA:Right", "Right", _hand(0.2), ts=2.0)
    b = hub.update("connB:Left", "Left", _hand(0.8), ts=2.0)

    assert a is not None and b is not None
    assert a["hand"] == "Right" and b["hand"] == "Left"
    assert abs(a["x"] - 0.2) < 0.05 and abs(b["x"] - 0.8) < 0.05
    assert len(hub.keys()) == 2

    hub.reset("connA:")
    assert hub.keys() == ["connB:Left"]


def test_pointer_schema_documents_endpoint() -> None:
    schema = pointer_schema()
    assert schema["ws_endpoint"] == "/ws/pointer"
    assert "pinching" in schema["fields"]
    assert "xa,ya" in schema["fields"]
    assert "anticipation" in schema["filters"]


def test_pointer_anticipation_is_idle_safe_under_noise() -> None:
    """Deadzone must prevent velocity anticipation from amplifying resting sensor noise."""
    import random

    rng = random.Random(42)
    tracker = PointerTracker("Right", predict_horizon_ms=30.0)
    leaks: list[float] = []
    xs: list[float] = []
    for i in range(60):
        jitter = rng.gauss(0.0, 0.0025)
        fr = tracker.update(_hand(0.50 + jitter), ts=10.0 + i / 30.0)
        assert fr is not None and fr.xa is not None and fr.ya is not None
        xs.append(fr.xa)
        leaks.append(abs(fr.xa - fr.x))

    # After filter warm-up, filtered frame-to-frame steps stay inside the 0.002 deadzone
    assert max(leaks[15:]) == 0.0
    assert max(xs[15:]) - min(xs[15:]) < 0.008


def test_pointer_anticipation_leads_sweep_and_clamps_speed() -> None:
    """During active motion xa leads x toward the sweep target while staying bounded in [0, 1]."""
    base_tracker = PointerTracker("Right", predict_horizon_ms=0.0)
    lead_tracker = PointerTracker("Right", predict_horizon_ms=30.0)
    errs_base: list[float] = []
    errs_lead: list[float] = []
    for i in range(25):
        target = 0.20 + 0.020 * i
        lms = _hand(target)
        t = 50.0 + i / 30.0
        fb = base_tracker.update(lms, ts=t)
        fl = lead_tracker.update(lms, ts=t)
        assert fb is not None and fl is not None and fl.xa is not None
        if i >= 5:
            errs_base.append(abs(target - fb.x))
            errs_lead.append(abs(target - fl.xa))
            assert fl.xa > fl.x

    assert sum(errs_lead) < sum(errs_base)

    # Extreme jump must respect predict_max_speed and [0, 1] clamping
    jump = lead_tracker.update(_hand(0.99), ts=50.0 + 25 / 30.0)
    assert jump is not None and jump.xa is not None
    assert 0.0 <= jump.xa <= 1.0


# ------------------------------------------------------------------ profiles ---
def test_profiles_load_from_repo_config() -> None:
    manager = ProfileManager.from_file(PROJECT_ROOT / "configs" / "profiles.yaml")
    ids = [p.id for p in manager.list()]
    assert ids == ["ppt", "science", "idle"]


def test_profile_auto_resolution_and_action_gating() -> None:
    manager = ProfileManager.from_file(PROJECT_ROOT / "configs" / "profiles.yaml")

    assert manager.resolve_auto("POWERPNT.EXE", "第三章 简单电路.pptx") == "ppt"
    assert manager.resolve_auto("chrome.exe", "太阳系互动实验室") == "science"
    assert manager.resolve_auto("notepad.exe", "无标题") is None

    manager.activate("science")
    assert manager.allows_action("ppt_next") is False
    assert manager.allows_action("zoom_in") is False
    assert manager.allows_action("scene.light_up") is True

    manager.activate("idle")
    assert manager.allows_action("anything") is False

    manager.activate("ppt")
    assert manager.allows_action("ppt_next") is True

    with pytest.raises(KeyError):
        manager.activate("does-not-exist")


def test_default_profiles_are_usable_without_yaml() -> None:
    manager = ProfileManager.default()
    assert manager.active_id == "ppt"
    assert manager.get("idle") is not None
    assert manager.snapshot()["active_profile"]["id"] == "ppt"


# ------------------------------------------------------------------- latency ---
def test_latency_monitor_percentiles_and_budget() -> None:
    monitor = LatencyMonitor(capacity=100)
    for value in range(1, 101):
        monitor.record("infer", float(value))

    snap = monitor.snapshot()
    stats = snap["stages"]["infer"]
    assert stats["count"] == 100
    assert math.isclose(stats["p50"], 50.5, abs_tol=1.0)
    assert stats["p95"] >= 95.0
    assert stats["max"] == 100.0
    assert snap["budget_ms"]["target_p95"] == 300.0

    monitor.record("infer", float("nan"))  # ignored
    assert monitor.snapshot()["stages"]["infer"]["count"] == 100

    monitor.reset()
    assert monitor.snapshot()["stages"]["infer"]["count"] == 0


def test_swipe_travel_blocks_drift_before_fast_path() -> None:
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    swipe = StubPrediction("dynamic_swipe_right", 0.99, 0.3, True)
    for step in range(10):
        swipe.swipe_travel_palms = 0.22
        assert engine.process("Right", swipe, now=20.0 + step / 30) is None
    swipe.swipe_travel_palms = 0.65
    assert engine.process("Right", swipe, now=21.0) is not None


def test_moving_static_pose_keeps_static_dwell() -> None:
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    peace = StubPrediction("static_peace", 0.99, 0.3, True)
    assert all(engine.process("Right", peace, now=30.0 + i / 30) is None for i in range(3))
    assert engine.process("Right", peace, now=30.1) is not None


def test_tiered_confirmation_blocks_2frame_mid_confidence_spikes() -> None:
    """Mid-confidence (0.65..0.88) dynamic spikes of 2 frames must be blocked while >=0.88 fires in 2."""
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    idle = StubPrediction("static_idle", 0.95, 0.0, False)
    spike_mid = StubPrediction("dynamic_swipe_right", 0.80, 0.12, True)
    spike_mid.swipe_travel_palms = 0.55

    # 39 injected 2-frame spikes over 60 seconds -> 0 false triggers
    false_triggers = 0
    for k in range(39):
        t_base = 100.0 + k * 1.5
        if engine.process("Right", spike_mid, now=t_base) is not None:
            false_triggers += 1
        if engine.process("Right", spike_mid, now=t_base + 1 / 30) is not None:
            false_triggers += 1
        engine.process("Right", idle, now=t_base + 2 / 30)
    assert false_triggers == 0

    # Sustained 3-frame mid-confidence stroke still fires on frame 3
    assert engine.process("Right", spike_mid, now=200.0) is None
    assert engine.process("Right", spike_mid, now=200.0 + 1 / 30) is None
    fired_mid = engine.process("Right", spike_mid, now=200.0 + 2 / 30)
    assert fired_mid is not None and fired_mid["gesture"] == "dynamic_swipe_right"

    # High-confidence (>=0.88) non-fast-path stroke fires in 2 frames
    high_slow = StubPrediction("dynamic_swipe_left", 0.90, 0.12, True)
    high_slow.swipe_travel_palms = 0.55
    assert engine.process("Right", high_slow, now=205.0) is None
    fired_high = engine.process("Right", high_slow, now=205.0 + 1 / 30)
    assert fired_high is not None and fired_high["gesture"] == "dynamic_swipe_left"


def test_latency_requires_paired_observations() -> None:
    monitor = LatencyMonitor(capacity=2)
    for stage in ("capture_to_server", "infer", "decision", "broadcast", "actuation"):
        monitor.record(stage, 50)
    assert monitor.snapshot()["budget_ms"]["measured_p95"] is None
    for ms in (1000, 30, 50):
        monitor.record("frame_to_key", ms)
    assert monitor.snapshot()["budget_ms"]["measured_p95"] == 49
    monitor.reset()
    assert monitor.snapshot()["budget_ms"]["measured_p95"] is None
