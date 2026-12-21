"""Regression tests for gentle false-trigger guards (return-stroke, entry warmup, edge zone)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from gesture_gcn.config import ModelConfig
from gesture_gcn.data.skeleton import get_skeleton_spec
from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.inference.events import DEFAULT_RESPONSIVE_CONFIG, GestureEventEngine
from gesture_gcn.inference.motion import HandMotion, measure_motion
from gesture_gcn.inference.recognizer import GestureRecognizer, PredictionResult
from gesture_gcn.models.network import UnifiedGestureGCN
from gesture_gcn.web.app import create_app


def _make_motion(
    *,
    resting: bool = False,
    open_hand: bool = True,
    peace: bool = False,
    curled: bool = False,
    swipe: str | None = None,
    travel: float = 0.0,
    straightness: float = 0.95,
    palm_xy: tuple[float, float] = (0.50, 0.50),
    origin_xy: tuple[float, float] = (0.50, 0.50),
    move_vec: tuple[float, float] = (0.0, 0.0),
    palm_scale: float = 0.14,
) -> HandMotion:
    return HandMotion(
        resting=resting,
        open_hand=open_hand,
        scale_change=0.0,
        peace=peace,
        curled=curled,
        swipe=swipe,
        travel=travel,
        straightness=straightness,
        depth_motion=False,
        palm_xy=palm_xy,
        origin_xy=origin_xy,
        move_vec=move_vec,
        palm_scale=palm_scale,
    )


def _pred(label: str, conf: float, energy: float, is_dyn: bool, motion: HandMotion) -> PredictionResult:
    return PredictionResult(
        label=label,
        confidence=conf,
        probabilities={label: conf},
        motion_energy=energy,
        is_dynamic=is_dyn,
        latency_ms=1.0,
        swipe_travel_palms=motion.travel if label.startswith("dynamic_swipe_") else None,
        motion=motion,
    )


def test_measure_motion_populates_kinematic_metadata() -> None:
    seq = torch.zeros(3, 16, 21)
    seq[1, :, 9] = -0.14
    seq[0, :, :] = torch.linspace(0.60, 0.40, 16)[:, None]
    for tip in (8, 12, 16, 20):
        seq[1, :, tip] = -0.26
    seq[0, :, 4] = seq[0, :, 0] - 0.10
    seq[1, :, 4] = -0.12
    m = measure_motion(seq)
    assert m is not None
    assert m.palm_xy is not None and m.origin_xy is not None and m.move_vec is not None
    assert m.move_vec[0] < -0.5  # moving screen-right (-x)
    assert m.palm_scale == 0.14 or abs(m.palm_scale - 0.14) < 1e-4


def test_swipe_guard_only_updates_on_commit_and_survives_brief_pause() -> None:
    spec = get_skeleton_spec("mediapipe_21")
    pre = SkeletonPreprocessor(spec, use_bone_fusion=True, use_velocity=True)
    labels = ["dynamic_swipe_left", "dynamic_swipe_right", "static_open_palm", "static_idle"]
    model = UnifiedGestureGCN(ModelConfig(num_classes=len(labels), channels=[16, 16], num_groups=4), spec, 9)
    rec = GestureRecognizer(model, pre, labels, torch.device("cpu"), optimize_inference=False)

    seq = torch.zeros(3, 24, 21)
    seq[1, :, 9] = -0.14
    seq[0, :, :] = torch.linspace(0.65, 0.35, 24)[:, None]
    for tip in (8, 12, 16, 20):
        seq[1, :, tip] = -0.28
    rec.predict_batch({"conn:Right": seq}, frame_time=10.0)
    assert "conn:Right" not in rec._swipe_guard

    rec.commit_trigger("conn:Right", "dynamic_swipe_right", now=10.0)
    assert rec._swipe_guard["conn:Right"][0] == "dynamic_swipe_right"

    # Five stationary frames must NOT prematurely clear the guard.
    uniform = torch.full((len(labels),), 1.0 / len(labels))
    for i in range(5):
        rec._apply_kinematic_prior(seq, uniform, 0.01, hand="conn:Right", now=10.04 + i * 0.03)
    assert "conn:Right" in rec._swipe_guard
    # After 10 stationary frames total, the guard clears cleanly.
    for i in range(5):
        rec._apply_kinematic_prior(seq, uniform, 0.01, hand="conn:Right", now=10.20 + i * 0.03)
    assert "conn:Right" not in rec._swipe_guard


def test_return_stroke_blocks_pause_retract_diagonal_drop_pull_and_static() -> None:
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    right_m = _make_motion(
        swipe="dynamic_swipe_right",
        travel=0.75,
        straightness=0.98,
        palm_xy=(0.45, 0.50),
        origin_xy=(0.56, 0.50),
        move_vec=(-0.90, 0.0),
    )
    right_p = _pred("dynamic_swipe_right", 0.96, 0.28, True, right_m)
    evt = engine.process("Right", right_p, now=10.0, buffer_frames=12)
    assert evt is not None and evt["gesture"] == "dynamic_swipe_right"

    # 1. Brief 6-frame pause (~0.20 s) must NOT unlock recovery.
    pause_m = _make_motion(resting=True, palm_xy=(0.45, 0.50), origin_xy=(0.45, 0.50), move_vec=(0.0, 0.0))
    pause_p = _pred("static_idle", 0.90, 0.01, False, pause_m)
    for i in range(6):
        assert engine.process("Right", pause_p, now=10.03 + i * 0.033, buffer_frames=12) is None

    # 2. Slow left retraction at +0.70 s (> legacy 0.55 s) is still blocked.
    slow_ret_m = _make_motion(
        swipe="dynamic_swipe_left",
        travel=0.55,
        straightness=0.96,
        palm_xy=(0.52, 0.50),
        origin_xy=(0.45, 0.50),
        move_vec=(0.55, 0.0),
    )
    slow_ret_p = _pred("dynamic_swipe_left", 0.96, 0.22, True, slow_ret_m)
    assert engine.process("Right", slow_ret_p, now=10.70, buffer_frames=12) is None

    # 3. Diagonal downward arm drop (swipe_down after swipe_right) is also blocked.
    drop_m = _make_motion(
        swipe="dynamic_swipe_down",
        travel=0.60,
        straightness=0.95,
        palm_xy=(0.49, 0.58),
        origin_xy=(0.45, 0.50),
        move_vec=(0.25, 0.55),
    )
    drop_p = _pred("dynamic_swipe_down", 0.96, 0.24, True, drop_m)
    assert engine.process("Right", drop_p, now=10.75, buffer_frames=12) is None

    # 4. Pull and static fist right after dynamic swipe are blocked within static holdoff.
    engine2 = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    assert engine2.process("Right", right_p, now=20.0, buffer_frames=12) is not None
    pull_m = replace(_make_motion(move_vec=(0.2, 0.1)), scale_change=-0.35)
    pull_p = _pred("dynamic_pull", 0.96, 0.22, True, pull_m)
    assert engine2.process("Right", pull_p, now=20.30, buffer_frames=12) is None
    fist_p = _pred("static_fist", 0.95, 0.02, False, _make_motion(resting=True, open_hand=False, curled=True))
    for i in range(4):
        assert engine2.process("Right", fist_p, now=20.28 + i * 0.03, buffer_frames=12) is None

    # 5. Intentional fast wide open-hand reversal DOES fire after >= 0.35 s.
    engine3 = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    assert engine3.process("Right", right_p, now=30.0, buffer_frames=12) is not None
    fast_rev_m = _make_motion(
        swipe="dynamic_swipe_left",
        travel=0.70,
        straightness=0.98,
        palm_xy=(0.58, 0.50),
        origin_xy=(0.45, 0.50),
        move_vec=(0.85, 0.0),
    )
    fast_rev_p = _pred("dynamic_swipe_left", 0.97, 0.30, True, fast_rev_m)
    rev_evt = engine3.process("Right", fast_rev_p, now=30.60, buffer_frames=12)
    assert rev_evt is not None and rev_evt["gesture"] == "dynamic_swipe_left"


def test_entry_buffer_warmup_and_neutral_rearm() -> None:
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    right_m = _make_motion(
        swipe="dynamic_swipe_right",
        travel=0.70,
        straightness=0.99,
        move_vec=(-0.80, 0.0),
    )
    right_p = _pred("dynamic_swipe_right", 0.98, 0.30, True, right_m)
    for bf in range(1, 6):
        assert engine.process("Right", right_p, now=1.0 + bf * 0.03, buffer_frames=bf) is None
    assert engine.process("Right", right_p, now=1.20, buffer_frames=6)["gesture"] == "dynamic_swipe_right"

    # Entering frame already forming static_peace waits until entry_static_holdoff_frames (12) + hold.
    engine_s = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    peace_m = _make_motion(resting=True, open_hand=False, peace=True)
    peace_p = _pred("static_peace", 0.95, 0.01, False, peace_m)
    for f in range(1, 12):
        assert engine_s.process("Right", peace_p, now=5.0 + f * 0.03, buffer_frames=max(6, f)) is None
    fired = None
    for f in range(12, 18):
        ev = engine_s.process("Right", peace_p, now=5.0 + f * 0.03, buffer_frames=f)
        if ev is not None:
            fired = ev
            break
    assert fired is not None and fired["gesture"] == "static_peace"

    # After seeing a neutral idle frame, static_peace fires with normal hold_frames=4.
    engine_n = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    idle_p = _pred("static_idle", 0.95, 0.01, False, _make_motion(resting=True))
    assert engine_n.process("Right", idle_p, now=8.0, buffer_frames=6) is None
    for i in range(3):
        assert engine_n.process("Right", peace_p, now=8.05 + i * 0.03, buffer_frames=8 + i) is None
    assert engine_n.process("Right", peace_p, now=8.14, buffer_frames=11)["gesture"] == "static_peace"


def test_active_zone_edge_guard() -> None:
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    # Bottom edge and side margins block accidental resting poses.
    for xy in ((0.50, 0.90), (0.04, 0.50), (0.96, 0.50), (0.50, 0.02)):
        m = _make_motion(resting=True, open_hand=False, peace=True, palm_xy=xy, origin_xy=xy)
        p = _pred("static_peace", 0.95, 0.01, False, m)
        for i in range(20):
            assert engine.process("Right", p, now=1.0 + i * 0.03, buffer_frames=12) is None

    # A deliberate swipe starting inside the zone and finishing past the edge still triggers.
    swipe_m = _make_motion(
        swipe="dynamic_swipe_right",
        travel=0.75,
        straightness=0.98,
        palm_xy=(0.04, 0.50),
        origin_xy=(0.50, 0.50),
        move_vec=(-0.90, 0.0),
    )
    swipe_p = _pred("dynamic_swipe_right", 0.97, 0.30, True, swipe_m)
    evt = engine.process("Right", swipe_p, now=5.0, buffer_frames=12)
    assert evt is not None and evt["gesture"] == "dynamic_swipe_right"


def test_frontend_defaults_and_reset_thresholds() -> None:
    static_dir = Path(__file__).resolve().parents[1] / "src/gesture_gcn/web/static"
    ws_js = (static_dir / "studio-ws.js").read_text(encoding="utf-8")
    roi_js = (static_dir / "studio-roi.js").read_text(encoding="utf-8")
    assert "hold_frames: 4," in ws_js
    assert "if (state.handMissFrames[side] === 10) resetHand(side);" in roi_js
    assert "HAND_CONFIRM_FRAMES - 1" in roi_js
    # syncControlConfig must only push checkbox fields instead of overwriting server hold_frames.
    sync_block = ws_js.split("async function syncControlConfig()", 1)[1].split("// ---- Status", 1)[0]
    assert "hold_frames:" not in sync_block
    assert "confidence_threshold:" not in sync_block
    assert "cooldown_sec:" not in sync_block


def test_play_pause_static_poses_require_stricter_hold_and_cooldown() -> None:
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    # Warm up past entry_min_buffer_frames and mark neutral seen via resting idle.
    idle_p = _pred("static_idle", 0.95, 0.01, False, _make_motion(resting=True))
    assert engine.process("Right", idle_p, now=1.0, buffer_frames=8) is None

    # Mid-confidence fist (0.80 < 0.86) never triggers toggle_play.
    low_fist = _pred("static_fist", 0.80, 0.01, False, _make_motion(resting=True, open_hand=False, curled=True))
    for i in range(15):
        assert engine.process("Right", low_fist, now=2.0 + i * 0.05, buffer_frames=10 + i) is None

    # High-confidence fist must hold >= 8 frames AND >= 0.45 s.
    hi_fist = _pred("static_fist", 0.94, 0.01, False, _make_motion(resting=True, open_hand=False, curled=True))
    for i in range(7):
        assert engine.process("Right", hi_fist, now=5.0 + i * 0.08, buffer_frames=20 + i) is None
    fired_fist = engine.process("Right", hi_fist, now=5.0 + 7 * 0.08, buffer_frames=27)
    assert fired_fist is not None and fired_fist["gesture"] == "static_fist"

    # Switching straight to open palm inside 1.20 s cooldown is suppressed.
    hi_palm = _pred("static_open_palm", 0.95, 0.01, False, _make_motion(resting=True, open_hand=True))
    # Prime rest_frames >= 9 first (all inside the cooldown window).
    for i in range(10):
        assert engine.process("Right", hi_palm, now=5.70 + i * 0.05, buffer_frames=30 + i) is None

    # After cooldown expires (> 6.76 s), steady open palm fires after >= 8 frames and >= 0.45 s.
    fired_palm = None
    for i in range(12):
        ev = engine.process("Right", hi_palm, now=6.90 + i * 0.07, buffer_frames=40 + i)
        if ev is not None:
            fired_palm = ev
            break
    assert fired_palm is not None and fired_palm["gesture"] == "static_open_palm"


def test_control_config_api_supports_gentle_guard_fields(tmp_path: Path) -> None:
    app = create_app(
        checkpoint_path=Path(__file__).resolve().parents[1] / "checkpoints/unified_gesture_gcn.pt",
        custom_store_path=tmp_path / "custom.json",
        custom_registry_path=tmp_path / "registry.json",
    )
    client = TestClient(app)
    cfg = client.get("/api/control/config").json()
    assert cfg["return_stroke_guard"] is True
    assert cfg["entry_min_buffer_frames"] == 6
    assert cfg["active_zone_margin_bottom"] == 0.16
    updated = client.post("/api/control/config", json={"active_zone_margin_bottom": None}).json()
    assert updated["active_zone_margin_bottom"] is None
    assert updated["return_stroke_guard"] is True
