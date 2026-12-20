"""Reproducible quantitative benchmark suite for Unified Gesture GCN.

Measures three defense-ready metrics on deterministic synthetic suites (and optional real
recorded clips from Web Studio):
1. False Trigger Rate (triggers / minute) on natural-speech / non-target interference streams
   — comparing Raw GCN Baseline vs Full Optimized Pipeline (kinematic prior + OOD/non-fist
   guards + debounced GestureEventEngine).
2. End-to-End Response Latency (ms: mean, P50, P95, P99) across single-hand inference,
   batched dual-hand inference, event engine, WebSocket /ws/predict -> /ws/events round-trip,
   and dynamic swipe trigger onset latency.
3. Multi-Distance Recognition Accuracy across 0.5m (desktop), 1.5m (podium), and 2.5m
   (classroom) hand scale & landmark noise profiles.
"""

from __future__ import annotations

import json
import math
import platform
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from gesture_gcn.inference.buffer import SlidingWindowBuffer
from gesture_gcn.inference.events import (
    DEFAULT_RESPONSIVE_CONFIG,
    ControlConfig,
    GestureEventEngine,
)
from gesture_gcn.inference.pointer import PointerTracker
from gesture_gcn.inference.recognizer import IDLE_LABELS, GestureRecognizer, PredictionResult

# MediaPipe 21-joint canonical open-hand template in palm units (wrist at origin, +y fingers).
BASE_HAND: dict[int, tuple[float, float]] = {
    0: (0.00, 0.00),
    1: (0.30, 0.28),
    2: (0.45, 0.58),
    3: (0.42, 0.86),
    4: (0.36, 1.08),
    5: (0.25, 1.00),
    6: (0.28, 1.70),
    7: (0.30, 2.20),
    8: (0.32, 2.60),
    9: (0.05, 1.05),
    10: (0.05, 1.85),
    11: (0.05, 2.45),
    12: (0.05, 2.90),
    13: (-0.15, 1.00),
    14: (-0.15, 1.75),
    15: (-0.15, 2.30),
    16: (-0.15, 2.70),
    17: (-0.35, 0.95),
    18: (-0.38, 1.50),
    19: (-0.40, 1.90),
    20: (-0.42, 2.20),
}

FINGER_CHAINS: dict[str, tuple[int, int, int, int]] = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

CURLED_TIPS: dict[str, tuple[float, float]] = {
    "index": (0.02, 1.02),
    "middle": (0.00, 1.00),
    "ring": (-0.10, 1.02),
    "pinky": (-0.28, 1.05),
}

# Distance simulation tiers aligned with real webcam / classroom geometry (normalized [0, 1] coords)
DISTANCE_TIERS: dict[str, dict[str, Any]] = {
    "0.5m": {
        "label_zh": "0.5m（近距桌面）",
        "scale_range": (0.21, 0.27),
        "noise_std": 0.0015,
        "swipe_amp_range": (0.20, 0.30),
    },
    "1.5m": {
        "label_zh": "1.5m（标准讲台）",
        "scale_range": (0.105, 0.145),
        "noise_std": 0.0032,
        "swipe_amp_range": (0.13, 0.22),
    },
    "2.5m": {
        "label_zh": "2.5m（远距教室）",
        "scale_range": (0.058, 0.085),
        "noise_std": 0.0055,
        "swipe_amp_range": (0.085, 0.15),
    },
}

CORE_EVAL_GESTURES: tuple[str, ...] = (
    "static_open_palm",
    "static_fist",
    "static_ok_pinch",
    "static_peace",
    "dynamic_swipe_right",
    "dynamic_swipe_left",
    "dynamic_swipe_up",
    "dynamic_swipe_down",
)

GESTURE_ZH_NAMES: dict[str, str] = {
    "static_open_palm": "张开手掌",
    "static_fist": "握拳",
    "static_ok_pinch": "捏合",
    "static_peace": "剪刀手",
    "dynamic_swipe_right": "向右划",
    "dynamic_swipe_left": "向左划",
    "dynamic_swipe_up": "向上划",
    "dynamic_swipe_down": "向下划",
}


def _build_pose(spec: dict[str, Any]) -> dict[int, tuple[float, float]]:
    pts = dict(BASE_HAND)
    for finger, joints in FINGER_CHAINS.items():
        want = spec.get(finger, "open")
        if want == "open":
            continue
        pip = joints[1]
        target = CURLED_TIPS[finger] if want == "curl" else want
        pts[pip] = BASE_HAND[pip]
        for frac, joint in zip((0.30, 1.0), joints[2:]):
            pts[joint] = (
                BASE_HAND[pip][0] + (target[0] - BASE_HAND[pip][0]) * frac,
                BASE_HAND[pip][1] + (target[1] - BASE_HAND[pip][1]) * frac,
            )
    thumb_tip = spec.get("thumb_tip")
    if thumb_tip is not None:
        anchor = BASE_HAND[1]
        for frac, joint in zip((0.35, 0.70, 1.0), (2, 3, 4)):
            pts[joint] = (
                anchor[0] + (thumb_tip[0] - anchor[0]) * frac,
                anchor[1] + (thumb_tip[1] - anchor[1]) * frac,
            )
    return pts


POSE_SPECS: dict[str, dict[str, Any]] = {
    "static_open_palm": {"index": "open", "middle": "open", "ring": "open", "pinky": "open"},
    "static_fist": {"index": "curl", "middle": "curl", "ring": "curl", "pinky": "curl"},
    "static_ok_pinch": {
        "index": (0.20, 1.60),
        "middle": "open",
        "ring": "open",
        "pinky": "open",
        "thumb_tip": (0.18, 1.55),
    },
    "static_peace": {
        "index": "open",
        "middle": (1.10, 2.45),
        "ring": "curl",
        "pinky": "curl",
    },
    # Non-target interference poses (should NOT trigger actions)
    "interference_single_point": {
        "index": "open",
        "middle": "curl",
        "ring": "curl",
        "pinky": "curl",
    },
    "interference_thumbs_up": {
        "index": "curl",
        "middle": "curl",
        "ring": "curl",
        "pinky": "curl",
        "thumb_tip": (0.98, 1.28),
    },
    "interference_ring_only": {
        "index": "curl",
        "middle": "curl",
        "ring": "open",
        "pinky": "curl",
    },
    "interference_index_pinky": {
        "index": "open",
        "middle": "curl",
        "ring": "curl",
        "pinky": "open",
    },
    "interference_three_fingers": {
        "index": "open",
        "middle": "open",
        "ring": "open",
        "pinky": "curl",
    },
}


def _pose_to_frame(
    pts: dict[int, tuple[float, float]],
    *,
    scale: float,
    angle_deg: float,
    offset: tuple[float, float],
    noise_std: float,
    rng: random.Random,
) -> torch.Tensor:
    """Render a single (21, 3) landmark frame in normalized image coordinates."""
    cos_a = math.cos(math.radians(angle_deg))
    sin_a = math.sin(math.radians(angle_deg))
    frame = torch.zeros(21, 3, dtype=torch.float32)
    for j, (x, y) in pts.items():
        rx = x * cos_a - y * sin_a
        ry = x * sin_a + y * cos_a
        # Screen coordinates have +y downward; flip palm +y upward to -y screen
        frame[j, 0] = rx * scale + offset[0] + rng.gauss(0.0, noise_std)
        frame[j, 1] = -ry * scale + offset[1] + rng.gauss(0.0, noise_std)
        frame[j, 2] = rng.gauss(0.0, noise_std * 0.5)
    return frame


def synthesize_gesture_sequence(
    gesture: str,
    *,
    seq_len: int,
    scale: float,
    noise_std: float,
    swipe_amp: float,
    rng: random.Random,
) -> torch.Tensor:
    """Generate a synthetic (3, seq_len, 21) sequence for a static or dynamic gesture."""
    angle_deg = rng.uniform(-16.0, 16.0)
    cx = rng.uniform(0.32, 0.68)
    cy = rng.uniform(0.42, 0.72)

    if gesture.startswith("dynamic_swipe_"):
        pts = _build_pose(POSE_SPECS["static_open_palm"])
        # Match project screen-direction convention (mirrored webcam):
        # +x -> swipe_left, -x -> swipe_right, +y -> swipe_down, -y -> swipe_up
        dir_map = {
            "dynamic_swipe_left": (1.0, 0.0),
            "dynamic_swipe_right": (-1.0, 0.0),
            "dynamic_swipe_down": (0.0, 1.0),
            "dynamic_swipe_up": (0.0, -1.0),
        }
        dx, dy = dir_map[gesture]
        slope = rng.uniform(-0.22, 0.22)
        frames: list[torch.Tensor] = []
        for i in range(seq_len):
            t = i / max(1, seq_len - 1)
            ease = 0.5 - 0.5 * math.cos(math.pi * t)
            ox = cx + (dx * ease + dy * slope * t) * swipe_amp - dx * swipe_amp * 0.5
            oy = cy + (dy * ease + dx * slope * t) * swipe_amp - dy * swipe_amp * 0.5
            frames.append(
                _pose_to_frame(
                    pts,
                    scale=scale,
                    angle_deg=angle_deg,
                    offset=(ox, oy),
                    noise_std=noise_std,
                    rng=rng,
                )
            )
        return torch.stack(frames, dim=0).permute(2, 0, 1).contiguous()

    pts = _build_pose(POSE_SPECS[gesture])
    frames = []
    for i in range(seq_len):
        drift_x = 0.003 * math.sin(i * 0.25)
        drift_y = 0.003 * math.cos(i * 0.20)
        frames.append(
            _pose_to_frame(
                pts,
                scale=scale,
                angle_deg=angle_deg + rng.uniform(-1.5, 1.5),
                offset=(cx + drift_x, cy + drift_y),
                noise_std=noise_std,
                rng=rng,
            )
        )
    return torch.stack(frames, dim=0).permute(2, 0, 1).contiguous()


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    return {
        "samples": len(ordered),
        "mean_ms": round(statistics.mean(ordered), 3) if ordered else 0.0,
        "p50_ms": round(_percentile(ordered, 50.0), 3),
        "p95_ms": round(_percentile(ordered, 95.0), 3),
        "p99_ms": round(_percentile(ordered, 99.0), 3),
        "max_ms": round(ordered[-1], 3) if ordered else 0.0,
    }


def _make_baseline_recognizer(optimized: GestureRecognizer) -> GestureRecognizer:
    """Create a raw-GCN baseline sharing the exact same trained weights without guard layers."""
    base = GestureRecognizer(
        model=optimized.model,
        preprocessor=optimized.preprocessor,
        labels=optimized.labels,
        device=optimized.device,
        ema_alpha=1.0,
        ema_fast_alpha=1.0,
        use_kinematic_prior=False,
        ood_max_confidence=0.0,
        ood_min_margin=0.0,
    )
    # Disable single-point fallback in baseline so we measure the true effect of guard layers
    base._static_taxonomy = False
    base._fast_runners = dict(optimized._fast_runners)
    return base


def evaluate_false_triggers(
    recognizer: GestureRecognizer,
    seq_len: int,
    *,
    duration_sec: float = 60.0,
    fps: float = 30.0,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Simulate a natural-speech interference stream and measure false triggers / minute."""
    rng = random.Random(seed)
    total_frames = max(seq_len * 2, round(duration_sec * fps))
    interference_keys = (
        "interference_single_point",
        "interference_thumbs_up",
        "interference_ring_only",
        "interference_index_pinky",
        "interference_three_fingers",
    )
    poses = {k: _build_pose(POSE_SPECS[k]) for k in interference_keys}

    # Build a realistic continuous stream of non-target natural speech hand movements
    # (smooth hand posture transitions + gentle speaking drift, without artificial 1-frame teleports)
    stream_frames: list[torch.Tensor] = []
    seg_remaining = 0
    cur_pose = poses[interference_keys[0]]
    cur_scale = 0.14
    tgt_scale = 0.14
    cur_angle = 0.0
    tgt_angle = 0.0
    cur_x, cur_y = 0.50, 0.58
    tgt_x, tgt_y = 0.50, 0.58
    for i in range(total_frames):
        if seg_remaining <= 0:
            cur_pose = poses[rng.choice(interference_keys)]
            tgt_scale = rng.uniform(0.10, 0.20)
            tgt_angle = rng.uniform(-18.0, 18.0)
            tgt_x = rng.uniform(0.42, 0.58)
            tgt_y = rng.uniform(0.48, 0.64)
            seg_remaining = rng.randint(35, 75)
        seg_remaining -= 1
        # Smooth continuous tracking (max ~0.003/frame gentle speech motion)
        cur_scale += (tgt_scale - cur_scale) * 0.05
        cur_angle += (tgt_angle - cur_angle) * 0.06
        cur_x += (tgt_x - cur_x) * 0.035
        cur_y += (tgt_y - cur_y) * 0.035
        ox = cur_x + 0.012 * math.sin(i * 0.09)
        oy = cur_y + 0.010 * math.cos(i * 0.07)
        stream_frames.append(
            _pose_to_frame(
                cur_pose,
                scale=cur_scale,
                angle_deg=cur_angle + 3.0 * math.sin(i * 0.06),
                offset=(ox, oy),
                noise_std=0.0025,
                rng=rng,
            )
        )

    def _run_stream(rec: GestureRecognizer, engine: GestureEventEngine) -> dict[str, Any]:
        rec.reset_smoothing()
        engine.reset()
        buf = SlidingWindowBuffer(seq_len=seq_len, num_joints=21)
        triggers = 0
        by_gesture: dict[str, int] = {}
        non_idle_frames = 0
        t0 = 1000.0
        for idx, frame in enumerate(stream_frames):
            buf.push(frame)
            if idx < seq_len // 2:
                continue
            seq = buf.get_sequence()
            pred = rec.predict_batch({"Right": seq})["Right"]
            if pred.label not in IDLE_LABELS:
                non_idle_frames += 1
            ev = engine.process("Right", pred, now=t0 + idx / fps)
            if ev is not None:
                triggers += 1
                g = str(ev["gesture"])
                by_gesture[g] = by_gesture.get(g, 0) + 1
        minutes = max(1e-6, duration_sec / 60.0)
        eval_frames = max(1, total_frames - seq_len // 2)
        return {
            "total_frames": total_frames,
            "duration_sec": round(duration_sec, 1),
            "false_triggers": triggers,
            "false_triggers_per_min": round(triggers / minutes, 2),
            "non_idle_frame_rate_pct": round(100.0 * non_idle_frames / eval_frames, 2),
            "triggered_breakdown": dict(sorted(by_gesture.items(), key=lambda kv: -kv[1])),
        }

    baseline_rec = _make_baseline_recognizer(recognizer)
    baseline_engine = GestureEventEngine(
        ControlConfig(
            enabled=True,
            confidence_threshold=0.50,
            dynamic_confidence_threshold=0.50,
            hold_frames=1,
            cooldown_sec=0.15,
            opposite_cooldown_sec=0.15,
        )
    )
    optimized_engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())

    base_res = _run_stream(baseline_rec, baseline_engine)
    opt_res = _run_stream(recognizer, optimized_engine)

    reduction_pct = (
        round(
            100.0
            * (base_res["false_triggers_per_min"] - opt_res["false_triggers_per_min"])
            / max(base_res["false_triggers_per_min"], 1e-6),
            2,
        )
        if base_res["false_triggers_per_min"] > 0
        else 0.0
    )
    return {
        "baseline": base_res,
        "optimized": opt_res,
        "false_trigger_reduction_pct": reduction_pct,
    }


def evaluate_latency(
    recognizer: GestureRecognizer,
    seq_len: int,
    *,
    num_iters: int = 80,
    include_ws: bool = True,
    checkpoint_path: Path | None = None,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Measure per-stage and end-to-end latency breakdown (ms)."""
    rng = random.Random(seed)
    seq_r = synthesize_gesture_sequence(
        "dynamic_swipe_right",
        seq_len=seq_len,
        scale=0.14,
        noise_std=0.002,
        swipe_amp=0.22,
        rng=rng,
    )
    seq_l = synthesize_gesture_sequence(
        "static_open_palm",
        seq_len=seq_len,
        scale=0.14,
        noise_std=0.002,
        swipe_amp=0.20,
        rng=rng,
    )

    # Warmup
    for _ in range(8):
        recognizer.predict_batch({"Right": seq_r})
        recognizer.predict_batch({"Left": seq_l, "Right": seq_r})

    single_ms: list[float] = []
    dual_ms: list[float] = []
    event_ms: list[float] = []
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())

    for i in range(num_iters):
        t0 = time.perf_counter()
        res = recognizer.predict_batch({"Right": seq_r})
        t1 = time.perf_counter()
        single_ms.append((t1 - t0) * 1000.0)

        t2 = time.perf_counter()
        engine.process("Right", res["Right"], now=100.0 + i * 0.033)
        t3 = time.perf_counter()
        event_ms.append((t3 - t2) * 1000.0)

        t4 = time.perf_counter()
        recognizer.predict_batch({"Left": seq_l, "Right": seq_r})
        t5 = time.perf_counter()
        dual_ms.append((t5 - t4) * 1000.0)

    # Swipe onset-to-trigger latency (frames from start of swipe motion until gesture_triggered)
    onset_frames_list: list[int] = []
    for trial in range(12):
        recognizer.reset_smoothing()
        engine.reset()
        buf = SlidingWindowBuffer(seq_len=seq_len, num_joints=21)
        idle_seq = synthesize_gesture_sequence(
            "static_open_palm",
            seq_len=seq_len,
            scale=0.14,
            noise_std=0.002,
            swipe_amp=0.0,
            rng=rng,
        )
        for t in range(seq_len):
            buf.push(idle_seq[:, t, :].transpose(0, 1))
        swipe_seq = synthesize_gesture_sequence(
            "dynamic_swipe_right",
            seq_len=seq_len,
            scale=0.14,
            noise_std=0.002,
            swipe_amp=0.22,
            rng=rng,
        )
        triggered_frame: int | None = None
        for t in range(seq_len):
            buf.push(swipe_seq[:, t, :].transpose(0, 1))
            pred = recognizer.predict_batch({"Right": buf.get_sequence()})["Right"]
            ev = engine.process("Right", pred, now=500.0 + trial * 10.0 + t / 30.0)
            if ev is not None and ev["gesture"] == "dynamic_swipe_right":
                triggered_frame = t + 1
                break
        if triggered_frame is not None:
            onset_frames_list.append(triggered_frame)

    ws_stats: dict[str, float] | None = None
    if include_ws:
        try:
            from fastapi.testclient import TestClient

            from gesture_gcn.web.app import create_app

            app = create_app(checkpoint_path=checkpoint_path)
            client = TestClient(app)
            frame_payload = [[0.5, 0.5, 0.0] for _ in range(21)]
            ws_samples: list[float] = []
            with client.websocket_connect("/ws/predict") as ws:
                for _ in range(5):
                    ws.send_json({"hands": {"Right": frame_payload}})
                    ws.receive_json()
                for _ in range(min(40, num_iters)):
                    t0 = time.perf_counter()
                    ws.send_json({"hands": {"Right": frame_payload}})
                    ws.receive_json()
                    ws_samples.append((time.perf_counter() - t0) * 1000.0)
            ws_stats = _latency_stats(ws_samples)
        except (ImportError, OSError, RuntimeError, ValueError):
            ws_stats = None

    mean_onset_frames = round(statistics.mean(onset_frames_list), 2) if onset_frames_list else 0.0
    return {
        "single_hand_inference": _latency_stats(single_ms),
        "dual_hand_inference": _latency_stats(dual_ms),
        "event_engine": _latency_stats(event_ms),
        "websocket_roundtrip": ws_stats,
        "swipe_onset_trigger": {
            "triggered_trials": len(onset_frames_list),
            "total_trials": 12,
            "mean_frames_at_30fps": mean_onset_frames,
            "mean_ms_at_30fps": round(mean_onset_frames * (1000.0 / 30.0), 1),
        },
    }


def evaluate_multi_distance_accuracy(
    recognizer: GestureRecognizer,
    seq_len: int,
    *,
    samples_per_class: int = 16,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Evaluate core gesture recognition accuracy across 0.5m, 1.5m, and 2.5m distance tiers."""
    rng = random.Random(seed)
    available = [g for g in CORE_EVAL_GESTURES if g in recognizer.labels]
    tiers_out: dict[str, Any] = {}

    for tier_key, cfg in DISTANCE_TIERS.items():
        scale_lo, scale_hi = cfg["scale_range"]
        amp_lo, amp_hi = cfg["swipe_amp_range"]
        noise_std = float(cfg["noise_std"])
        per_class: dict[str, dict[str, Any]] = {}
        total_hit = 0
        total_n = 0

        for gesture in available:
            hits = 0
            wrong_preds: dict[str, int] = {}
            for _ in range(samples_per_class):
                recognizer.reset_smoothing()
                scale = rng.uniform(scale_lo, scale_hi)
                amp = rng.uniform(amp_lo, amp_hi)
                seq = synthesize_gesture_sequence(
                    gesture,
                    seq_len=seq_len,
                    scale=scale,
                    noise_std=noise_std,
                    swipe_amp=amp,
                    rng=rng,
                )
                # Feed 2 passes to reflect realistic EMA warm state
                recognizer.predict_batch({"Right": seq})
                pred = recognizer.predict_batch({"Right": seq})["Right"]
                if pred.label == gesture:
                    hits += 1
                else:
                    wrong_preds[pred.label] = wrong_preds.get(pred.label, 0) + 1
            total_hit += hits
            total_n += samples_per_class
            per_class[gesture] = {
                "zh": GESTURE_ZH_NAMES.get(gesture, gesture),
                "correct": hits,
                "total": samples_per_class,
                "accuracy_pct": round(100.0 * hits / max(1, samples_per_class), 2),
                "confusions": dict(sorted(wrong_preds.items(), key=lambda kv: -kv[1])),
            }

        tiers_out[tier_key] = {
            "label_zh": cfg["label_zh"],
            "scale_range": list(cfg["scale_range"]),
            "noise_std": noise_std,
            "correct": total_hit,
            "total": total_n,
            "accuracy_pct": round(100.0 * total_hit / max(1, total_n), 2),
            "per_class": per_class,
        }

    return tiers_out


def replay_clip(
    recognizer: GestureRecognizer, seq_len: int, frames: torch.Tensor, fps: float = 30.0
) -> list[tuple[int, str]]:
    """Replay one isolated (T, 21, 3) clip with Web Studio's post-trigger truncation."""
    recognizer.reset_smoothing()
    engine = GestureEventEngine(DEFAULT_RESPONSIVE_CONFIG.model_copy())
    buf = SlidingWindowBuffer(seq_len)
    events = []
    for index, frame in enumerate(frames, 1):
        buf.push(frame)
        frame_time = 100 + index / fps
        pred = recognizer.predict_batch({"Right": buf.get_sequence()}, frame_time=frame_time)["Right"]
        buf_len = len(buf) if pred.motion is not None else None
        event = engine.process("Right", pred, now=frame_time, buffer_frames=buf_len)
        if event:
            events.append((index, event["gesture"]))
            if event["is_dynamic"]:
                buf.truncate(keep_last=3)
                recognizer.commit_trigger("Right", event["gesture"], now=frame_time)
                recognizer.reset_smoothing("Right", keep_swipe_guard=True)
    return events


def evaluate_real_clips(
    recognizer: GestureRecognizer,
    seq_len: int,
    clips_path: Path,
) -> dict[str, Any]:
    """Read Web Studio storage (3,T,21) or exported landmarks (T,21,3)."""
    raw = json.loads(clips_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported real clips JSON structure in {clips_path}")
    samples = raw.get("clips", raw.get("samples", raw))
    if not isinstance(samples, dict):
        raise TypeError("Expected a map of labels to clips")

    per_class = {}
    total_hit = total_n = 0
    for label, clips in samples.items():
        idle = label in IDLE_LABELS
        if not clips or not isinstance(clips, list) or (not idle and label not in recognizer.labels):
            continue
        hits = first = clean = extra = 0
        onset = []
        for clip in clips:
            frames = torch.tensor(clip, dtype=torch.float32)
            if frames.ndim == 3 and frames.shape[0] == 3 and frames.shape[2] == 21:
                frames = frames.permute(1, 2, 0)
            if (frames.ndim != 3 or frames.shape[1:] != (21, 3)
                    or not len(frames) or not torch.isfinite(frames).all()):
                raise ValueError(f"Invalid landmarks in {label}")
            events = replay_clip(recognizer, seq_len, frames)
            if idle:
                hits += int(not events)
                first += int(not events)
                clean += int(not events)
                extra += len(events)
                continue
            # Preserve the original last-window classification metric separately.
            recognizer.reset_smoothing()
            buf = SlidingWindowBuffer(seq_len)
            for frame in frames:
                buf.push(frame)
            hits += int(recognizer.predict_batch({"Right": buf.get_sequence()})["Right"].label == label)
            matches = [index for index, gesture in events if gesture == label]
            if matches:
                onset.append(matches[0])
            first += int(bool(events) and events[0][1] == label)
            clean += int(len(events) == 1 and bool(matches))
            extra += len(events) - int(bool(matches))
        n = len(clips)
        total_hit += hits
        total_n += n
        per_class[label] = {
            "correct": hits, "total": n, "accuracy_pct": round(100.0 * hits / n, 2),
            "first_correct": first, "single_correct": clean, "extra_events": extra,
            "matched_clips": len(onset) if not idle else clean,
            "mean_first_match_frame": round(statistics.mean(onset), 2) if onset else None,
        }
    if not total_n:
        raise ValueError("No supported recorded clips found")
    return {
        "source": clips_path.name, "correct": total_hit, "total": total_n,
        "accuracy_pct": round(100.0 * total_hit / total_n, 2), "per_class": per_class,
    }


def evaluate_decision_tiers(*, seed: int = 20261214) -> dict[str, Any]:
    """Decision-layer confirmation timing & transient-spike stress benchmark.

    Compares three event-engine policies on identical synthetic prediction streams:
      * ``classic``     - 4-frame confirmation, 0.55 s cooldown
      * ``fixed_2frame``- uniform 2-frame dynamic confirmation (no confidence tiering)
      * ``responsive``  - DEFAULT_RESPONSIVE_CONFIG (1f fast-path / 2f >=0.88 / 3f mid-tier)

    Note: This isolates event-engine state-machine latency and spike rejection; recognition
    accuracy across distances is evaluated separately in ``evaluate_multi_distance_accuracy``.
    """
    frame_dt = 1.0 / 30.0
    configs: dict[str, ControlConfig] = {
        "classic": ControlConfig(),
        "fixed_2frame": ControlConfig(
            dynamic_hold_frames=2,
            dynamic_cooldown_sec=0.24,
            dynamic_opposite_cooldown_sec=0.55,
            max_triggers_per_sec=6,
        ),
        "responsive": DEFAULT_RESPONSIVE_CONFIG.model_copy(),
    }

    def _mk_pred(
        label: str,
        conf: float,
        motion_e: float,
        *,
        is_dyn: bool = True,
        travel: float | None = 0.60,
    ) -> PredictionResult:
        return PredictionResult(
            label=label,
            confidence=conf,
            probabilities={label: conf},
            motion_energy=motion_e,
            is_dynamic=is_dyn,
            latency_ms=3.0,
            swipe_travel_palms=travel if is_dyn else None,
            motion=None,
        )

    idle_pred = _mk_pred("static_idle", 0.95, 0.01, is_dyn=False, travel=None)
    swipes = (
        "dynamic_swipe_right",
        "dynamic_swipe_left",
        "dynamic_swipe_up",
        "dynamic_swipe_down",
    )

    out: dict[str, Any] = {}
    for name, cfg in configs.items():
        rng = random.Random(seed)
        # 1) Confirmation latency across 125 decisive dynamic trials
        latencies_ms: list[float] = []
        hits = 0
        for trial in range(125):
            engine = GestureEventEngine(cfg.model_copy())
            lbl = swipes[trial % len(swipes)]
            conf = rng.uniform(0.88, 0.97)
            mot = rng.uniform(0.10, 0.32)
            t0 = 100.0 + trial * 5.0
            for f_idx in range(8):
                ev = engine.process(
                    "Right", _mk_pred(lbl, conf, mot), now=t0 + f_idx * frame_dt
                )
                if ev is not None:
                    hits += 1
                    latencies_ms.append((f_idx + 1) * frame_dt * 1000.0)
                    break

        # 2) 60s idle stream with 49 single-frame high-confidence spikes (every ~1.2s)
        engine_1f = GestureEventEngine(cfg.model_copy())
        spikes_1f = 0
        false_1f = 0
        for f_idx in range(1800):
            t_now = 1000.0 + f_idx * frame_dt
            if f_idx >= 30 and (f_idx % 36 == 0) and spikes_1f < 49:
                spikes_1f += 1
                p = _mk_pred("dynamic_swipe_right", 0.91, 0.14)
            else:
                p = idle_pred
            if engine_1f.process("Right", p, now=t_now) is not None:
                false_1f += 1

        # 3) 60s idle stream with 39 two-frame mid-confidence spikes (0.70..0.86, every ~1.5s)
        rng_2f = random.Random(seed + 7)
        engine_2f = GestureEventEngine(cfg.model_copy())
        spikes_2f = 0
        false_2f = 0
        spike_remaining = 0
        spike_conf = 0.80
        for f_idx in range(1800):
            t_now = 2000.0 + f_idx * frame_dt
            if f_idx >= 30 and (f_idx % 45 == 0) and spikes_2f < 39:
                spikes_2f += 1
                spike_remaining = 2
                spike_conf = rng_2f.uniform(0.70, 0.86)
            if spike_remaining > 0:
                spike_remaining -= 1
                p = _mk_pred("dynamic_swipe_right", spike_conf, 0.13)
            else:
                p = idle_pred
            if engine_2f.process("Right", p, now=t_now) is not None:
                false_2f += 1

        # 4) Continuous rapid same-direction page flips over 4.0s (120 frames)
        engine_cad = GestureEventEngine(cfg.model_copy())
        flips_4s = 0
        for f_idx in range(120):
            ev = engine_cad.process(
                "Right",
                _mk_pred("dynamic_swipe_down", 0.91, 0.15),
                now=3000.0 + f_idx * frame_dt,
            )
            if ev is not None:
                flips_4s += 1

        ordered_lat = sorted(latencies_ms)
        out[name] = {
            "trials": 125,
            "triggered": hits,
            "recall": round(hits / 125.0, 4),
            "confirm_latency_ms_mean": round(statistics.mean(ordered_lat), 2) if ordered_lat else 0.0,
            "confirm_latency_ms_p95": round(_percentile(ordered_lat, 95.0), 2),
            "confirm_latency_ms_min": round(ordered_lat[0], 2) if ordered_lat else 0.0,
            "idle_1frame_spikes": spikes_1f,
            "idle_1frame_false_triggers_60s": false_1f,
            "idle_2frame_spikes": spikes_2f,
            "idle_2frame_false_triggers_60s": false_2f,
            "flips_in_4s": flips_4s,
        }
    return out


def _subframe_lag_ms(truth: list[float], observed: list[float], dt_ms: float) -> float:
    """Estimate phase lag (ms) via zero-mean cross-correlation with parabolic peak interpolation."""
    n = min(len(truth), len(observed))
    if n < 12:
        return 0.0
    m_t = statistics.mean(truth[:n])
    m_o = statistics.mean(observed[:n])
    zt = [v - m_t for v in truth[:n]]
    zo = [v - m_o for v in observed[:n]]

    lags = list(range(-3, 7))
    corrs: dict[int, float] = {}
    for k in lags:
        num = 0.0
        den_t = 0.0
        den_o = 0.0
        for i in range(n):
            j = i + k
            if 0 <= j < n:
                num += zt[i] * zo[j]
                den_t += zt[i] * zt[i]
                den_o += zo[j] * zo[j]
        denom = math.sqrt(max(den_t * den_o, 1e-12))
        corrs[k] = num / denom

    best_k = max(lags, key=lambda k: corrs[k])
    if (best_k - 1) in corrs and (best_k + 1) in corrs:
        y_m1 = corrs[best_k - 1]
        y_0 = corrs[best_k]
        y_p1 = corrs[best_k + 1]
        denom = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom) > 1e-9:
            delta = max(-0.5, min(0.5, 0.5 * (y_m1 - y_p1) / denom))
            return round(max(0.0, (best_k + delta) * dt_ms), 2)
    return round(max(0.0, best_k * dt_ms), 2)


def evaluate_pointer_anticipation(*, seed: int = 20261215) -> dict[str, Any]:
    """Noisy continuous pointer benchmark on anticipated coordinates (xa) vs raw & 1-euro.

    Measures:
      * Noisy rest jitter & drift on ``xa`` under Gaussian landmark noise (sigma=0.0035)
      * Anticipation idle leakage ``max(|xa - x|)`` at rest (verifying deadzone safety)
      * Sinusoidal sweep RMSE and sub-frame cross-correlation phase lag (ms)
      * Ramp-to-stop maximum overshoot when stopping abruptly from fast motion
    """
    fps = 30.0
    dt = 1.0 / fps
    dt_ms = 1000.0 / fps

    def _noisy_hand(cx: float, rng: random.Random, sigma: float) -> list[list[float]]:
        nx0 = rng.gauss(0.0, sigma)
        ny0 = rng.gauss(0.0, sigma)
        nx9 = rng.gauss(0.0, sigma)
        ny9 = rng.gauss(0.0, sigma)
        lm = [[cx, 0.5, 0.0] for _ in range(21)]
        lm[0] = [cx + nx0, 0.43 + ny0, 0.0]
        lm[9] = [cx + nx9, 0.57 + ny9, 0.0]
        lm[4] = [cx, 0.50, 0.0]
        lm[8] = [cx, 0.70, 0.0]
        return lm

    modes: list[tuple[str, float | None]] = [
        ("raw", None),
        ("one_euro", 0.0),
        ("predict_30ms", 30.0),
        ("predict_60ms", 60.0),
    ]

    results: dict[str, Any] = {}
    for mode_name, horizon in modes:
        rng = random.Random(seed)
        tracker = (
            PointerTracker("Right", predict_horizon_ms=horizon)
            if horizon is not None
            else None
        )

        # 1) Noisy stationary hold (120 frames @ x=0.50, sigma=0.0035)
        rest_xa: list[float] = []
        idle_leak: list[float] = []
        t_base = 100.0
        for i in range(120):
            lms = _noisy_hand(0.50, rng, 0.0035)
            t_cur = t_base + i * dt
            if tracker is None:
                measured = PointerTracker.measure(lms)
                assert measured is not None
                rest_xa.append(measured[0])
                idle_leak.append(0.0)
            else:
                fr = tracker.update(lms, ts=t_cur)
                assert fr is not None and fr.xa is not None
                rest_xa.append(fr.xa)
                idle_leak.append(abs(fr.xa - fr.x))
        steady_rest = rest_xa[30:]

        # 2) Multi-cycle smooth sweep (180 frames, 0.85 Hz sine wave + sigma=0.0020 noise)
        if tracker is not None:
            tracker.reset()
        sweep_truth: list[float] = []
        sweep_obs: list[float] = []
        t_sweep = 300.0
        for i in range(180):
            t_rel = i * dt
            x_true = 0.50 + 0.26 * math.sin(2.0 * math.pi * 0.85 * t_rel)
            lms = _noisy_hand(x_true, rng, 0.0020)
            if tracker is None:
                measured = PointerTracker.measure(lms)
                assert measured is not None
                obs = measured[0]
            else:
                fr = tracker.update(lms, ts=t_sweep + t_rel)
                assert fr is not None and fr.xa is not None
                obs = fr.xa
            sweep_truth.append(x_true)
            sweep_obs.append(obs)
        eval_t = sweep_truth[15:]
        eval_o = sweep_obs[15:]
        rmse = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(eval_t, eval_o)) / max(1, len(eval_t))
        )
        lag_ms = _subframe_lag_ms(eval_t, eval_o, dt_ms)

        # 3) Fast ramp-to-abrupt-stop overshoot test (0.20 -> 0.80 at 0.025/frame, then hold 0.80)
        if tracker is not None:
            tracker.reset()
        overshoots: list[float] = []
        t_ramp = 600.0
        for i in range(55):
            x_true = min(0.80, 0.20 + 0.025 * i)
            lms = _noisy_hand(x_true, rng, 0.0005)
            if tracker is None:
                measured = PointerTracker.measure(lms)
                assert measured is not None
                obs = measured[0]
            else:
                fr = tracker.update(lms, ts=t_ramp + i * dt)
                assert fr is not None and fr.xa is not None
                obs = fr.xa
            if i >= 24:  # once true target has clamped at 0.80
                overshoots.append(max(0.0, obs - 0.80))

        results[mode_name] = {
            "horizon_ms": horizon if horizon is not None else 0.0,
            "rest_jitter_std": round(statistics.pstdev(steady_rest), 5),
            "rest_max_drift": round(max(abs(v - 0.50) for v in steady_rest), 5),
            "anticipation_idle_delta_max": round(max(idle_leak[30:]), 5),
            "sweep_rmse": round(rmse, 5),
            "subframe_lag_ms": lag_ms,
            "stop_overshoot_max": round(max(overshoots) if overshoots else 0.0, 5),
        }
    return results


def run_full_benchmark(
    checkpoint_path: Path,
    *,
    device: torch.device | None = None,
    interference_sec: float = 60.0,
    latency_iters: int = 80,
    samples_per_class: int = 16,
    include_ws: bool = True,
    real_clips_path: Path | None = None,
) -> dict[str, Any]:
    """Run all quantitative benchmarks and return a JSON-serializable report dict."""
    dev = device or torch.device("cpu")
    recognizer, data_cfg = GestureRecognizer.from_checkpoint(checkpoint_path, dev)

    false_trigger_res = evaluate_false_triggers(
        recognizer,
        seq_len=data_cfg.seq_len,
        duration_sec=interference_sec,
    )
    latency_res = evaluate_latency(
        recognizer,
        seq_len=data_cfg.seq_len,
        num_iters=latency_iters,
        include_ws=include_ws,
        checkpoint_path=checkpoint_path,
    )
    distance_res = evaluate_multi_distance_accuracy(
        recognizer,
        seq_len=data_cfg.seq_len,
        samples_per_class=samples_per_class,
    )
    decision_res = evaluate_decision_tiers()
    pointer_res = evaluate_pointer_anticipation()
    real_res = (
        evaluate_real_clips(recognizer, data_cfg.seq_len, real_clips_path)
        if real_clips_path is not None and real_clips_path.exists()
        else None
    )

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(dev),
        },
        "model": {
            "checkpoint": checkpoint_path.name,
            "seq_len": data_cfg.seq_len,
            "num_classes": len(recognizer.labels),
            "labels": recognizer.labels,
        },
        "control": DEFAULT_RESPONSIVE_CONFIG.model_dump(),
        "false_trigger_evaluation": false_trigger_res,
        "latency_evaluation": latency_res,
        "multi_distance_evaluation": distance_res,
        "decision_tier_evaluation": decision_res,
        "pointer_anticipation_evaluation": pointer_res,
        "real_clips_evaluation": real_res,
    }


def render_markdown_report(results: dict[str, Any]) -> str:
    """Render a presentation-ready Markdown report suitable for project reports & defense PPT."""
    env = results["environment"]
    mdl = results["model"]
    ft = results["false_trigger_evaluation"]
    lat = results["latency_evaluation"]
    dist = results["multi_distance_evaluation"]

    ft_base = ft["baseline"]
    ft_opt = ft["optimized"]

    lines: list[str] = [
        "# Unified Gesture GCN 量化评测报告（答辩数据沉淀）",
        "",
        (
            f"> 生成时间：`{results['generated_at']}` ｜ 评测环境：`{env['os']} ({env['machine']})` ｜ "
            f"`Python {env['python']}` ｜ `PyTorch {env['torch']}` (`{env['device']}`)"
        ),
        f"> 评测权重：`{mdl['checkpoint']}`（窗口长度 `T={mdl['seq_len']}`，共 `{mdl['num_classes']}` 类）",
        "",
        "---",
        "",
        "## 一、防误触能力对比（自然演讲干扰集）",
        "",
        (
            f"在连续 **{ft_opt['duration_sec']:.0f} 秒（{ft_opt['total_frames']} 帧 @ 30 FPS）** 的模拟日常演讲比划"
            "干扰流（含单指指点、点赞、多指随意伸展、手部慢速漂移等非目标动作）下，对比「原始 GCN 单帧直出」与"
            "「运动学先验 + OOD/非握拳门控 + 防抖事件引擎」优化方案："
        ),
        "",
        "| 评测方案 | 误触发次数 | 误触发率（次/分钟） | 非空闲帧占比 (%) | 改善幅度 |",
        "| :--- | :---: | :---: | :---: | :---: |",
        (
            f"| Baseline（原始 GCN + 单帧直出） | {ft_base['false_triggers']} | "
            f"**{ft_base['false_triggers_per_min']:.2f}** | {ft_base['non_idle_frame_rate_pct']:.2f}% | — |"
        ),
        (
            f"| **Optimized（完整防误触管线）** | **{ft_opt['false_triggers']}** | "
            f"**{ft_opt['false_triggers_per_min']:.2f}** | **{ft_opt['non_idle_frame_rate_pct']:.2f}%** | "
            f"**↓ {ft['false_trigger_reduction_pct']:.2f}%** |"
        ),
        "",
        "---",
        "",
        "## 二、端到端响应延迟拆解（ms）",
        "",
        "| 链路阶段 | 样本数 | 均值 (ms) | P50 (ms) | P95 (ms) | P99 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    stage_rows = [
        ("单手模型推理 (`predict_batch`, B=1)", lat["single_hand_inference"]),
        ("双手合并推理 (`predict_batch`, B=2)", lat["dual_hand_inference"]),
        ("事件防抖与状态机 (`GestureEventEngine`)", lat["event_engine"]),
    ]
    if lat.get("websocket_roundtrip"):
        stage_rows.append(("本地 WebSocket 往返 (`/ws/predict`)", lat["websocket_roundtrip"]))
    for name, st in stage_rows:
        lines.append(
            f"| {name} | {st['samples']} | **{st['mean_ms']:.2f}** | {st['p50_ms']:.2f} | "
            f"{st['p95_ms']:.2f} | {st['p99_ms']:.2f} |"
        )

    onset = lat["swipe_onset_trigger"]
    lines.extend(
        [
            "",
            (
                f"- **动态挥手起手至触发延迟**：平均 **{onset['mean_frames_at_30fps']:.1f} 帧** "
                f"（约 **{onset['mean_ms_at_30fps']:.0f} ms** @ 30 FPS，触发成功率 "
                f"`{onset['triggered_trials']}/{onset['total_trials']}`）。"
            ),
            "",
            "---",
            "",
            "## 三、不同演示距离识别准确率（0.5m / 1.5m / 2.5m）",
            "",
            "| 距离档位 | 手掌尺度范围 | 关键点噪声 σ | 正确 / 总样本 | 综合准确率 (%) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    for info in dist.values():
        sc = info["scale_range"]
        lines.append(
            f"| **{info['label_zh']}** | `{sc[0]:.3f} ~ {sc[1]:.3f}` | `{info['noise_std']:.4f}` | "
            f"{info['correct']} / {info['total']} | **{info['accuracy_pct']:.2f}%** |"
        )

    lines.extend(
        [
            "",
            "### 分手势准确率明细",
            "",
            "| 手势类别 | 0.5m（近距） | 1.5m（讲台） | 2.5m（远距） |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )

    first_tier = next(iter(dist.values()))
    for g_id in first_tier["per_class"]:
        zh = first_tier["per_class"][g_id]["zh"]
        row_vals = [
            f"{dist[t]['per_class'][g_id]['accuracy_pct']:.1f}%"
            for t in ("0.5m", "1.5m", "2.5m")
            if t in dist and g_id in dist[t]["per_class"]
        ]
        lines.append(f"| {zh} (`{g_id}`) | " + " | ".join(row_vals) + " |")

    dec = results.get("decision_tier_evaluation")
    if dec:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 四、决策层置信度分档确认与毛刺抑制对比",
                "",
                "> 说明：本节采用合成预测流隔离测试事件引擎（`GestureEventEngine`）的确认时序与瞬态毛刺拦截能力；识别准确率请以第三节多距离评测为准。",
                "",
                "| 决策预设 | 确认延迟均值 (ms) | 确认延迟 P95 (ms) | 60s 单帧毛刺误触 | 60s 双帧毛刺误触 (39 次注入) | 4s 连续翻页数 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        tier_labels = [
            ("classic", "Classic（固定 4 帧确认）"),
            ("fixed_2frame", "Fixed-2F（固定 2 帧无分档对照）"),
            ("responsive", "**Responsive（置信度分档 + 快通道）**"),
        ]
        for key, title in tier_labels:
            if key in dec:
                d_row = dec[key]
                lines.append(
                    f"| {title} | {d_row['confirm_latency_ms_mean']:.2f} | "
                    f"**{d_row['confirm_latency_ms_p95']:.2f}** | "
                    f"{d_row['idle_1frame_false_triggers_60s']} | "
                    f"**{d_row['idle_2frame_false_triggers_60s']}** | {d_row['flips_in_4s']} |"
                )

    ptr = results.get("pointer_anticipation_evaluation")
    if ptr:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 五、连续指针 1€ 滤波与速度前瞻（`xa`/`ya`）加噪评测",
                "",
                "> 说明：直接对输出坐标 `xa` 施加高斯关键点噪声（静止段 `σ=0.0035`、正弦扫掠段 `σ=0.0020`），采用亚帧抛物线互相关测算连续相位滞后，并量化急停最大过冲量。",
                "",
                "| 指针策略 | 静止抖动 σ (`xa`) | 静止最大偏移 | 前瞻静止泄漏 `max(|xa-x|)` | 扫掠 RMSE | 亚帧相位滞后 (ms) | 急停最大过冲 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        ptr_labels = [
            ("raw", "Raw（原始掌心无滤波）"),
            ("one_euro", "1€ Filter（`horizon=0 ms`）"),
            ("predict_30ms", "**1€ + 前瞻（默认 `30 ms` + 死区）**"),
            ("predict_60ms", "1€ + 激进前瞻（`60 ms` 对照）"),
        ]
        for key, title in ptr_labels:
            if key in ptr:
                p_row = ptr[key]
                lines.append(
                    f"| {title} | {p_row['rest_jitter_std']:.5f} | {p_row['rest_max_drift']:.5f} | "
                    f"{p_row['anticipation_idle_delta_max']:.5f} | {p_row['sweep_rmse']:.5f} | "
                    f"**{p_row['subframe_lag_ms']:.1f}** | {p_row['stop_overshoot_max']:.5f} |"
                )

    real_eval = results.get("real_clips_evaluation")
    if real_eval:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 六、实录样本集验证",
                "",
                f"- 样本来源：`{real_eval['source']}`",
                f"- 末窗分类准确率（空闲段以无事件计）为 **{real_eval['accuracy_pct']:.2f}%** ({real_eval['correct']}/{real_eval['total']})",
                "",
                "逐段独立回放，按 30 FPS 模拟事件时钟。首帧编号从 1 开始，仅统计命中片段。空闲段以未产生事件为成功。",
                "",
                "| 标签 | 片段 | 命中 | 首次正确 | 仅一次且正确 | 额外事件 | 平均首次命中帧 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                *[
                    f"| {label} | {m['total']} | {m['matched_clips']} | {m['first_correct']} | "
                    f"{m['single_correct']} | {m['extra_events']} | {m['mean_first_match_frame'] or '—'} |"
                    for label, m in real_eval["per_class"].items()
                ],
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 复现命令与测试流程",
            "",
            "> 完整测试流程、实录样本接入及团队验收标准请见：[BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md)",
            "",
            "```bash",
            "# 1. 启动前环境自检",
            "python scripts/preflight_check.py",
            "# 2. 运行量化基准评测并更新本报告",
            "python scripts/eval_benchmark.py --out-dir docs/benchmarks",
            "# 3. 如需同时评测网页端导出的真实录制样本",
            "python scripts/eval_benchmark.py --real-clips data/custom_gestures.json --out-dir docs/benchmarks",
            "```",
            "",
        ]
    )
    return "\n".join(lines)
