import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from gesture_gcn.evaluation import benchmark as b
from gesture_gcn.inference.motion import HandMotion, measure_motion
from gesture_gcn.inference.recognizer import PredictionResult


@pytest.fixture(scope="module")
def model():
    path = Path(__file__).resolve().parents[1] / "checkpoints/unified_gesture_gcn.pt"
    return b.GestureRecognizer.from_checkpoint(path, torch.device("cpu"))


def test_swipe_latch_and_idle():
    engine = b.GestureEventEngine(b.DEFAULT_RESPONSIVE_CONFIG.model_copy())
    label = "dynamic_swipe_right"
    motion = HandMotion(False, True, 0, False, False, label, 0.5, 0.99)
    pred = PredictionResult("static_open_palm", 0.99, {label: 0.01}, 0.25, False, 1, motion=motion)
    idle = replace(pred, label="static_idle")
    for i in range(5):
        assert engine.process("Right", idle, now=10 + i * 0.1) is None
    event = engine.process("Right", pred, now=11)
    assert event["gesture"] == label and event["confidence_source"] == "trajectory"
    assert engine.process("Right", pred, now=12) is None
    rest = replace(idle, motion=replace(motion, resting=True, swipe=None))
    for i in range(3):
        assert engine.process("Right", rest, now=13 + i * 0.1) is None
    assert engine.process("Right", pred, now=14)["gesture"] == label


def test_jump_and_pinch_are_not_swipes():
    seq = b.synthesize_gesture_sequence(
        "dynamic_swipe_right",
        seq_len=24,
        scale=0.14,
        swipe_amp=0.2,
        noise_std=0.002,
        rng=random.Random(88),
    )
    jump = seq[:, :1].repeat(1, 24, 1)
    assert measure_motion(jump).resting
    jump[0, -2:] += 0.2
    assert measure_motion(jump).swipe is None
    seq[:, :, 4] = seq[:, :, 8]
    assert measure_motion(seq).swipe is None


def test_continuous_swipes(model):
    recognizer, cfg = model
    rng = random.Random(88)
    for direction in ("up", "down", "left", "right"):
        label = "dynamic_swipe_" + direction
        for scale, amp, noise in ((0.24, 0.24, 0.0015), (0.14, 0.20, 0.003), (0.075, 0.13, 0.0055)):
            seq = b.synthesize_gesture_sequence(
                label, seq_len=24, scale=scale, swipe_amp=amp, noise_std=noise, rng=rng
            ).permute(1, 2, 0)
            frames = torch.cat([seq[:1].repeat(24, 1, 1), seq])
            events = b.replay_clip(recognizer, cfg.seq_len, frames)
            assert [e for t, e in events if t > 24] == [label], (scale, label, events)
            assert events[-1][0] <= 42


def test_recording_formats_and_idle(model, tmp_path):
    recognizer, cfg = model
    seq = b.synthesize_gesture_sequence(
        "static_open_palm",
        seq_len=24,
        scale=0.14,
        swipe_amp=0.2,
        noise_std=0.001,
        rng=random.Random(88),
    )
    path = tmp_path / "samples.json"
    path.write_text(
        json.dumps(
            {
                "clips": {
                    "static_open_palm": [seq.tolist(), seq.permute(1, 2, 0).tolist()],
                    "static_idle": [seq.tolist()],
                }
            }
        )
    )
    report = b.evaluate_real_clips(recognizer, cfg.seq_len, path)["per_class"]
    assert report["static_open_palm"]["single_correct"] == 2
    assert report["static_idle"]["extra_events"] == 1
    assert report["static_idle"]["matched_clips"] == 0


def test_slow_depth_motion_defers_open_palm():
    seq = b.synthesize_gesture_sequence(
        "static_open_palm",
        seq_len=24,
        scale=0.14,
        swipe_amp=0.2,
        noise_std=0,
        rng=random.Random(88),
    )
    hand = seq[:, :1]
    wrist = hand[:, :, :1]
    growing = wrist + (hand - wrist) * torch.linspace(1, 1.09, 16)[None, :, None]
    motion = measure_motion(growing)
    assert motion.open_hand and motion.depth_motion and motion.scale_change < 0.1
    pred = PredictionResult("static_open_palm", 0.99, {}, 0.01, False, 1, motion=motion)
    engine = b.GestureEventEngine(b.DEFAULT_RESPONSIVE_CONFIG.model_copy())
    for i in range(16):
        assert engine.process("Right", pred, now=10 + i / 30) is None


def test_open_palm_pause_allows_intentional_reverse():
    engine = b.GestureEventEngine(b.DEFAULT_RESPONSIVE_CONFIG.model_copy())
    right, left = "dynamic_swipe_right", "dynamic_swipe_left"
    motion = HandMotion(False, True, 0, False, False, right, 0.6, 0.99)
    pred = PredictionResult(
        "static_open_palm", 0.98, {right: 0.01, left: 0.01}, 0.25, False, 1, motion=motion
    )
    assert engine.process("Right", pred, now=10)["gesture"] == right
    reverse = replace(pred, motion=replace(motion, swipe=left))
    assert engine.process("Right", reverse, now=10.25) is None
    pause = replace(pred, motion_energy=0.01, motion=replace(motion, resting=True, swipe=None))
    for i in range(6):
        assert engine.process("Right", pause, now=10.28 + i / 30) is None
    assert engine.process("Right", reverse, now=10.48)["gesture"] == left


def test_replay_uses_media_clock_for_swipe_guard(model, monkeypatch):
    recognizer, cfg = model
    times = []
    predict = recognizer.predict_batch

    def record_time(batch, *, frame_time=None):
        times.append(frame_time)
        return predict(batch, frame_time=frame_time)

    monkeypatch.setattr(recognizer, "predict_batch", record_time)
    b.replay_clip(recognizer, cfg.seq_len, torch.zeros(3, 21, 3), fps=10)
    assert times[1] - times[0] == pytest.approx(0.1)
    assert times[2] - times[1] == pytest.approx(0.1)
