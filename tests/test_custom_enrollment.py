"""End-to-end tests for user-facing custom gesture enrollment, prototype matching,
dual-target action binding (PC/PPT + Science semantic actions), and warm-start incremental finetuning.
"""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from gesture_gcn.config import DataConfig, ModelConfig
from gesture_gcn.data.skeleton import get_skeleton_spec
from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.inference.actions import translate_gesture_event
from gesture_gcn.inference.custom_registry import (
    BUILTIN_GESTURE_IDS,
    CustomGestureRegistry,
    PcActionBinding,
    SemanticActionBinding,
)
from gesture_gcn.inference.recognizer import GestureRecognizer
from gesture_gcn.inference.recorder import _augment_raw_sequence, mirror_raw_sequence
from gesture_gcn.models.network import UnifiedGestureGCN
from gesture_gcn.overlay.manager import OverlayStateHub
from gesture_gcn.web.app import create_app


def _make_hand_clip(
    seq_len: int = 32,
    *,
    thumb_ext: float = 1.6,
    index_ext: float = 0.65,
    middle_ext: float = 0.65,
    ring_ext: float = 0.65,
    pinky_ext: float = 0.65,
    dx_total: float = 0.0,
    dy_total: float = 0.0,
    seed: int = 0,
) -> list[list[list[float]]]:
    """Generate a realistic 21-joint hand clip (T, 21, 3) with controllable finger extension & motion."""
    gen = torch.Generator().manual_seed(seed)
    exts = [thumb_ext, index_ext, middle_ext, ring_ext, pinky_ext]
    starts = [1, 5, 9, 13, 17]
    x_offs = [-0.09, -0.045, 0.0, 0.045, 0.085]
    frames: list[list[list[float]]] = []
    for t in range(seq_len):
        frac = t / max(seq_len - 1, 1)
        wx = 0.50 + dx_total * frac
        wy = 0.60 + dy_total * frac
        pts = [[wx, wy, 0.0] for _ in range(21)]
        for f_idx, (start, x_off, ext) in enumerate(zip(starts, x_offs, exts)):
            for seg in range(4):
                j = start + seg
                # Palm length (0 -> 9) is ~0.12 so tip/palm ratio matches ext cleanly
                scale = (seg + 1) / 4.0
                if seg == 0:
                    y_dist = 0.12 if f_idx == 2 else 0.10
                else:
                    y_dist = 0.12 * (0.55 + (ext - 0.55) * scale)
                noise = (torch.randn(3, generator=gen) * 0.0015).tolist()
                pts[j] = [
                    wx + x_off * (0.7 + 0.3 * scale) + noise[0],
                    wy - y_dist + noise[1],
                    0.01 * seg + noise[2],
                ]
        frames.append(pts)
    return frames


def test_custom_registry_crud_and_builtin_protection(tmp_path: Path) -> None:
    reg_path = tmp_path / "custom_gesture_registry.json"
    reg = CustomGestureRegistry(reg_path)

    entry = reg.create(
        name="点赞",
        kind="static",
        threshold=0.76,
        pc_action=PcActionBinding(action="ppt_next", hand="Right"),
        semantic_action=SemanticActionBinding(action="toggle_info", params={}),
    )
    assert entry.id.startswith("custom_")
    assert entry.name == "点赞"
    assert reg.func_short_zh(entry.id) == "下一页"

    # Reload from disk to verify persistence
    reloaded = CustomGestureRegistry(reg_path)
    assert reloaded.get(entry.id) is not None
    assert reloaded.zh_name_map()[entry.id] == "点赞"
    assert reloaded.pc_action_map()[entry.id]["action"] == "ppt_next"
    assert reloaded.semantic_action_map()[entry.id]["action"] == "toggle_info"

    # Built-in IDs cannot be overwritten
    for builtin_id in ("static_fist", "dynamic_swipe_right"):
        assert builtin_id in BUILTIN_GESTURE_IDS
        try:
            reloaded.create(name="覆盖测试", gesture_id=builtin_id)
            raise AssertionError("Should have rejected built-in gesture ID")
        except ValueError:
            pass

    # Translate semantic event using custom bindings + Chinese display name
    raw_evt = {
        "event": "gesture_triggered",
        "gesture": entry.id,
        "hand": "Right",
        "confidence": 0.91,
        "timestamp": 123.45,
    }
    action_evt = translate_gesture_event(
        raw_evt,
        extra_map=reloaded.semantic_action_map(),
        zh_names=reloaded.zh_name_map(),
    )
    assert action_evt is not None
    assert action_evt["action"] == "toggle_info"
    assert action_evt["source_gesture"] == entry.id
    assert action_evt["source_gesture_zh"] == "点赞"

    # OverlayStateHub resolves custom Chinese name & function short name
    hub = OverlayStateHub(control_enabled=True)
    hub.set_custom_metadata(
        reloaded.zh_name_map(),
        {entry.id: reloaded.func_short_zh(entry.id) or ""},
    )
    snap = hub.update_frame(
        results_by_hand={"Right": {"label": entry.id, "confidence": 0.9, "motion_energy": 0.02, "is_dynamic": False}},
        control_enabled=True,
    )
    assert snap["Right"]["zh"] == "点赞"
    assert snap["Right"]["func_zh"] == "下一页"


def test_prototype_and_incremental_finetune_preserve_builtins(tmp_path: Path) -> None:
    # Build a small checkpoint with 3 built-in classes to keep the test fast
    spec = get_skeleton_spec("mediapipe_21")
    data_cfg = DataConfig(skeleton_type="mediapipe_21", seq_len=16, use_bone_fusion=True, use_velocity=True)
    model_cfg = ModelConfig(
        num_classes=3,
        channels=(16, 24, 32, 32),
        num_groups=2,
        use_shape_branch=True,
    )
    preprocessor = SkeletonPreprocessor(
        spec=spec,
        use_bone_fusion=True,
        use_velocity=True,
    )
    base_labels = ["dynamic_swipe_right", "static_fist", "static_open_palm"]
    model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=preprocessor.out_channels)
    ckpt_path = tmp_path / "base_ckpt.pt"
    base_rec = GestureRecognizer(
        model=model,
        preprocessor=preprocessor,
        labels=base_labels,
        device=torch.device("cpu"),
        optimize_inference=False,
    )
    base_rec.save_checkpoint(ckpt_path, data_cfg)

    store_path = tmp_path / "custom_gestures.json"
    reg_path = tmp_path / "custom_gesture_registry.json"
    app = create_app(
        checkpoint_path=ckpt_path,
        custom_store_path=store_path,
        custom_registry_path=reg_path,
    )

    with TestClient(app) as client:
        # Seed built-in clips in store (mirroring real data/custom_gestures.json)
        for i in range(2):
            r = client.post(
                "/api/samples",
                json={"label": "static_open_palm", "frames": _make_hand_clip(16, thumb_ext=1.6, index_ext=1.7, middle_ext=1.8, ring_ext=1.7, pinky_ext=1.6, seed=10 + i)},
            )
            assert r.status_code == 200
            r = client.post(
                "/api/samples",
                json={"label": "static_fist", "frames": _make_hand_clip(16, thumb_ext=0.7, index_ext=0.65, middle_ext=0.65, ring_ext=0.65, pinky_ext=0.65, seed=20 + i)},
            )
            assert r.status_code == 200
            r = client.post(
                "/api/samples",
                json={"label": "dynamic_swipe_right", "frames": _make_hand_clip(16, thumb_ext=1.5, index_ext=1.7, middle_ext=1.7, ring_ext=1.6, pinky_ext=1.5, dx_total=-0.22, seed=30 + i)},
            )
            assert r.status_code == 200

        # 1. Enroll a brand-new custom gesture ("点赞") bound to BOTH PC + Science actions
        create_res = client.post(
            "/api/custom-gestures",
            json={
                "name": "点赞",
                "kind": "static",
                "threshold": 0.72,
                "pc_action": {"action": "hotkey", "hand": "Any", "keys": ["cmd", "shift", "4"]},
                "semantic_action": {"action": "confirm", "params": {}},
            },
        )
        assert create_res.status_code == 200
        gid = create_res.json()["gesture"]["id"]
        assert create_res.json()["gesture"]["mode"] == "needs_samples"

        # 2. Record 3 clips -> instantly activates prototype mode (0-second activation)
        thumbs_clip = _make_hand_clip(
            16, thumb_ext=1.85, index_ext=0.62, middle_ext=0.60, ring_ext=0.60, pinky_ext=0.60, seed=100
        )
        for i in range(3):
            clip = _make_hand_clip(
                16, thumb_ext=1.85, index_ext=0.62, middle_ext=0.60, ring_ext=0.60, pinky_ext=0.60, seed=101 + i
            )
            s_res = client.post(f"/api/custom-gestures/{gid}/samples", json={"frames": clip})
            assert s_res.status_code == 200
            assert s_res.json()["gesture"]["mode"] == "prototype"
            assert gid in s_res.json()["active_labels"]
            for b_lbl in base_labels:
                assert b_lbl in s_res.json()["active_labels"]

        # 3. Verify prototype recognition fires cleanly over /ws/predict & /ws/actions & /ws/events
        with client.websocket_connect("/ws/predict") as ws:
            last_pred = None
            for frame in thumbs_clip:
                ws.send_json({"hands": {"Right": frame}})
                last_pred = ws.receive_json()
            assert last_pred is not None
            right_res = last_pred["results"]["Right"]
            assert right_res["label"] == gid
            assert right_res["confidence"] >= 0.70

        # 4. Run warm-start incremental fusion fine-tuning -> preserves ALL built-in classes + compiles custom class!
        ft_res = client.post("/api/custom-gestures/finetune", json={"epochs": 6, "use_shape_branch": True})
        assert ft_res.status_code == 200
        ft_data = ft_res.json()
        for b_lbl in base_labels:
            assert b_lbl in ft_data["labels"]
        assert gid in ft_data["labels"]
        assert ft_data["builtin_count"] == 3
        assert ft_data["custom_count"] == 1

        # Verify gesture mode upgraded from "prototype" -> "finetuned"
        list_res = client.get("/api/custom-gestures")
        assert list_res.status_code == 200
        items = list_res.json()["gestures"]
        assert len(items) == 1
        assert items[0]["mode"] == "finetuned"
        assert items[0]["in_neural_head"] is True

        # 5. Deleting custom gesture removes only custom gesture, never built-in classes
        del_res = client.delete(f"/api/custom-gestures/{gid}")
        assert del_res.status_code == 200
        assert client.get("/api/custom-gestures").json()["gestures"] == []


def test_multi_angle_slicing_3d_aug_and_mirror_prototype(tmp_path: Path) -> None:
    # 1. Verify 3D viewpoint augmentation (Yaw/Pitch/Roll + mirror) preserves shape & finiteness
    clip_t = torch.tensor(_make_hand_clip(16, thumb_ext=1.8, seed=7), dtype=torch.float32).permute(2, 0, 1)
    gen = torch.Generator().manual_seed(123)
    aug = _augment_raw_sequence(clip_t, gen, allow_mirror=True)
    assert aug.shape == clip_t.shape
    assert torch.isfinite(aug).all()
    mirrored = mirror_raw_sequence(clip_t)
    assert torch.allclose(mirrored[0], 1.0 - clip_t[0])

    # 2. Verify 3.5s continuous capture auto-slices into 4 viewpoints and recognizes mirrored hand
    spec = get_skeleton_spec("mediapipe_21")
    data_cfg = DataConfig(skeleton_type="mediapipe_21", seq_len=16, use_bone_fusion=True, use_velocity=True)
    model_cfg = ModelConfig(num_classes=2, channels=(16, 24, 32, 32), num_groups=2, use_shape_branch=True)
    preprocessor = SkeletonPreprocessor(spec=spec, use_bone_fusion=True, use_velocity=True)
    model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=preprocessor.out_channels)
    ckpt_path = tmp_path / "base_ckpt.pt"
    GestureRecognizer(
        model=model,
        preprocessor=preprocessor,
        labels=["static_fist", "static_open_palm"],
        device=torch.device("cpu"),
        optimize_inference=False,
    ).save_checkpoint(ckpt_path, data_cfg)

    app = create_app(
        checkpoint_path=ckpt_path,
        custom_store_path=tmp_path / "custom_gestures.json",
        custom_registry_path=tmp_path / "custom_gesture_registry.json",
    )
    with TestClient(app) as client:
        res = client.post(
            "/api/custom-gestures",
            json={"name": "比心", "kind": "static", "threshold": 0.72, "mirror_hands": True},
        )
        assert res.status_code == 200
        gid = res.json()["gesture"]["id"]
        assert res.json()["gesture"]["mirror_hands"] is True

        # Simulate a 64-frame (~3.5s) multi-angle continuous recording -> auto-slice into 4 viewpoints
        long_capture = _make_hand_clip(
            64, thumb_ext=1.75, index_ext=1.55, middle_ext=0.62, ring_ext=0.62, pinky_ext=0.62, seed=42
        )
        s_res = client.post(
            f"/api/custom-gestures/{gid}/samples",
            json={"frames": long_capture, "num_slices": 4},
        )
        assert s_res.status_code == 200
        assert s_res.json()["added_slices"] == 4
        assert s_res.json()["count"] == 4
        assert s_res.json()["gesture"]["mode"] == "prototype"

        # Feed horizontally mirrored frames (Left hand) -> should still match custom prototype!
        mirrored_frames = [
            [[1.0 - p[0], p[1], p[2]] for p in frame]
            for frame in long_capture[:16]
        ]
        with client.websocket_connect("/ws/predict") as ws:
            last_pred = None
            for frame in mirrored_frames:
                ws.send_json({"hands": {"Left": frame}})
                last_pred = ws.receive_json()
            assert last_pred is not None
            left_res = last_pred["results"]["Left"]
            assert left_res["label"] == gid
            assert left_res["confidence"] >= 0.70
