"""Comprehensive tests covering online training hardening, GCN/JIT optimizations,
3D worldLandmarks fusion, 2D pointer damping, overlay/multi-tab isolation, cases ZIP bundle,
Docker packaging, macOS native laser pointer build, and GESTURE_API_TOKEN security.
"""

from __future__ import annotations

import base64
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from gesture_gcn.config import DataConfig, ModelConfig
from gesture_gcn.data.skeleton import get_skeleton_spec
from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.inference.motion import measure_motion
from gesture_gcn.inference.pointer import PointerTracker
from gesture_gcn.inference.recognizer import GestureRecognizer
from gesture_gcn.inference.recorder import assess_clip_quality, synthesize_builtin_anchor_clips
from gesture_gcn.models.network import UnifiedGestureGCN
from gesture_gcn.overlay.manager import OverlayStateHub, gesture_display_zh
from gesture_gcn.web.app import create_app
from gesture_gcn.web.case_store import build_ai_prompt_template, validate_case_html

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_clip(seq_len: int = 16, *, dx: float = 0.0, ext: float = 1.65) -> list[list[list[float]]]:
    starts = [1, 5, 9, 13, 17]
    x_offs = [-0.09, -0.045, 0.0, 0.045, 0.085]
    frames: list[list[list[float]]] = []
    for t in range(seq_len):
        frac = t / max(seq_len - 1, 1)
        wx = 0.50 + dx * frac
        wy = 0.55
        pts = [[wx, wy, 0.0] for _ in range(21)]
        for f_idx, (st, x_off) in enumerate(zip(starts, x_offs)):
            for seg in range(4):
                j = st + seg
                s = (seg + 1) / 4.0
                yd = 0.12 if (seg == 0 and f_idx == 2) else 0.12 * (0.55 + (ext - 0.55) * s)
                pts[j] = [wx + x_off * (0.7 + 0.3 * s), wy - yd, 0.01 * seg]
        frames.append(pts)
    return frames


def test_clip_quality_and_zero_clip_builtin_preservation_with_restore(tmp_path: Path) -> None:
    # 1. Horizontal dynamic clip with mirror_hands=True emits a clear mirror-direction warning
    horiz_clip = _make_clip(16, dx=-0.24, ext=1.7)
    q = assess_clip_quality(horiz_clip, kind="dynamic", mirror_hands=True)
    assert q["horizontal_dominant"] is True
    assert any("镜像" in w for w in q["warnings"])

    # 2. Anchor synthesis supports all 12 built-in + idle classes
    for lbl in ("dynamic_push", "dynamic_pull", "dynamic_grab_close", "static_idle"):
        anchors = synthesize_builtin_anchor_clips(lbl, seq_len=16, count=2)
        assert len(anchors) == 2 and anchors[0].shape == (3, 16, 21)

    # 3. Incremental finetune with ZERO local built-in clips still preserves all built-in classes
    #    and supports 1-click checkpoint backup & restore!
    spec = get_skeleton_spec("mediapipe_21")
    data_cfg = DataConfig(skeleton_type="mediapipe_21", seq_len=16, use_bone_fusion=True, use_velocity=True)
    model_cfg = ModelConfig(num_classes=3, channels=[16, 16], num_groups=2, use_shape_branch=True)
    pre = SkeletonPreprocessor(spec=spec, use_bone_fusion=True, use_velocity=True)
    base_labels = ["dynamic_push", "static_fist", "static_open_palm"]
    ckpt = tmp_path / "ckpt.pt"
    GestureRecognizer(
        UnifiedGestureGCN(model_cfg, spec, pre.out_channels),
        pre,
        base_labels,
        torch.device("cpu"),
        optimize_inference=False,
    ).save_checkpoint(ckpt, data_cfg)

    app = create_app(
        checkpoint_path=ckpt,
        custom_store_path=tmp_path / "store.json",
        custom_registry_path=tmp_path / "reg.json",
    )
    with TestClient(app) as client:
        gid = client.post(
            "/api/custom-gestures",
            json={"name": "横向测试", "kind": "dynamic", "mirror_hands": True},
        ).json()["gesture"]["id"]
        s_resp = client.post(f"/api/custom-gestures/{gid}/samples", json={"frames": horiz_clip}).json()
        assert s_resp["quality"]["horizontal_dominant"] is True

        # Notice: store has 0 recorded built-in clips; finetune must still keep all 3 built-ins + idle!
        ft = client.post(
            "/api/custom-gestures/finetune",
            json={"epochs": 4, "use_shape_branch": True, "include_idle_negatives": True},
        )
        assert ft.status_code == 200
        body = ft.json()
        for b in base_labels:
            assert b in body["labels"]
        assert "static_idle" in body["labels"]
        assert gid in body["labels"]
        assert "val_acc" in body
        assert body["backups"]["has_previous_backup"] is True
        assert body["backups"]["has_factory_backup"] is True

        # Restore back to factory checkpoint -> recovers original 3-class model
        restored = client.post("/api/train/restore", json={"target": "factory"})
        assert restored.status_code == 200
        assert restored.json()["labels"] == base_labels


def test_topology_cache_temporal_attn_dt_velocity_jit_prototype_and_world3d() -> None:
    spec = get_skeleton_spec("mediapipe_21")
    cfg = ModelConfig(
        num_classes=4,
        channels=[16, 32],
        num_groups=4,
        use_shape_branch=True,
        use_temporal_attn_pool=True,
    )
    model = UnifiedGestureGCN(cfg, spec, in_channels=9).eval()
    x = torch.randn(2, 9, 16, 21)
    dr = torch.rand(2, 3, 21)
    with torch.inference_mode():
        out1 = model(x, dr)
        tam = model.blocks[0].spatial_gcn.ch_tam
        assert len(tam._eval_static_cache) == 1
        out2 = model(x, dr)
        assert torch.allclose(out1, out2)
    model.train(True)
    assert len(tam._eval_static_cache) == 0
    model.eval()

    # dt-normalized velocity & robust_span
    pre = SkeletonPreprocessor(spec, use_bone_fusion=True, use_velocity=True, robust_span=True)
    raw = torch.zeros(3, 16, 21)
    raw[0] = torch.linspace(0.2, 0.6, 16)[:, None]
    f_30, _ = pre(raw, frame_dts=1.0 / 30.0, smooth_velocity=True)
    f_15, _ = pre(raw, frame_dts=1.0 / 15.0, smooth_velocity=True)
    # Twice the dt (half FPS) produces half the true speed!
    assert torch.allclose(f_15[6:, 2:-1], f_30[6:, 2:-1] * 0.5, atol=1e-4)

    # Prototype path compiles & executes via _fast_emb_runners + 3D worldLandmarks rescues foreshortening
    rec = GestureRecognizer(
        model,
        pre,
        ["static_fist", "static_open_palm", "static_peace", "dynamic_swipe_right"],
        torch.device("cpu"),
        optimize_inference=True,
    )
    jit_ok = rec.compile_for_inference(16)
    if hasattr(torch.jit, "trace"):
        assert jit_ok is True
        assert 16 in rec._fast_emb_runners
    else:  # TorchScript removed from this PyTorch build: must degrade to eager, not crash
        assert jit_ok is False
    proto_clip = torch.tensor(_make_clip(16, ext=1.7), dtype=torch.float32).permute(2, 0, 1)
    proto = rec.build_prototype("custom_wave", "static", [proto_clip], threshold=0.70)
    rec.set_custom_prototypes([proto])
    pred_map = rec.predict_batch({"Right": proto_clip})
    assert "custom_wave" in pred_map["Right"].probabilities

    # 2D foreshortened index+middle pointing at camera (tiny 2D r_idx/r_mid) rescued by 3D world_seq
    seq_2d = torch.zeros(3, 8, 21)
    seq_2d[1, :, 9] = -0.12  # palm scale = 0.12
    seq_2d[1, :, 5] = -0.10
    seq_2d[1, :, 8] = -0.11  # foreshortened in 2D!
    seq_2d[1, :, 12] = -0.11
    world_3d = torch.zeros(3, 8, 21)
    world_3d[1, :, 9] = -0.08  # 8 cm palm in 3D
    for f_start, x_off in ((5, -0.02), (9, 0.02)):
        for seg in range(4):
            # Extended straight along Z toward camera!
            world_3d[0, :, f_start + seg] = x_off
            world_3d[1, :, f_start + seg] = -0.08
            world_3d[2, :, f_start + seg] = -0.025 * (seg + 1)
    geo_2d_only = rec._finger_geometry(seq_2d)
    geo_3d_fused = rec._finger_geometry(seq_2d, world_seq=world_3d)
    assert geo_2d_only["r_idx"] < 1.10
    assert geo_3d_fused["r_idx"] > 1.35 and geo_3d_fused["s_idx"] > 0.90


def test_pointer_2d_speed_and_fast_subwindow_motion() -> None:
    # Fast 4-step swipe at the end of an 8-frame resting sequence is caught by 5f subwindow
    seq = torch.zeros(3, 12, 21)
    seq[1, :, 9] = -0.14
    for tip in (8, 12, 16, 20):
        seq[1, :, tip] = -0.26
    seq[0, :, 4] = -0.10
    seq[1, :, 4] = -0.12
    # Stationary until last 4 steps, then brisk 3-step smooth right-swipe (-x)
    offsets = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.47, 0.43, 0.405]
    for t, ox in enumerate(offsets):
        seq[0, t, :] += ox
    m = measure_motion(seq)
    assert m is not None and m.swipe == "dynamic_swipe_right"

    # Diagonal motion gives higher X response under 2D isotropic velocity than pure 1D X motion
    def _lm(px: float, py: float) -> list[list[float]]:
        pts = [[px, py, 0.0] for _ in range(21)]
        pts[9] = [px, py + 0.14, 0.0]
        pts[4] = [px, py + 0.10, 0.0]
        pts[8] = [px, py + 0.28, 0.0]
        return pts

    t_1d = PointerTracker("Right", predict_horizon_ms=0.0)
    t_2d = PointerTracker("Right", predict_horizon_ms=0.0)
    t_1d.update(_lm(0.50, 0.50), ts=1.0)
    t_2d.update(_lm(0.50, 0.50), ts=1.0)
    f_1d = t_1d.update(_lm(0.53, 0.50), ts=1.033)
    f_2d = t_2d.update(_lm(0.53, 0.62), ts=1.033)
    assert f_1d is not None and f_2d is not None
    assert f_2d.x > f_1d.x


def test_overlay_labels_guard_status_multitab_and_inline_pointer(tmp_path: Path) -> None:
    assert gesture_display_zh("combo_two_hand_peace") == "双剪刀"
    assert gesture_display_zh("combo_two_hand_ok") == "双手OK"
    hub = OverlayStateHub(control_enabled=True)
    snap = hub.update_frame(
        results_by_hand={
            "Right": {
                "label": "static_peace",
                "confidence": 0.9,
                "motion_energy": 0.01,
                "is_dynamic": False,
                "guard_status": "out_of_zone",
            }
        },
        control_enabled=True,
    )
    assert snap["Right"]["func_zh"] == "区域外"

    app = create_app(
        checkpoint_path=PROJECT_ROOT / "checkpoints/unified_gesture_gcn.pt",
        custom_store_path=tmp_path / "store.json",
        custom_registry_path=tmp_path / "reg.json",
    )
    client = TestClient(app)
    client.post("/api/profiles/active", json={"id": "science"})
    frame = _make_clip(1)[0]
    with (
        client.websocket_connect("/ws/overlay") as ov_ws,
        client.websocket_connect("/ws/pointer") as ptr_sub,
        client.websocket_connect("/ws/predict") as ws_a,
    ):
        ov_ws.receive_json()
        ptr_sub.send_json({"action": "subscribe"})
        assert ptr_sub.receive_json()["status"] == "subscribed"

        with client.websocket_connect("/ws/predict") as ws_b:
            ws_a.send_json({"hands": {"Right": frame}, "pointer": True, "t": 1000})
            ws_a.receive_json()
            ov_ws.receive_json()
            ptr_msg = ptr_sub.receive_json()
            assert ptr_msg["type"] == "pointer_batch"
            assert ptr_msg["frames"][0]["hand"] == "Right"

            ws_b.send_json({"hands": {"Left": frame}})
            ws_b.receive_json()
            ov_ws.receive_json()
        # ws_b disconnected while ws_a is still open -> overlay must NOT reset ws_a's active hand!
        st = client.get("/api/overlay/status").json()["state"]
        assert st["Right"]["detected"] is True


def test_cases_edit_zip_bundle_docker_and_security(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Prompt template & deep external URL detection
    prompt = build_ai_prompt_template("电磁铁", "小学六年级")
    assert "PointerStreamClient" in prompt
    assert "text/csv;charset=utf-8" in prompt
    css_leak = validate_case_html(
        '<html><style>@import url("https://evil.cdn/font.css");</style>'
        '<script src="/static/gesture-sdk.js"></script></html>'
    )
    assert css_leak["offline_ready"] is False and len(css_leak["warnings"]) == 1

    # 2. Dockerfile packages checkpoints
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY checkpoints ./checkpoints" in dockerfile

    # 3. Case edit + ZIP bundle export & import into fresh store
    app1 = create_app(cases_dir=tmp_path / "cases1")
    c1 = TestClient(app1)
    html = (
        '<!DOCTYPE html><html><head><title>杠杆</title></head><body>'
        '<canvas id="c"></canvas><script src="/static/gesture-sdk.js"></script>'
        '<script>const p = new PointerStreamClient();</script></body></html>'
    )
    created = c1.post("/api/cases/upload", json={"filename": "lever.html", "html": html}).json()["case"]
    cid = created["id"]
    patched = c1.patch(f"/api/cases/{cid}", json={"title": "杠杆与滑轮升级版", "grade": "小学六年级"})
    assert patched.status_code == 200 and patched.json()["case"]["title"] == "杠杆与滑轮升级版"
    zip_bytes = c1.get("/api/cases/export.zip").content
    assert len(zip_bytes) > 50

    app2 = create_app(cases_dir=tmp_path / "cases2")
    c2 = TestClient(app2)
    imp = c2.post(
        "/api/cases/import",
        json={"zip_base64": base64.b64encode(zip_bytes).decode("ascii")},
    )
    assert imp.status_code == 200 and imp.json()["imported"] == 1
    assert any(x["title"] == "杠杆与滑轮升级版" for x in c2.get("/api/cases").json()["cases"])

    # 4. Opaque-origin WS cannot toggle host control on /ws/overlay
    with c2.websocket_connect("/ws/overlay", headers={"Origin": "null"}) as ov_null:
        init_msg = ov_null.receive_json()
        assert init_msg["control_enabled"] is True
        ov_null.send_json({"action": "toggle_control"})
        err_msg = ov_null.receive_json()
        assert "forbidden" in err_msg.get("error", "")
    assert c2.get("/api/control/config").json()["enabled"] is True

    # 5. GESTURE_API_TOKEN protects mutating HTTP endpoints and WebSockets
    monkeypatch.setenv("GESTURE_API_TOKEN", "secret-classroom-token")
    assert c2.post("/api/control/config", json={"enabled": False}).status_code == 401
    assert (
        c2.post(
            "/api/control/config",
            json={"enabled": False},
            headers={"X-Gesture-Token": "secret-classroom-token"},
        ).status_code
        == 200
    )
    with pytest.raises(WebSocketDisconnect), c2.websocket_connect("/ws/events"):
        pass
    with c2.websocket_connect("/ws/events?token=secret-classroom-token") as authed_ws:
        assert authed_ws.receive_json()["event"] == "connected"


def test_controller_cache_and_macos_laser_compile() -> None:
    spec = importlib.util.spec_from_file_location("pc_mod", PROJECT_ROOT / "scripts/pc_controller.py")
    assert spec is not None and spec.loader is not None
    pc_mod = importlib.util.module_from_spec(spec)
    sys.modules["pc_mod"] = pc_mod
    spec.loader.exec_module(pc_mod)

    mac_exec = pc_mod.create_executor(dry_run=False, platform_name="darwin", presentation_app="auto")
    mac_exec.note_foreground_process("Keynote", "汇报.key")
    assert mac_exec._detect_presentation_app() == "keynote"

    if sys.platform == "darwin":
        res = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts/laser_pointer.py"), "--compile-only"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr


def test_recognizer_degrades_to_eager_when_torchscript_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """PyTorch builds without torch.jit.trace must not crash app start-up (CI regression)."""
    cfg = ModelConfig(hidden_dim=16, num_blocks=1, num_classes=4)
    spec = get_skeleton_spec("mediapipe_21")
    pre = SkeletonPreprocessor(spec=spec, use_velocity=True)
    model = UnifiedGestureGCN(cfg=cfg, spec=spec, in_channels=pre.out_channels).eval()
    rec = GestureRecognizer(
        model,
        pre,
        ["static_fist", "static_open_palm", "static_peace", "dynamic_swipe_right"],
        torch.device("cpu"),
        optimize_inference=True,
    )
    monkeypatch.delattr(torch.jit, "trace", raising=False)
    assert rec.compile_for_inference(16) is False
    out = rec.predict_batch({"Right": torch.tensor(_make_clip(16), dtype=torch.float32).permute(2, 0, 1)})
    assert "Right" in out
