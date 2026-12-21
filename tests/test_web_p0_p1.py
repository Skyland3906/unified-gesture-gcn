"""Integration tests for the P0/P1 endpoints: latency, pointer stream, scenario profiles.

These boot the real FastAPI app (using the shipped checkpoint), so they need
torch + fastapi. The pure-logic counterparts live in ``test_pointer_profiles.py``.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gesture_gcn.inference.recognizer import GestureRecognizer, PredictionResult
from gesture_gcn.web.app import create_app


def _hand(palm_x: float = 0.4, pinch_ratio: float = 1.4) -> list[list[float]]:
    lm = [[palm_x, 0.5, 0.0] for _ in range(21)]
    lm[0] = [palm_x, 0.5, 0.0]
    lm[9] = [palm_x, 0.64, 0.0]
    lm[4] = [palm_x, 0.60, 0.0]
    lm[8] = [palm_x, 0.60 + pinch_ratio * 0.14, 0.0]
    return lm


def _client(tmp_path: Path) -> TestClient:
    app = create_app(
        cases_dir=tmp_path / "cases",
        custom_store_path=tmp_path / "custom.json",
    )
    return TestClient(app)


def test_status_exposes_latency_and_profile(tmp_path: Path) -> None:
    client = _client(tmp_path)
    body = client.get("/api/status").json()

    assert body["profile"]["active"] in {"ppt", "science", "idle"}
    assert "stages" in body["latency"]
    for stage in ("capture_to_server", "infer", "decision", "broadcast", "actuation"):
        assert stage in body["latency"]["stages"]
    assert body["latency"]["budget_ms"]["target_p95"] == 300.0

    # P0 preset is active by default, while classic defaults stay untouched
    assert body["control"]["dynamic_hold_frames"] == 2
    assert body["control"]["cooldown_sec"] == 0.55
    assert body["control"]["max_triggers_per_sec"] == 6


def test_latency_endpoint_accumulates_samples(tmp_path: Path) -> None:
    client = _client(tmp_path)
    res = client.post("/api/latency", json={"stage": "actuation", "samples": [18.0, 22.0, 30.0]})
    assert res.status_code == 200 and res.json()["count"] == 3

    stages = client.get("/api/latency").json()["stages"]
    assert stages["actuation"]["count"] == 3
    assert 18.0 <= stages["actuation"]["p50"] <= 30.0

    client.post("/api/latency/reset")
    assert client.get("/api/latency").json()["stages"]["actuation"]["count"] == 0


def test_profile_switch_blocks_conflicting_actions(tmp_path: Path) -> None:
    client = _client(tmp_path)

    listing = client.get("/api/profiles").json()
    assert [p["id"] for p in listing["profiles"]] == ["ppt", "science", "idle"]

    science = client.post("/api/profiles/active", json={"id": "science"}).json()
    assert science["active"] == "science"
    assert science["active_profile"]["system_control"] is False
    assert "ppt_*" in science["active_profile"]["blocked_actions"]

    # Foreground PowerPoint auto-switches back to the PPT profile
    ctx = client.post(
        "/api/profiles/context",
        json={"process": "powerpnt.exe", "title": "第二章 简单电路.pptx", "auto": True},
    ).json()
    assert ctx["matched"] == "ppt"
    assert ctx["switched"] is True
    assert ctx["active"] == "ppt"

    # Unknown foreground app leaves the current profile alone
    ctx2 = client.post(
        "/api/profiles/context", json={"process": "notepad.exe", "title": "无标题", "auto": True}
    ).json()
    assert ctx2["matched"] is None and ctx2["switched"] is False

    idle = client.post("/api/profiles/active", json={"id": "idle"}).json()
    assert idle["control"]["enabled"] is False
    assert client.get("/api/status").json()["control"]["enabled"] is False

    client.post("/api/profiles/active", json={"id": "ppt"})
    assert client.get("/api/status").json()["control"]["enabled"] is True

    missing = client.post("/api/profiles/active", json={"id": "nope"})
    assert missing.status_code == 404


def test_pointer_schema_and_websocket_stream(tmp_path: Path) -> None:
    client = _client(tmp_path)

    schema = client.get("/api/pointer/schema").json()
    assert schema["ws_endpoint"] == "/ws/pointer"
    assert "pinching" in schema["fields"]

    base_ms = int(time.time() * 1000)

    with client.websocket_connect("/ws/pointer") as ws:
        ws.send_json({"hands": {"Right": _hand(0.4)}, "t": base_ms})
        msg = ws.receive_json()

        assert msg["type"] == "pointer_batch"
        frames = msg["frames"]
        assert len(frames) == 1
        frame = frames[0]
        assert frame["hand"] == "Right"
        assert abs(frame["x"] - 0.4) < 0.1
        assert frame["pinching"] is False
        assert frame["t"] == base_ms

        # Closing the pinch for a few frames latches the state on the server side
        for step in range(4):
            ws.send_json(
                {
                    "hands": {"Right": _hand(0.4, pinch_ratio=0.2)},
                    "t": base_ms + 33 * (step + 1),
                }
            )
            msg = ws.receive_json()
        assert msg["frames"][0]["pinching"] is True

        # A lost hand is reported explicitly instead of silently freezing the cursor
        ws.send_json({"hands": {"Right": []}, "t": base_ms + 33 * 6})
        lost = ws.receive_json()
        assert lost["frames"][0]["type"] == "pointer_lost"


def test_pointer_stream_fans_out_to_passive_subscribers(tmp_path: Path) -> None:
    """The laser overlay never sends landmarks; it must still receive frames from a producer."""
    client = _client(tmp_path)

    with client.websocket_connect("/ws/pointer") as listener:
        listener.send_json({"action": "subscribe"})
        assert listener.receive_json()["status"] == "subscribed"

        with client.websocket_connect("/ws/pointer") as producer:
            producer.send_json({"hands": {"Right": _hand(0.42)}, "t": int(time.time() * 1000)})
            own = producer.receive_json()
            assert own["type"] == "pointer_batch"

            mirrored = listener.receive_json()
            assert mirrored["type"] == "pointer_batch"
            assert mirrored["frames"][0]["hand"] == "Right"
            assert abs(mirrored["frames"][0]["x"] - 0.42) < 0.1


def test_index_reports_latency_chip_and_profile_picker(tmp_path: Path) -> None:
    client = _client(tmp_path)
    html = client.get("/").text
    ws_js = client.get("/static/studio-ws.js").text

    assert 'id="latChip"' in html
    assert 'id="profileSelect"' in html
    assert "/static/studio-ws.js" in html
    assert "wsInflight < WS_MAX_INFLIGHT" in ws_js
    assert "pointerWs" in ws_js


def test_index_ships_track_driven_frame_pump(tmp_path: Path) -> None:
    """Background tabs throttle timers to ~1 FPS; the pump must be driven by camera frames."""
    client = _client(tmp_path)
    html = client.get("/").text
    cam_js = client.get("/static/studio-camera.js").text

    assert "/static/studio-camera.js" in html
    assert "MediaStreamTrackProcessor" in cam_js
    assert "FRAME_PUMP_SRC" in cam_js
    assert "__framePumpStats" in cam_js
    # the timer path must stand down once the pump is live
    assert "framePump.active && framePump.sessionId === sessionId) return;" in cam_js
    # a frame arrives as an ImageBitmap, so the canvas source is no longer hardcoded to <video>
    assert "procCtx.drawImage(pumpFrame || video" in cam_js


def test_labs_wire_pinch_air_grab(tmp_path: Path) -> None:
    """All 3D and 2D labs must subscribe to the pointer stream for continuous pinch-drag."""
    client = _client(tmp_path)

    for route, target_prop in (
        ("/science", "targetCamYaw"),
        ("/microscope", "targetOrbitYaw"),
        ("/optics", "state.targetAngle"),
        ("/pendulum", "state.L"),
        ("/lens", "state.u"),
        ("/circuit", "state.rheostatContinuous"),
    ):
        html = client.get(route).text
        assert "PointerStreamClient" in html, route
        assert "__airGrab" in html, route
        assert '"pinchstart"' in html, route
        assert '"pinchend"' in html, route
        assert '"drag"' in html, route
        assert target_prop in html, route


def test_partial_control_toggle_keeps_responsive_settings(tmp_path: Path) -> None:
    client = _client(tmp_path)
    url = "/api/control/config"
    initial = client.get(url).json()
    for enabled in (False, True):
        updated = client.post(url, json={"enabled": enabled}).json()
        assert updated == {**initial, "enabled": enabled}
    assert client.post(url, json={"dynamic_hold_frames": 0}).status_code == 422
    assert (
        client.post(url, json={"dynamic_hold_frames": None}).json()["dynamic_hold_frames"] is None
    )


@pytest.mark.parametrize("batch", [True, False])
def test_science_routes_swipe_only_to_web(tmp_path: Path, monkeypatch, batch: bool) -> None:
    def predict(self, seqs):
        pred = PredictionResult("dynamic_swipe_right", 0.98, {}, 0.3, True, 1.0, 0.8)
        return {key: pred for key in seqs}

    monkeypatch.setattr(GestureRecognizer, "predict_batch", predict)
    t = int(time.time() * 1000) - 30
    frame = {"hands": {"Right": _hand()}} if batch else {"landmarks": _hand(), "hand": "Right"}
    with _client(tmp_path) as client:
        client.post("/api/profiles/active", json={"id": "science"})
        with (
            client.websocket_connect("/ws/events") as pc,
            client.websocket_connect("/ws/actions") as web,
            client.websocket_connect("/ws/predict") as source,
        ):
            assert pc.receive_json()["event"] == web.receive_json()["event"] == "connected"
            source.send_json({**frame, "t": t})
            source.receive_json()
            # Profile change is a sentinel on both streams, so missing events cannot hang this test.
            client.post("/api/profiles/active", json={"id": "ppt"})
            assert pc.receive_json()["event"] == "profile_changed"
            assert web.receive_json()["action"] == "navigate"
            assert web.receive_json()["event"] == "profile_changed"
            source.send_json({**frame, "t": t})
            source.receive_json()
            client.post("/api/profiles/active", json={"id": "idle"})
            assert pc.receive_json()["frame_ts_ms"] == t
            assert web.receive_json()["action"] == "navigate"
        assert client.post("/api/actions/trigger", json={"action": "zoom"}).status_code == 403


def test_pointer_loss_on_reset_and_disconnect(tmp_path: Path) -> None:
    with _client(tmp_path) as client, client.websocket_connect("/ws/pointer") as listener:
        listener.send_json({"action": "subscribe"})
        assert listener.receive_json()["status"] == "subscribed"
        with client.websocket_connect("/ws/pointer") as source:
            source.send_json({"hands": {"Right": _hand(), "Left": _hand(0.6)}, "t": 1000})
            result = source.receive_json()
            assert listener.receive_json()["source"] == result["source"]
            source.send_json({"action": "reset", "hand": "Left"})
            assert source.receive_json()["status"] == "reset"
            assert listener.receive_json()["frames"] == [{"type": "pointer_lost", "hand": "Left"}]
        # Use a second producer as a sentinel after disconnect.
        with client.websocket_connect("/ws/pointer") as other:
            other.send_json({"hands": {"Right": _hand(0.1)}})
            other.receive_json()
            loss = listener.receive_json()
            assert loss["source"] == result["source"]
            assert loss["frames"] == [{"type": "pointer_lost", "hand": "Right"}]
        assert client.get("/api/latency").json()["stages"]["capture_to_server"]["count"] == 0


def test_latency_rejects_invalid_or_empty_batches(tmp_path: Path) -> None:
    client = _client(tmp_path)
    for body in ({}, {"samples": []}, {"samples": [-1]}, {"stage": "unknown", "value_ms": 1}):
        assert client.post("/api/latency", json=body).status_code == 422
    resp = client.post("/api/latency", json={"stage": "frame_to_key", "samples": [30, 50]})
    assert resp.status_code == 200
    assert client.get("/api/status").json()["latency"]["budget_ms"]["measured_p95"] == 49


def test_swipe_travel_is_directional_and_distance_invariant() -> None:
    import torch

    for scale in (0.06, 0.25):
        seq = torch.zeros(3, 24, 21)
        seq[1, :, 9] = scale
        seq[0, :, :] = torch.linspace(0, -scale * 0.8, 24)[:, None]
        assert GestureRecognizer._swipe_travel("dynamic_swipe_right", seq) == pytest.approx(0.8)
        assert GestureRecognizer._swipe_travel("dynamic_swipe_left", seq) < 0
        assert GestureRecognizer._swipe_travel("dynamic_swipe_down", seq) == 0


def test_foreground_changes_respect_manual_pause(tmp_path: Path) -> None:
    client = _client(tmp_path)
    client.post("/api/control/config", json={"enabled": False})
    for process, title, profile in (
        ("Google Chrome", "凸透镜成像 · 小学科学手势互动实验室", "science"),
        ("Google Chrome", "简单电路与串并联 · 小学科学手势互动实验室", "science"),
        ("Microsoft PowerPoint", "demo.pptx", "ppt"),
    ):
        res = client.post("/api/profiles/context", json={"process": process, "title": title}).json()
        assert res["active"] == profile and res["control"]["enabled"] is False
    assert client.post("/api/control/config", json={"enabled": True}).json()["enabled"]


def test_active_science_case_auto_guards_pc_control(tmp_path: Path, monkeypatch) -> None:
    def fake_predict(self, seqs):
        pred = PredictionResult("dynamic_swipe_right", 0.98, {}, 0.3, True, 1.0, 0.8)
        return {k: pred for k in seqs}

    monkeypatch.setattr(GestureRecognizer, "predict_batch", fake_predict)

    with _client(tmp_path) as client:
        client.post("/api/profiles/active", json={"id": "ppt"})
        with (
            client.websocket_connect("/ws/events") as pc,
            client.websocket_connect("/ws/actions") as case_ws,
            client.websocket_connect("/ws/predict") as predict,
        ):
            assert pc.receive_json()["event"] == case_ws.receive_json()["event"] == "connected"

            # Case tab opens & focuses -> automatically enters science guard (no OS key bleed)
            case_ws.send_json({"action": "client_state", "active": True, "visible": True, "page": "/cases/custom"})
            assert pc.receive_json()["active"] == "science"
            assert case_ws.receive_json()["active"] == "science"

            # Even if --auto-profile transiently reports PowerPoint while the case is focused, stay in science
            ctx_blocked = client.post(
                "/api/profiles/context",
                json={"process": "Microsoft PowerPoint", "title": "slides.pptx", "auto": True},
            ).json()
            assert ctx_blocked["active"] == "science"

            # Swiping drives ONLY /ws/actions, never /ws/events (sentinel verifies pc got no gesture)
            predict.send_json({"hands": {"Right": _hand()}})
            predict.receive_json()
            assert case_ws.receive_json()["action"] == "navigate"

            # Manual override to ppt is respected until the active case leaves
            assert client.post("/api/profiles/active", json={"id": "ppt"}).json()["active"] == "ppt"
            assert pc.receive_json()["event"] == "profile_changed"
            assert case_ws.receive_json()["event"] == "profile_changed"
            case_ws.send_json({"action": "client_state", "active": True, "visible": True, "page": "/cases/custom"})
            assert client.get("/api/profiles").json()["active"] == "ppt"

            # Case hides/blurs -> clears override and lets subsequent focus re-engage auto guard
            case_ws.send_json({"action": "client_state", "active": False, "visible": False, "page": "/cases/custom"})
            case_ws.send_json({"action": "client_state", "active": True, "visible": True, "page": "/cases/custom"})
            assert pc.receive_json()["active"] == "science"
            assert case_ws.receive_json()["active"] == "science"

            # Split-screen: visible but unfocused stays guarded while browser is foreground
            client.post("/api/profiles/context", json={"process": "Google Chrome", "title": "Studio", "auto": True})
            case_ws.send_json({"action": "client_state", "active": False, "visible": True, "page": "/cases/custom"})
            assert client.get("/api/profiles").json()["active"] == "science"

            # Focusing PowerPoint in dual-screen mode yields immediately back to ppt
            ctx_ppt = client.post(
                "/api/profiles/context",
                json={"process": "Microsoft PowerPoint", "title": "slides.pptx", "auto": True},
            ).json()
            assert ctx_ppt["active"] == "ppt"
            assert pc.receive_json()["active"] == "ppt"
            assert case_ws.receive_json()["active"] == "ppt"

            # Idle profile is never forcibly overridden when a case opens
            assert client.post("/api/profiles/active", json={"id": "idle"}).json()["active"] == "idle"
            assert pc.receive_json()["active"] == "idle"
            assert case_ws.receive_json()["active"] == "idle"
            case_ws.send_json({"action": "client_state", "active": True, "visible": True, "page": "/cases/custom"})
            assert client.get("/api/profiles").json()["active"] == "idle"

        # After disconnect & reset back to ppt, leaving a guarded session restores ppt automatically
        client.post("/api/profiles/active", json={"id": "ppt"})
        with client.websocket_connect("/ws/actions") as case_ws:
            case_ws.receive_json()
            case_ws.send_json({"action": "client_state", "active": True, "visible": True, "page": "/optics"})
            assert client.get("/api/profiles").json()["active"] == "science"
        assert client.get("/api/profiles").json()["active"] == "ppt"
