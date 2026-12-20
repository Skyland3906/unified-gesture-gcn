from fastapi.testclient import TestClient

from gesture_gcn.inference.recognizer import GestureRecognizer, PredictionResult
from gesture_gcn.web.app import create_app


def test_replay_clock_and_isolation(tmp_path, monkeypatch):
    clocks = []

    def predict(self, seqs, *, frame_time):
        clocks.append(frame_time)
        pred = PredictionResult("dynamic_swipe_right", 0.98, {}, 0.3, True, 1.0, 0.8)
        return {key: pred for key in seqs}

    monkeypatch.setattr(GestureRecognizer, "predict_batch", predict)
    app = create_app(cases_dir=tmp_path / "cases", custom_store_path=tmp_path / "custom.json")
    frame = {"hands": {"Right": [[0.1, 0.2, 0.0]] * 21}}
    with TestClient(app) as client:
        assert "/replay" in client.get("/").text
        assert client.get("/replay").is_success
        with (
            client.websocket_connect("/ws/events") as pc,
            client.websocket_connect("/ws/actions") as web,
        ):
            assert pc.receive_json()["event"] == web.receive_json()["event"] == "connected"
            for _ in range(2):
                with client.websocket_connect("/ws/replay") as ws:
                    assert ws.receive_json()["control"]["enabled"]
                    for ms in (0, 50, 600):
                        ws.send_json({**frame, "ms": ms})
                        events = ws.receive_json()["events"]
                        assert [e["ms"] for e in events] == ([] if ms == 50 else [ms])
                    for invalid in ({"ms": 600, **frame}, {"ms": 700, "hands": {"Left": [1]}}):
                        ws.send_json(invalid)
                        assert "error" in ws.receive_json()
            # Sentinel on both channels verifies that no simulated events escaped.
            client.post("/api/profiles/active", json={"id": "science"})
            assert pc.receive_json()["event"] == web.receive_json()["event"] == "profile_changed"
        assert clocks == [60.0, 60.05, 60.6] * 2
        assert client.get("/api/latency").json()["stages"]["infer"]["count"] == 0


def test_replay_preset_switching_and_ab_reconfiguration(tmp_path, monkeypatch):
    """/ws/replay supports query preset selection and in-band A/B reconfiguration without leaking."""
    def predict(self, seqs, *, frame_time):
        # Mid-tier confidence (0.82) without fast-path motion (0.12):
        # - fixed_2frame fires in 2 frames
        # - responsive (confirm_conf_high=0.88, hold_frames_mid=3) fires in 3 frames
        # - classic (hold_frames=4) fires in 4 frames
        pred = PredictionResult("dynamic_swipe_right", 0.82, {"dynamic_swipe_right": 0.82}, 0.12, True, 1.0, 0.8)
        return {key: pred for key in seqs}

    monkeypatch.setattr(GestureRecognizer, "predict_batch", predict)
    app = create_app(cases_dir=tmp_path / "cases", custom_store_path=tmp_path / "custom.json")
    frame = {"hands": {"Right": [[0.1, 0.2, 0.0]] * 21}}

    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/replay?preset=fixed_2frame") as ws,
    ):
        init = ws.receive_json()
        assert init["preset"] == "fixed_2frame"
        assert init["control"]["dynamic_hold_frames"] == 2
        assert init["control"]["confirm_conf_high"] is None

        fired_2f = []
        for idx, ms in enumerate((0, 33, 66, 99)):
            ws.send_json({**frame, "ms": ms})
            if ws.receive_json()["events"]:
                fired_2f.append(idx + 1)
        assert fired_2f == [2]

        # Reconfigure same WebSocket to responsive preset -> timeline resets, fires on frame 3
        ws.send_json({"action": "configure", "preset": "responsive"})
        resp_cfg = ws.receive_json()
        assert resp_cfg["preset"] == "responsive"
        assert resp_cfg["control"]["confirm_conf_high"] == 0.88
        fired_resp = []
        for idx, ms in enumerate((0, 33, 66, 99)):
            ws.send_json({**frame, "ms": ms})
            if ws.receive_json()["events"]:
                fired_resp.append(idx + 1)
        assert fired_resp == [3]

        # Reconfigure same WebSocket to classic preset -> fires on frame 4
        ws.send_json({"action": "configure", "preset": "classic"})
        classic_cfg = ws.receive_json()
        assert classic_cfg["preset"] == "classic"
        assert classic_cfg["control"]["hold_frames"] == 4
        fired_classic = []
        for idx, ms in enumerate((0, 33, 66, 99)):
            ws.send_json({**frame, "ms": ms})
            if ws.receive_json()["events"]:
                fired_classic.append(idx + 1)
        assert fired_classic == [4]

        # Invalid preset inside configure returns error without crashing session
        ws.send_json({"action": "configure", "preset": "nonexistent"})
        assert "error" in ws.receive_json()
