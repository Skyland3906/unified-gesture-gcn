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
