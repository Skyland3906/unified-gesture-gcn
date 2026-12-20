"""Regression tests: a non-finite timestamp must never poison the pointer stream.

Two distinct failures were reachable through the same door:

* `capture_ts` came straight from the browser (`msg["t"]`). JSON permits the bare
  tokens `NaN` / `Infinity` and `json.loads` accepts them, so the value reached
  `PointerFrame.capture_ts` verbatim and was echoed into the outbound payload as
  `NaN` — which `JSON.parse` in the browser rejects outright.
* `ts` feeds the 1€ filter. A single non-finite `ts` makes `dt` NaN, and because
  the filter keeps `_x_prev` / `_dx_prev` / `_t_prev` across frames, the NaN never
  washes out: every later frame is NaN too.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gesture_gcn.inference.pointer import PointerStreamHub, PointerTracker
from gesture_gcn.web.app import create_app

NON_FINITE = [float("nan"), float("inf"), float("-inf")]


def _hand(palm_x: float = 0.4, pinch_ratio: float = 1.4) -> list[list[float]]:
    lm = [[palm_x, 0.5, 0.0] for _ in range(21)]
    lm[0] = [palm_x, 0.5, 0.0]
    lm[9] = [palm_x, 0.64, 0.0]
    lm[4] = [palm_x, 0.60, 0.0]
    lm[8] = [palm_x, 0.60 + pinch_ratio * 0.14, 0.0]
    return lm


def _client(tmp_path: Path) -> TestClient:
    app = create_app(cases_dir=tmp_path / "cases", custom_store_path=tmp_path / "custom.json")
    return TestClient(app)


def _reject_non_finite(constant: str) -> None:
    raise AssertionError(f"payload carries the non-finite JSON token {constant!r}")


@pytest.mark.parametrize("bad", NON_FINITE)
def test_tracker_survives_non_finite_ts(bad: float) -> None:
    """A non-finite `ts` must not leave the 1€ filter permanently NaN."""
    tracker = PointerTracker("Right")
    tracker.update(_hand(0.4), ts=1000.0)
    tracker.update(_hand(0.45), ts=bad)

    for step in range(3):
        frame = tracker.update(_hand(0.5), ts=1001.0 + 0.033 * step)
        assert frame is not None
        for value in (frame.x, frame.y, frame.pinch, frame.vx, frame.vy, frame.ts):
            assert math.isfinite(value), f"frame {step} still poisoned: {frame}"


@pytest.mark.parametrize("bad", NON_FINITE)
def test_tracker_drops_non_finite_capture_ts(bad: float) -> None:
    """A non-finite `capture_ts` is ignored rather than echoed into the payload."""
    tracker = PointerTracker("Right")
    frame = tracker.update(_hand(0.4), ts=1000.0, capture_ts=bad)
    assert frame is not None
    assert frame.capture_ts is None
    assert "t" not in frame.as_dict()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "abc", {"a": 1}, [1]])
def test_hub_payload_stays_strict_json(bad: object) -> None:
    """Whatever the client sends as `t`, the hub must emit parseable strict JSON."""
    hub = PointerStreamHub()
    payload = hub.update("c1Right", "Right", _hand(0.4), ts=time.time(), capture_ts=bad)
    assert payload is not None
    json.dumps(payload, allow_nan=False)
    json.loads(json.dumps(payload), parse_constant=_reject_non_finite)


def test_finite_capture_ts_is_still_forwarded() -> None:
    """The sanitiser must not regress the normal path: a real timestamp survives."""
    hub = PointerStreamHub()
    now_ms = time.time() * 1000.0
    payload = hub.update("c1Right", "Right", _hand(0.4), ts=time.time(), capture_ts=now_ms)
    assert payload is not None
    assert payload["t"] == now_ms


def test_websocket_never_emits_non_finite_json(tmp_path: Path) -> None:
    """End to end: a raw `NaN` token on the wire must not come back as `NaN`."""
    client = _client(tmp_path)
    hands = json.dumps({"Right": _hand(0.4)})
    base_ms = int(time.time() * 1000)

    with client.websocket_connect("/ws/pointer") as ws:
        ws.send_text(f'{{"hands": {hands}, "t": NaN}}')
        first = ws.receive_text()
        json.loads(first, parse_constant=_reject_non_finite)

        # The stream must stay usable afterwards, not be stuck on a poisoned filter.
        for step in range(3):
            ws.send_json({"hands": {"Right": _hand(0.45)}, "t": base_ms + 33 * (step + 1)})
            body = ws.receive_text()
            parsed = json.loads(body, parse_constant=_reject_non_finite)
            frame = parsed["frames"][0]
            assert math.isfinite(frame["x"]) and math.isfinite(frame["y"])
