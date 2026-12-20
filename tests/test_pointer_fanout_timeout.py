"""Regression test: `/ws/pointer` fan-out must not let one slow subscriber stall the producer.

A subscriber whose TCP socket stops draining (multi-screen / multi-tab, a backgrounded
tab, a dropped link) makes ``send_json`` await for a long time. If the producer's receive
loop awaits that send without a timeout, frame production for *every* other client stops.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from fastapi import WebSocketDisconnect

from gesture_gcn.web.app import create_app

# The stalled subscriber needs to outlive the test deadline but must stay finite so the
# test fails with an assertion instead of hanging forever.
BACKPRESSURE_SECONDS = 20.0
DEADLINE_SECONDS = 8.0


def _hand(palm_x: float = 0.4, pinch_ratio: float = 1.4) -> list[list[float]]:
    lm = [[palm_x, 0.5, 0.0] for _ in range(21)]
    lm[0] = [palm_x, 0.5, 0.0]
    lm[9] = [palm_x, 0.64, 0.0]
    lm[4] = [palm_x, 0.60, 0.0]
    lm[8] = [palm_x, 0.60 + pinch_ratio * 0.14, 0.0]
    return lm


def _ws_handler(app: Any, path: str) -> Any:
    for route in app.routes:
        if getattr(route, "path", None) == path:
            return route.endpoint
    raise AssertionError(f"websocket route {path} not found")


class _ProducerWS:
    """Drives the producer side: feeds a fixed number of frames, then disconnects."""

    def __init__(self, inbound: list[dict[str, Any]]) -> None:
        self.headers: dict[str, str] = {}
        self._inbound = list(inbound)
        self.sent: list[dict[str, Any]] = []

    async def accept(self) -> None:
        return None

    async def close(self, code: int = 1000, reason: str = "") -> None:
        return None

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    async def receive_json(self) -> dict[str, Any]:
        if self._inbound:
            return self._inbound.pop(0)
        raise WebSocketDisconnect(1000)


class _BackpressuredWS:
    """Subscriber that acks the handshake but stops draining fanned-out frames."""

    def __init__(self) -> None:
        self.headers: dict[str, str] = {}
        self._inbound: list[dict[str, Any]] = [{"action": "subscribe"}]
        self.acks: list[dict[str, Any]] = []
        self.fanout_attempts = 0
        self._never = asyncio.Event()

    async def accept(self) -> None:
        return None

    async def close(self, code: int = 1000, reason: str = "") -> None:
        return None

    async def send_json(self, payload: dict[str, Any]) -> None:
        if not self.acks:
            self.acks.append(payload)  # {"status": "subscribed"}
            return
        self.fanout_attempts += 1
        await asyncio.sleep(BACKPRESSURE_SECONDS)  # socket buffer full

    async def receive_json(self) -> dict[str, Any]:
        if self._inbound:
            return self._inbound.pop(0)
        await self._never.wait()
        raise AssertionError("unreachable")


def test_pointer_fanout_survives_backpressured_subscriber(tmp_path: Path) -> None:
    app = create_app(
        cases_dir=tmp_path / "cases",
        custom_store_path=tmp_path / "custom.json",
    )
    handler = _ws_handler(app, "/ws/pointer")

    async def scenario() -> tuple[list[dict[str, Any]], _BackpressuredWS]:
        sub = _BackpressuredWS()
        sub_task = asyncio.create_task(handler(sub))
        while not sub.acks:  # wait until it is registered in state.pointer_subs
            await asyncio.sleep(0.01)
        producer = _ProducerWS(
            [
                {"hands": {"Right": _hand()}},
                {"hands": {"Right": _hand(palm_x=0.5)}},
            ]
        )
        prod_task = asyncio.create_task(handler(producer))
        deadline = time.monotonic() + DEADLINE_SECONDS
        while len(producer.sent) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        # Never await the cancelled handlers: their `finally` re-enters the same
        # back-pressured send, which is exactly what this test is about.
        prod_task.cancel()
        sub_task.cancel()
        return producer.sent, sub

    sent, sub = asyncio.run(scenario())

    # Both producer frames must still be echoed: the slow subscriber cannot stall production.
    assert len(sent) == 2, (
        f"producer stalled after {len(sent)} frame(s) in {DEADLINE_SECONDS}s "
        f"(fan-out attempts on the slow subscriber: {sub.fanout_attempts})"
    )
    assert all(p["type"] == "pointer_batch" for p in sent)
    # The stalled subscriber was timed out rather than awaited to completion.
    assert sub.fanout_attempts >= 1


def test_event_broadcaster_evicts_stalled_subscriber_without_blocking_healthy_one() -> None:
    """EventBroadcaster (used by /ws/events, /ws/actions, /ws/overlay) must bound send_json."""
    from gesture_gcn.inference.events import EventBroadcaster

    class _HealthySub:
        def __init__(self) -> None:
            self.received: list[dict[str, Any]] = []

        async def accept(self) -> None:
            return None

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.received.append(payload)

    class _StalledSub:
        def __init__(self) -> None:
            self.closed_code: int | None = None

        async def accept(self) -> None:
            return None

        async def send_json(self, payload: dict[str, Any]) -> None:
            await asyncio.sleep(BACKPRESSURE_SECONDS)

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.closed_code = code

    async def run() -> tuple[_HealthySub, _StalledSub, EventBroadcaster, float]:
        hub = EventBroadcaster(send_timeout_s=0.12)
        healthy = _HealthySub()
        stalled = _StalledSub()
        await hub.connect(healthy)  # type: ignore[arg-type]
        await hub.connect(stalled)  # type: ignore[arg-type]
        assert hub.subscriber_count == 2
        t0 = time.monotonic()
        await hub.broadcast({"event": "gesture_triggered", "gesture": "dynamic_swipe_right"})
        elapsed = time.monotonic() - t0
        # Subsequent broadcasts must immediately skip the evicted stalled client
        await hub.broadcast({"event": "gesture_triggered", "gesture": "dynamic_swipe_left"})
        return healthy, stalled, hub, elapsed

    healthy, stalled, hub, elapsed = asyncio.run(run())
    assert elapsed < 1.5
    assert len(healthy.received) == 2
    assert stalled.closed_code == 1013
    assert hub.subscriber_count == 1


def test_predict_loop_survives_backpressured_overlay_and_event_subscribers(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A hung /ws/overlay or /ws/events subscriber must never freeze /ws/predict inference."""
    from gesture_gcn.inference.recognizer import GestureRecognizer, PredictionResult

    def fast_predict(self: Any, seqs: dict[str, Any]) -> dict[str, PredictionResult]:
        pred = PredictionResult(
            "dynamic_swipe_right", 0.96, {"dynamic_swipe_right": 0.96}, 0.28, True, 1.0, 0.7
        )
        return {k: pred for k in seqs}

    monkeypatch.setattr(GestureRecognizer, "predict_batch", fast_predict)
    app = create_app(cases_dir=tmp_path / "cases", custom_store_path=tmp_path / "custom.json")
    overlay_handler = _ws_handler(app, "/ws/overlay")
    events_handler = _ws_handler(app, "/ws/events")
    predict_handler = _ws_handler(app, "/ws/predict")

    async def scenario() -> list[dict[str, Any]]:
        stalled_overlay = _BackpressuredWS()
        stalled_events = _BackpressuredWS()
        t_ov = asyncio.create_task(overlay_handler(stalled_overlay))
        t_ev = asyncio.create_task(events_handler(stalled_events))
        while not stalled_overlay.acks or not stalled_events.acks:
            await asyncio.sleep(0.01)

        producer = _ProducerWS(
            [
                {"hands": {"Right": _hand(0.4)}},
                {"hands": {"Right": _hand(0.45)}},
            ]
        )
        t_pred = asyncio.create_task(predict_handler(producer))
        deadline = time.monotonic() + DEADLINE_SECONDS
        while len(producer.sent) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        t_pred.cancel()
        t_ov.cancel()
        t_ev.cancel()
        return producer.sent

    sent = asyncio.run(scenario())
    assert len(sent) == 2, f"/ws/predict stalled after {len(sent)} frame(s)"
    assert all("results" in msg for msg in sent)
