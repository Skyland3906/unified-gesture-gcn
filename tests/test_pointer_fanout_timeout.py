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
