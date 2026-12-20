"""Rolling latency instrumentation for the real-time gesture pipeline.

The real-time path has five measurable segments:

``capture``   browser frame timestamp -> server websocket receive
``infer``     skeleton preprocess + GCN forward pass
``decision``  sliding-window confirmation / debounce inside the event engine
``broadcast`` server -> websocket subscribers (fan-out)
``actuation`` controller receive -> native key/mouse injection

Only the first four are measured on the server; ``actuation`` is reported by the
standalone PC controller through ``POST /api/latency`` (optional) so both halves of
the loop can be inspected from a single endpoint.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

STAGES: tuple[str, ...] = (
    "capture_to_server",
    "infer",
    "decision",
    "broadcast",
    "actuation",
    "event_to_key",
    "frame_to_key",
)


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    frac = pos - lower
    return float(sorted_values[lower] * (1.0 - frac) + sorted_values[upper] * frac)


@dataclass
class StageStats:
    count: int = 0
    last: float = 0.0
    p50: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    max: float = 0.0
    samples: deque[float] = field(default_factory=lambda: deque(maxlen=480))
    _dirty: bool = False

    def add(self, value_ms: float) -> None:
        if not math.isfinite(value_ms) or value_ms < 0:  # NaN / negative guard
            return
        v = float(value_ms)
        self.samples.append(v)
        self.count += 1
        self.last = v
        self._dirty = True

    def _recompute_if_dirty(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        if not self.samples:
            self.p50 = self.p95 = self.p99 = self.max = 0.0
            return
        values = sorted(self.samples)
        self.p50 = _percentile(values, 0.50)
        self.p95 = _percentile(values, 0.95)
        self.p99 = _percentile(values, 0.99)
        self.max = values[-1]

    def snapshot(self) -> dict[str, float | int]:
        self._recompute_if_dirty()
        return {
            "count": self.count,
            "last": round(self.last, 2),
            "p50": round(self.p50, 2),
            "p95": round(self.p95, 2),
            "p99": round(self.p99, 2),
            "max": round(self.max, 2),
        }


class LatencyMonitor:
    """Thread-safe rolling statistics for every pipeline stage (all values in ms)."""

    def __init__(self, capacity: int = 480) -> None:
        self._lock = threading.Lock()
        self._stages: dict[str, StageStats] = {
            name: StageStats(samples=deque(maxlen=capacity)) for name in STAGES
        }

    def record(self, stage: str, value_ms: float) -> None:
        with self._lock:
            self._stages[stage].add(float(value_ms))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            stages = {name: stats.snapshot() for name, stats in self._stages.items()}
        # A percentile must be calculated over paired observations of the same event.
        paired = stages["frame_to_key"]
        return {
            "stages": stages,
            "budget_ms": {
                "target_p95": 300.0,
                "measured_p95": paired["p95"] if paired["count"] else None,
            },
            "server_time": round(time.time(), 3),
        }

    def reset(self) -> None:
        with self._lock:
            for stats in self._stages.values():
                stats.samples.clear()
                stats.count = 0
                stats.last = stats.p50 = stats.p95 = stats.p99 = stats.max = 0.0
                stats._dirty = False
