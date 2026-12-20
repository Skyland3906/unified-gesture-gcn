"""Continuous mid-air pointer stream (position + pinch) for `/ws/pointer`.

Discrete gesture events answer *what* the hand did; this stream answers *where* the
hand is and *how tightly* it is pinching, at frame rate. That is the missing piece for
air-drag, air-rotate, laser-pointer and 3D-model manipulation.

Design notes
------------
* Jitter is removed with the **1€ filter** (Casiez, Roussel & Vogel, CHI 2012): a
  speed-adaptive low-pass filter whose cutoff rises while the hand moves fast, so the
  cursor is steady when held still and lag-free during a swipe.
* Pinch uses **hysteresis + dwell frames** instead of a single threshold, the standard
  remedy for threshold chatter in grasp/pinch interaction (as used in HoloLens-style
  pinch and in gaze+pinch selection, Pfeuffer et al., CHI 2014).
* The module only needs the standard library so it can be unit-tested without torch.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

# Pinch ratio = distance(thumb tip 4, index tip 8) / palm length(0 -> 9).
# Open hand ~1.2-1.8, tight pinch ~0.15-0.35.
PINCH_ENTER_RATIO = 0.42
PINCH_EXIT_RATIO = 0.62
PINCH_DWELL_FRAMES = 2

# Anticipation defaults: 30 ms horizon with 0.7x damping gain, 0.002 rest deadzone,
# and 1.6 norm-units/s speed cap so sweeps track tightly without resting drift or wild spikes.
PREDICT_HORIZON_MS = 30.0
PREDICT_GAIN = 0.70
PREDICT_DEADZONE = 0.002
PREDICT_MAX_SPEED = 1.60


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroFilter:
    """Speed-adaptive low-pass filter (1€ filter, CHI 2012).

    Args:
        min_cutoff: cutoff (Hz) at rest; lower = steadier but laggier.
        beta: speed coefficient; higher = less lag during fast motion.
        d_cutoff: cutoff for the internal derivative estimate.
        freq: assumed sampling rate used before the first timestamp delta exists.
    """

    def __init__(
        self,
        min_cutoff: float = 1.6,
        beta: float = 6.0,
        d_cutoff: float = 1.0,
        freq: float = 30.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.freq = float(freq)
        self.reset()

    def reset(self) -> None:
        self._x_prev: float | None = None
        self._dx_prev = 0.0
        self._t_prev: float | None = None

    def estimate_derivative(self, x: float, t: float | None = None) -> tuple[float, float]:
        """Compute (dt, smoothed_derivative) without advancing position state yet."""
        now = time.perf_counter() if t is None else float(t)
        if self._x_prev is None or self._t_prev is None:
            return 0.0, 0.0
        dt = min(max(now - self._t_prev, 1.0 / 240.0), 0.25)
        dx = (float(x) - self._x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        return dt, dx_hat

    def __call__(
        self,
        x: float,
        t: float | None = None,
        *,
        speed_override: float | None = None,
    ) -> float:
        now = time.perf_counter() if t is None else float(t)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(x)
            self._t_prev = now
            self._dx_prev = 0.0
            return self._x_prev

        dt = min(max(now - self._t_prev, 1.0 / 240.0), 0.25)
        dx = (float(x) - self._x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        eff_speed = abs(dx_hat) if speed_override is None else abs(float(speed_override))
        cutoff = self.min_cutoff + self.beta * eff_speed
        a = _alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = now
        return x_hat


class PinchTracker:
    """Hysteresis + dwell state machine turning a noisy pinch ratio into a stable state."""

    def __init__(
        self,
        enter_ratio: float = PINCH_ENTER_RATIO,
        exit_ratio: float = PINCH_EXIT_RATIO,
        dwell_frames: int = PINCH_DWELL_FRAMES,
    ) -> None:
        if exit_ratio <= enter_ratio:
            raise ValueError("exit_ratio must be greater than enter_ratio")
        self.enter_ratio = float(enter_ratio)
        self.exit_ratio = float(exit_ratio)
        self.dwell_frames = max(1, int(dwell_frames))
        self.reset()

    def reset(self) -> None:
        self.pinching = False
        self._pending = False
        self._pending_frames = 0

    def strength(self, ratio: float) -> float:
        """Map pinch ratio to 0..1 engagement (1 = fully closed)."""
        span = max(self.exit_ratio - self.enter_ratio, 1e-6)
        return max(0.0, min(1.0, (self.exit_ratio - ratio) / span))

    def update(self, ratio: float) -> tuple[bool, float]:
        want = self.pinching
        if not self.pinching and ratio <= self.enter_ratio:
            want = True
        elif self.pinching and ratio >= self.exit_ratio:
            want = False

        if want != self.pinching:
            if want == self._pending:
                self._pending_frames += 1
            else:
                self._pending = want
                self._pending_frames = 1
            if self._pending_frames >= self.dwell_frames:
                self.pinching = want
                self._pending_frames = 0
        else:
            self._pending_frames = 0
            self._pending = self.pinching
        return self.pinching, self.strength(ratio)


@dataclass
class PointerFrame:
    hand: str
    x: float
    y: float
    pinch: float
    pinching: bool
    strength: float
    vx: float
    vy: float
    gesture: str
    ts: float
    capture_ts: float | None = None
    xa: float | None = None
    ya: float | None = None

    def __post_init__(self) -> None:
        if self.xa is None:
            self.xa = self.x
        if self.ya is None:
            self.ya = self.y

    def as_dict(self) -> dict[str, Any]:
        xa_val = self.x if self.xa is None else self.xa
        ya_val = self.y if self.ya is None else self.ya
        payload: dict[str, Any] = {
            "type": "pointer",
            "hand": self.hand,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "xa": round(xa_val, 4),
            "ya": round(ya_val, 4),
            "pinch": round(self.pinch, 4),
            "pinching": self.pinching,
            "strength": round(self.strength, 4),
            "vx": round(self.vx, 4),
            "vy": round(self.vy, 4),
            "gesture": self.gesture,
            "ts": round(self.ts, 3),
        }
        if self.capture_ts is not None:
            payload["t"] = self.capture_ts
        return payload


class PointerTracker:
    """Per-hand pointer state: filtered palm centre, velocity anticipation, pinch state."""

    def __init__(
        self,
        hand: str,
        *,
        pos_min_cutoff: float = 1.6,
        pos_beta: float = 6.0,
        # Pinch must react within a couple of frames or "grab" feels late, so its
        # low-pass cutoff is deliberately higher than the cursor one.
        pinch_min_cutoff: float = 6.0,
        pinch_beta: float = 0.8,
        pinch_enter: float = PINCH_ENTER_RATIO,
        pinch_exit: float = PINCH_EXIT_RATIO,
        predict_horizon_ms: float = PREDICT_HORIZON_MS,
        predict_gain: float = PREDICT_GAIN,
        predict_deadzone: float = PREDICT_DEADZONE,
        predict_max_speed: float = PREDICT_MAX_SPEED,
    ) -> None:
        self.hand = hand
        self.predict_horizon_ms = max(0.0, float(predict_horizon_ms))
        self.predict_gain = max(0.0, float(predict_gain))
        self.predict_deadzone = max(0.0, float(predict_deadzone))
        self.predict_max_speed = max(1e-3, float(predict_max_speed))
        self._fx = OneEuroFilter(pos_min_cutoff, pos_beta)
        self._fy = OneEuroFilter(pos_min_cutoff, pos_beta)
        self._fp = OneEuroFilter(pinch_min_cutoff, pinch_beta)
        self._pinch = PinchTracker(pinch_enter, pinch_exit)
        self._last_x: float | None = None
        self._last_y: float | None = None
        self._last_t: float | None = None
        self._vx = 0.0
        self._vy = 0.0
        self._prev_speed = 0.0

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._fp.reset()
        self._pinch.reset()
        self._last_x = self._last_y = None
        self._last_t = None
        self._vx = self._vy = 0.0
        self._prev_speed = 0.0

    @staticmethod
    def measure(landmarks: list[list[float]]) -> tuple[float, float, float] | None:
        """Return (palm_x, palm_y, pinch_ratio) in normalized image coordinates."""
        if not isinstance(landmarks, list) or len(landmarks) < 21:
            return None
        try:
            x0, y0 = float(landmarks[0][0]), float(landmarks[0][1])
            x9, y9 = float(landmarks[9][0]), float(landmarks[9][1])
            x4, y4 = float(landmarks[4][0]), float(landmarks[4][1])
            x8, y8 = float(landmarks[8][0]), float(landmarks[8][1])
        except (TypeError, ValueError, IndexError, KeyError, OverflowError):
            return None
        if not all(math.isfinite(v) for v in (x0, y0, x9, y9, x4, y4, x8, y8)):
            return None
        palm_scale = math.hypot(x9 - x0, y9 - y0)
        if palm_scale < 1e-3:
            return None
        ratio = math.hypot(x4 - x8, y4 - y8) / palm_scale
        return (0.5 * (x0 + x9), 0.5 * (y0 + y9), ratio)

    @staticmethod
    def _finite_ts(value: object) -> float | None:
        """Coerce a caller-supplied timestamp to a finite float, or None.

        Timestamps arrive from untrusted clients: JSON permits the bare tokens `NaN`
        and `Infinity`, and a string or object can show up just as easily. Returning
        None lets the caller fall back to the server clock instead of propagating a
        value that would either poison the 1€ filter or make the payload unparseable.
        """
        if value is None:
            return None
        try:
            coerced = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            return None
        return coerced if math.isfinite(coerced) else None

    def update(
        self,
        landmarks: list[list[float]],
        ts: float | None = None,
        gesture: str = "",
        capture_ts: float | None = None,
    ) -> PointerFrame | None:
        measured = self.measure(landmarks)
        if measured is None:
            return None
        # A non-finite `ts` would make `dt` NaN inside the filter, and because the
        # filter carries `_x_prev`/`_dx_prev`/`_t_prev` across frames that NaN would
        # never wash out — every later frame would be NaN. Fall back to the server
        # clock rather than drop the frame.
        now = self._finite_ts(ts)
        now = time.time() if now is None else now
        # `capture_ts` is echoed straight back to the browser, so a NaN/Infinity here
        # would produce a payload `JSON.parse` rejects. Drop it instead.
        capture_ts = self._finite_ts(capture_ts)
        # The 1€ filter is dt-driven, so it must see the *capture* cadence rather than the
        # arrival cadence (a burst over a laggy link would otherwise look like huge speed).
        t_filter = now
        if capture_ts is not None:
            candidate = capture_ts / 1000.0
            if abs(now - candidate) < 5.0:  # same clock era -> trust the browser timestamp
                t_filter = candidate
        px, py, ratio = measured

        # Isotropic 2D velocity magnitude drives both X and Y cutoffs so 45-degree diagonal
        # sweeps stay distortion-free while 1D motion behaves identically to classic 1€ filter.
        _, dxh = self._fx.estimate_derivative(px, t_filter)
        _, dyh = self._fy.estimate_derivative(py, t_filter)
        speed_2d = math.hypot(dxh, dyh)
        fx = self._fx(px, t_filter, speed_override=speed_2d)
        fy = self._fy(py, t_filter, speed_override=speed_2d)
        fp = self._fp(ratio, t_filter)
        pinching, strength = self._pinch.update(fp)

        prev_x = self._last_x
        prev_y = self._last_y
        step_dist = 0.0
        prev_speed = self._prev_speed
        if self._last_t is not None and t_filter > self._last_t:
            dt = min(max(t_filter - self._last_t, 1e-3), 0.25)
            base_x = prev_x if prev_x is not None else fx
            base_y = prev_y if prev_y is not None else fy
            step_dist = math.hypot(fx - base_x, fy - base_y)
            nx = (fx - base_x) / dt
            ny = (fy - base_y) / dt
            # Exponential smoothing keeps velocity readable instead of spiking per frame
            self._vx = 0.6 * nx + 0.4 * self._vx
            self._vy = 0.6 * ny + 0.4 * self._vy
        cur_speed = math.hypot(self._vx, self._vy)
        self._prev_speed = cur_speed
        self._last_x, self._last_y, self._last_t = fx, fy, t_filter

        clamped_x = min(max(fx, 0.0), 1.0)
        clamped_y = min(max(fy, 0.0), 1.0)
        xa, ya = clamped_x, clamped_y
        if self.predict_horizon_ms > 0.0 and step_dist >= self.predict_deadzone:
            speed = cur_speed
            scale = (
                self.predict_max_speed / speed
                if speed > self.predict_max_speed
                else 1.0
            )
            # Deceleration damping: attenuate anticipation lead when the hand slows down
            # so abrupt stops reduce overshoot without adding lag during steady sweeps.
            damping = 1.0
            if prev_speed > 0.05 and speed < prev_speed:
                decel_frac = (prev_speed - speed) / prev_speed
                damping = max(0.30, 1.0 - 1.6 * decel_frac)
            lead = self.predict_gain * (self.predict_horizon_ms / 1000.0) * damping
            xa = min(max(fx + self._vx * scale * lead, 0.0), 1.0)
            ya = min(max(fy + self._vy * scale * lead, 0.0), 1.0)

        return PointerFrame(
            hand=self.hand,
            x=clamped_x,
            y=clamped_y,
            xa=xa,
            ya=ya,
            pinch=fp,
            pinching=pinching,
            strength=strength,
            vx=self._vx,
            vy=self._vy,
            gesture=gesture,
            ts=now,
            capture_ts=capture_ts,
        )


class PointerStreamHub:
    """Owns one `PointerTracker` per (connection, hand) key."""

    def __init__(self, **tracker_kwargs: Any) -> None:
        self._trackers: dict[str, PointerTracker] = {}
        self._tracker_kwargs = tracker_kwargs

    def update(
        self,
        key: str,
        hand: str,
        landmarks: list[list[float]],
        ts: float | None = None,
        gesture: str = "",
        capture_ts: float | None = None,
    ) -> dict[str, Any] | None:
        tracker = self._trackers.get(key)
        if tracker is None:
            tracker = PointerTracker(hand, **self._tracker_kwargs)
            self._trackers[key] = tracker
        frame = tracker.update(landmarks, ts=ts, gesture=gesture, capture_ts=capture_ts)
        return frame.as_dict() if frame is not None else None

    def release(self, key: str) -> None:
        tracker = self._trackers.pop(key, None)
        if tracker is not None:
            tracker.reset()

    def reset(self, prefix: str = "") -> None:
        for key in list(self._trackers):
            if not prefix or key.startswith(prefix):
                self._trackers[key].reset()
                self._trackers.pop(key, None)

    def keys(self) -> list[str]:
        return list(self._trackers)


def pointer_schema() -> dict[str, Any]:
    """Discovery payload for `GET /api/pointer/schema`."""
    return {
        "protocol_version": "1.0",
        "ws_endpoint": "/ws/pointer",
        "source": "opaque producer id per WebSocket connection, shared by frames in the batch",
        "rate": "per camera frame (typically 24-30 Hz per hand)",
        "fields": {
            "hand": "Left | Right",
            "x": "normalized palm-centre X in the *unmirrored* camera image (0 left - 1 right)",
            "y": "normalized palm-centre Y (0 top - 1 bottom)",
            "xa,ya": "velocity-anticipated (x, y) with rest deadzone & speed clamp for low-lag cursor/drag",
            "pinch": "thumb-index distance / palm length (raw, filtered)",
            "pinching": "hysteresis latch: true while finger and thumb are closed",
            "strength": "0..1 engagement derived from pinch ratio",
            "vx,vy": "filtered velocity in normalized units per second",
            "gesture": "current discrete gesture label for convenience",
            "t": "browser capture timestamp (epoch ms), echoed for end-to-end latency",
        },
        "filters": {
            "position": "1 euro filter (Casiez et al., CHI 2012, min_cutoff=1.6 Hz, beta=6.0)",
            "anticipation": (
                f"horizon={PREDICT_HORIZON_MS:.0f}ms, gain={PREDICT_GAIN}, "
                f"deadzone={PREDICT_DEADZONE}, max_speed={PREDICT_MAX_SPEED}"
            ),
            "pinch": f"hysteresis {PINCH_ENTER_RATIO}/{PINCH_EXIT_RATIO} + {PINCH_DWELL_FRAMES} dwell frames",
        },
        "lost_event": {"type": "pointer_lost", "hand": "Left | Right"},
    }
