"""Live acceptance probe for the P0/P1 optimisations against a *running* server.

Run the Web Studio first, then:

    python scripts/probes/p0_p1_live_acceptance.py

It exercises the real HTTP/WebSocket surface (no mocks):
  * P0  - low-latency preset actually loaded, decision-stage frames-to-fire,
          continuous flip cadence, opposite-direction lock, burst cap.
  * P1a - /ws/pointer smoothing (jitter + lag), pinch hysteresis latch, pointer_lost.
  * P1b - scenario profiles: auto switch on foreground app, blocked actions,
          control.enabled following the profile.
  * end-to-end latency stages recorded by the live process.

Exit code 0 = every check passed. Output is ASCII-only on purpose so it survives
any Windows console code page.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    import websockets
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"websockets missing: {exc}") from exc

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    flag = "PASS" if ok else "FAIL"
    print(f"[{flag}] {name}" + (f"  |  {detail}" if detail else ""))
    return bool(ok)


def http_json(base: str, path: str, payload: dict[str, Any] | None = None) -> Any:
    url = base.rstrip("/") + path
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


# --------------------------------------------------------------------------- hands
def hand(x: float = 0.5, pinch_ratio: float = 1.4, y: float = 0.5) -> list[list[float]]:
    """Synthetic 21-point hand: palm_scale = |l0-l9| = 0.14, pinch ratio settable."""
    lm = [[x, y, 0.0] for _ in range(21)]
    lm[0] = [x, y, 0.0]
    lm[9] = [x, y + 0.14, 0.0]
    lm[4] = [x, y + 0.10, 0.0]
    lm[8] = [x, y + 0.10 + pinch_ratio * 0.14, 0.0]
    return lm


def open_palm(x: float = 0.5) -> list[list[float]]:
    """Roughly anatomical open palm so /ws/predict sees a plausible skeleton."""
    pts = [[x, 0.72, 0.0]]  # 0 wrist
    fingers = [
        ([-0.06, -0.02, -0.04, -0.02], (-0.10, -0.16)),  # thumb 1-4
        ([0.00, 0.00, 0.00, 0.00], (-0.18, -0.26)),  # index 5-8
        ([0.02, 0.02, 0.02, 0.02], (-0.19, -0.28)),  # middle 9-12
        ([0.04, 0.04, 0.04, 0.04], (-0.18, -0.26)),  # ring 13-16
        ([0.06, 0.06, 0.06, 0.06], (-0.16, -0.23)),  # pinky 17-20
    ]
    for offsets, (dy1, dy2) in fingers:
        for k, dx in enumerate(offsets):
            t = (k + 1) / 4.0
            pts.append([x + dx, 0.72 + dy1 + (dy2 - dy1) * t, 0.0])
    return pts


# ------------------------------------------------------------------------ pointer
async def pointer_stream_checks(base: str) -> None:
    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws/pointer"

    async with websockets.connect(ws_url, open_timeout=10) as ws:

        async def push(lms: list[list[float]]) -> list[dict[str, Any]]:
            # Pace like a 30 fps camera and stamp *now*: the 1EUR filter is dt-driven,
            # so fake/future timestamps would collapse or reverse its time axis.
            await asyncio.sleep(0.033)
            await ws.send(json.dumps({"hands": {"Right": lms}, "t": int(time.time() * 1000)}))
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            return msg.get("frames", [])

        # 1) static jitter: constant target + +-0.005 sensor noise
        raws: list[float] = []
        filtered: list[float] = []
        for i in range(40):
            noise = 0.005 if i % 2 == 0 else -0.005
            x = 0.5 + noise
            frames = await push(hand(x))
            if frames:
                raws.append(x)
                filtered.append(frames[0]["x"])
        raw_std = statistics.pstdev(raws[10:])
        filt_std = statistics.pstdev(filtered[10:])
        gain = raw_std / filt_std if filt_std > 1e-9 else float("inf")
        check(
            "P1 1-EUR jitter suppression (static hand)",
            filt_std < raw_std * 0.75,
            f"raw_std={raw_std:.5f} filtered_std={filt_std:.5f} gain={gain:.2f}x",
        )

        # 2) sweep lag: 0.30 -> 0.60 over 26 frames (0.015/frame)
        await push(hand(0.30))
        lag = []
        for i in range(26):
            target = 0.30 + 0.015 * i
            frames = await push(hand(target))
            if frames and i > 4:
                lag.append(target - frames[0]["x"])
        mean_lag = statistics.mean(lag)
        check(
            "P1 sweep follow lag (lower is tighter)",
            mean_lag < 0.02,
            f"mean_lag={mean_lag:.4f} normalised (~{mean_lag * 100:.1f}% of frame width)",
        )

        # 3) pinch hysteresis: open -> closed -> mid-band -> open
        state_open = await push(hand(0.5, 1.4))
        first_state = state_open[0]["pinching"] if state_open else None
        latch_frames = None
        pinching_now = first_state
        for i in range(8):
            frames = await push(hand(0.5, 0.2))
            if frames and frames[0]["pinching"]:
                pinching_now = True
                latch_frames = i + 1
                break
        mid = await push(hand(0.5, 0.50))  # between 0.42 and 0.62
        mid_state = mid[0]["pinching"] if mid else None
        released = None
        for i in range(8):
            frames = await push(hand(0.5, 1.4))
            if frames and not frames[0]["pinching"]:
                released = i + 1
                break
        check(
            "P1 pinch latch engages",
            pinching_now is True and latch_frames is not None and latch_frames <= 4,
            f"started pinching={first_state} after {latch_frames} frame(s)",
        )
        check(
            "P1 pinch hysteresis holds in mid band (0.50)",
            mid_state is True,
            f"pinching={mid_state} at ratio 0.50 (enter 0.42 / exit 0.62)",
        )
        check(
            "P1 pinch releases on open hand",
            released is not None and released <= 5,
            f"released after {released} frame(s)",
        )

        # 4) lost hand reported
        await ws.send(json.dumps({"hands": {"Right": []}, "t": int(time.time() * 1000)}))
        lost_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        lost = lost_msg.get("frames", [{}])[0]
        check(
            "P1 pointer_lost on empty hand",
            lost.get("type") == "pointer_lost",
            f"type={lost.get('type')}",
        )


# ------------------------------------------------------------------- predict path
async def predict_checks(base: str) -> None:
    ws_url = base.replace("http://", "ws://") + "/ws/predict"
    async with websockets.connect(ws_url, open_timeout=10) as ws:
        latencies = []
        frames = 0
        for i in range(24):
            shift = 0.002 * i
            await ws.send(
                json.dumps(
                    {"hands": {"Right": open_palm(0.45 + shift)}, "t": int(time.time() * 1000)}
                )
            )
            resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            frames += 1
            res = (resp.get("results") or {}).get("Right")
            if res and res.get("latency_ms") is not None:
                latencies.append(float(res["latency_ms"]))
        check(
            "P0 real inference on this machine",
            len(latencies) >= 20,
            f"frames={frames} infer_p50={statistics.median(latencies):.1f} ms "
            f"p95={sorted(latencies)[int(len(latencies) * 0.95) - 1]:.1f} ms",
        )


# ------------------------------------------------------- decision engine (in-proc)
def decision_checks(control: dict[str, Any]) -> None:
    from gesture_gcn.inference.events import ControlConfig, GestureEventEngine
    from gesture_gcn.inference.recognizer import PredictionResult

    def pred(conf: float, motion: float, label: str = "dynamic_swipe_down") -> PredictionResult:
        return PredictionResult(
            label=label,
            confidence=conf,
            probabilities={label: conf},
            motion_energy=motion,
            is_dynamic=True,
            latency_ms=3.0,
        )

    def frames_to_fire(cfg: ControlConfig, conf: float, motion: float) -> int:
        engine = GestureEventEngine(cfg)
        t0 = 1000.0
        for i in range(12):
            evt = engine.process("Right", pred(conf, motion), now=t0 + i / 30.0)
            if evt:
                return i + 1
        return 99

    live_cfg = ControlConfig(
        **{k: v for k, v in control.items() if k in ControlConfig.model_fields}
    )
    n_live = frames_to_fire(live_cfg, 0.90, 0.10)
    n_mid = frames_to_fire(live_cfg, 0.80, 0.10)
    n_classic = frames_to_fire(ControlConfig(), 0.90, 0.10)
    check(
        "P0 dynamic confirm frames: preset vs classic",
        n_live == 2 and n_classic == 4,
        f"preset={n_live} frame(s) ({n_live * 33.3:.0f} ms @30fps) vs classic={n_classic} ({n_classic * 33.3:.0f} ms)",
    )
    check(
        "P0 tiered confirmation suppresses 2-frame mid-confidence spikes",
        n_mid == 3,
        f"mid-conf (0.80 < 0.88) requires {n_mid} frames ({n_mid * 33.3:.0f} ms) so 2-frame spikes do not fire",
    )

    n_fast = frames_to_fire(live_cfg, 0.96, 0.30)
    check(
        "P0 fast path on high-confidence swipe",
        n_fast == 1,
        f"fires after {n_fast} frame ({n_fast * 33.3:.0f} ms) when conf>=0.93 and motion>=0.18",
    )

    def cadence(cfg: ControlConfig, seconds: float = 4.0, conf: float = 0.90) -> tuple[int, float]:
        engine = GestureEventEngine(cfg)
        t0 = 2000.0
        fired = 0
        step = 1 / 30.0
        for i in range(int(seconds / step)):
            evt = engine.process("Right", pred(conf, 0.10), now=t0 + i * step)
            if evt:
                fired += 1
        return fired, fired / seconds

    live_flips, live_rate = cadence(live_cfg)
    classic_flips, classic_rate = cadence(ControlConfig())
    check(
        "P0 continuous flip cadence (same 4 s of hand waving)",
        live_flips > classic_flips * 1.6,
        f"preset={live_flips} flips ({live_rate:.1f}/s) vs classic={classic_flips} ({classic_rate:.1f}/s)",
    )

    # Burst guard: with the cooldown artificially shortened, only the 6/s cap can hold it back
    cap_cfg = live_cfg.model_copy(update={"dynamic_cooldown_sec": 0.05})
    cap_flips, cap_rate = cadence(cap_cfg, seconds=3.0)
    check(
        "P0 burst cap respected (cooldown removed on purpose)",
        cap_rate <= 6.6,
        f"{cap_flips} triggers in 3 s = {cap_rate:.1f}/s (cap=6/s, would be ~10/s without it)",
    )

    def opposite_allowed(cfg: ControlConfig, gap: float) -> bool:
        """Fire a 下划 first (feeding enough frames for either config), then a 上划 after `gap`."""
        engine = GestureEventEngine(cfg)
        t = 3000.0
        fired_at = None
        for i in range(10):
            evt = engine.process("Right", pred(0.80, 0.10, "dynamic_swipe_down"), now=t + i / 30.0)
            if evt:
                fired_at = t + i / 30.0
                break
        if fired_at is None:
            return False
        for i in range(1, 9):
            evt = engine.process(
                "Right", pred(0.80, 0.10, "dynamic_swipe_up"), now=fired_at + gap + i / 30.0
            )
            if evt:
                return True
        return False

    ok_reverse = opposite_allowed(live_cfg, 0.60) and not opposite_allowed(ControlConfig(), 0.60)
    check(
        "P0 quick reverse swipe not swallowed",
        ok_reverse,
        "0.60 s after a 下划, 上划 passes on preset (0.55 s lock) but is dropped by classic (1.25 s)",
    )


# ---------------------------------------------------------------------- profiles
def profile_checks(base: str) -> None:
    listing = http_json(base, "/api/profiles")
    ids = [p["id"] for p in listing["profiles"]]
    check("P1 three scenario profiles loaded", ids == ["ppt", "science", "idle"], f"ids={ids}")

    science = http_json(base, "/api/profiles/active", {"id": "science"})
    prof = science["active_profile"]
    check(
        "P1 science profile mutes system shortcuts",
        prof["system_control"] is False and "ppt_*" in (prof["blocked_actions"] or []),
        f"system_control={prof['system_control']} blocked={prof['blocked_actions']}",
    )
    check(
        "P1 science keeps gesture recognition on",
        science["control"]["enabled"] is True,
        "control.enabled stays True so the lab still reacts to semantic actions",
    )

    idle = http_json(base, "/api/profiles/active", {"id": "idle"})
    check(
        "P1 idle profile stops all triggering",
        idle["control"]["enabled"] is False,
        f"control.enabled={idle['control']['enabled']}",
    )

    ctx = http_json(
        base,
        "/api/profiles/context",
        {"process": "POWERPNT.EXE", "title": "第二章 简单电路.pptx", "auto": True},
    )
    check(
        "P1 foreground PowerPoint auto-switches back to PPT (and re-enables control)",
        ctx["matched"] == "ppt" and ctx["active"] == "ppt" and ctx["control"]["enabled"] is True,
        f"matched={ctx['matched']} active={ctx['active']} switched={ctx['switched']} enabled={ctx['control']['enabled']}",
    )

    ctx2 = http_json(
        base,
        "/api/profiles/context",
        {"process": "chrome.exe", "title": "互动实验室 - 太阳系与四季昼夜", "auto": True},
    )
    check(
        "P1 browser science lab auto-switches to science (no PowerPoint key bleed)",
        ctx2["matched"] == "science" and ctx2["active"] == "science",
        f"matched={ctx2['matched']} active={ctx2['active']} switched={ctx2['switched']}",
    )

    ctx3 = http_json(
        base, "/api/profiles/context", {"process": "notepad.exe", "title": "无标题", "auto": True}
    )
    check(
        "P1 unknown app leaves the active profile alone",
        ctx3["matched"] is None and ctx3["switched"] is False,
        f"matched={ctx3['matched']} switched={ctx3['switched']} active={ctx3['active']}",
    )

    http_json(base, "/api/profiles/active", {"id": "ppt"})


def latency_report(base: str) -> None:
    snap = http_json(base, "/api/latency")
    stages = snap.get("stages", {})
    parts = []
    for name in ("capture_to_server", "infer", "decision", "broadcast", "actuation"):
        st = stages.get(name, {})
        if st.get("count"):
            parts.append(f"{name}: p50={st['p50']:.1f} p95={st['p95']:.1f} n={st['count']}")
    check(
        "P0 frame transport, inference and decision samples recorded",
        all(stages.get(s, {}).get("count") for s in ("infer", "decision", "capture_to_server")),
        " | ".join(parts) if parts else "no samples",
    )
    print("latency snapshot:", json.dumps(snap, ensure_ascii=True)[:400])


def static_asset_checks(base: str) -> None:
    for path in (
        "/static/mediapipe/tasks/hand_landmarker.task",
        "/static/mediapipe/tasks/vision_bundle.mjs",
        "/static/mediapipe/hands/hands.js",
        "/static/gesture-sdk.js",
    ):
        try:
            req = urllib.request.Request(base.rstrip("/") + path, method="HEAD")
            with urllib.request.urlopen(req, timeout=10) as resp:
                ok = resp.status == 200
                size = resp.headers.get("Content-Length")
        except (OSError, ValueError) as exc:
            check(f"static asset {path}", False, f"{exc}")
            continue
        check(f"static asset {path}", ok, f"HTTP {resp.status} bytes={size}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.base

    print(f"== live acceptance against {base} ==")
    status = http_json(base, "/api/status")
    control = status.get("control", {})
    http_json(base, "/api/latency/reset", {})  # clean slate for the telemetry section
    check(
        "server ready + low-latency preset loaded",
        control.get("dynamic_hold_frames") == 2
        and control.get("confirm_conf_high") == 0.88
        and control.get("hold_frames_mid") == 3
        and control.get("dynamic_cooldown_sec") == 0.24
        and control.get("fast_path_confidence") == 0.93
        and control.get("max_triggers_per_sec") == 6
        and control.get("swipe_min_palms") == 0.40
        and control.get("intent_filter") is True,
        json.dumps(
            {
                k: control.get(k)
                for k in (
                    "dynamic_hold_frames",
                    "dynamic_cooldown_sec",
                    "dynamic_opposite_cooldown_sec",
                    "fast_path_confidence",
                    "fast_path_motion",
                    "max_triggers_per_sec",
                )
            }
        ),
    )
    with urllib.request.urlopen(base.rstrip("/") + "/", timeout=10) as response:
        html = response.read().decode("utf-8")
    check(
        "homepage ships the new UI (latency chip + profile picker)",
        'id="latChip"' in html and 'id="profileSelect"' in html,
        "checked served HTML",
    )

    static_asset_checks(base)
    try:
        profile_checks(base)
        decision_checks(control)
        asyncio.run(pointer_stream_checks(base))
        asyncio.run(predict_checks(base))
        latency_report(base)
    finally:
        http_json(base, "/api/profiles/active", {"id": status["profile"]["active"]})
        http_json(base, "/api/control/config", {"enabled": control["enabled"]})

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print(f"\n== {passed}/{total} checks passed ==")
    for name, ok, detail in RESULTS:
        if not ok:
            print(f"  FAILED: {name}  |  {detail}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
