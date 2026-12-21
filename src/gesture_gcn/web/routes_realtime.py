"""Status/control/profile/latency/overlay REST routes and all 6 real-time WebSocket streams."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from dataclasses import replace
from typing import Any
from uuid import uuid4

import torch
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from gesture_gcn.inference.actions import get_actions_schema
from gesture_gcn.inference.buffer import SlidingWindowBuffer
from gesture_gcn.inference.events import (
    DEFAULT_RESPONSIVE_CONFIG,
    PRESET_GESTURES,
    THUMB_FINE_TUNE_GESTURES,
    ControlConfig,
    GestureEventEngine,
)
from gesture_gcn.inference.labels import IDLE_LABELS
from gesture_gcn.inference.pointer import pointer_schema
from gesture_gcn.overlay import OverlayDisplayConfig
from gesture_gcn.web.schemas import (
    LatencySampleRequest,
    ProfileActivateRequest,
    ProfileContextRequest,
    ReplayFrame,
)
from gesture_gcn.web.security import POINTER_FANOUT_SEND_TIMEOUT_S, _ws_origin_allowed
from gesture_gcn.web.state import AppState

logger = logging.getLogger(__name__)


def register_realtime_routes(app: FastAPI, state: AppState) -> None:
    """Mount status/control/profile/overlay REST endpoints and real-time WebSockets."""

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return {
            "experiment_name": state.cfg.experiment_name,
            "device": str(state.device),
            "skeleton_type": state.spec.name,
            "num_joints": state.spec.num_joints,
            "seq_len": state.cfg.data.seq_len,
            "params_m": round(state.recognizer.model.count_parameters() / 1e6, 3),
            "use_shape_branch": state.recognizer.model.shape_branch is not None,
            "labels": state.recognizer.active_labels,
            "neural_labels": state.recognizer.labels,
            "custom_gestures": [
                state.serialize_custom_gesture(e) for e in state.registry.list_all()
            ],
            "recorded_counts": state.store.counts(),
            "overlay_running": state.overlay_manager.is_running(),
            "overlay_subscribers": state.overlay_broadcaster.subscriber_count,
            "overlay_display": state.overlay_hub.get_display_config().model_dump(),
            "control": {
                **state.event_engine.config.model_dump(),
                "subscribers": state.broadcaster.subscriber_count,
            },
            "profile": state.profiles.snapshot(),
            "latency": state.latency.snapshot(),
            "backups": state.checkpoint_backups_info(),
        }

    @app.get("/api/gestures")
    async def list_gestures() -> dict[str, Any]:
        return {
            "presets": PRESET_GESTURES,
            "active_labels": state.recognizer.active_labels,
            "neural_labels": state.recognizer.labels,
            "custom_gestures": [
                state.serialize_custom_gesture(e) for e in state.registry.list_all()
            ],
            "recorded_counts": state.store.counts(),
        }

    @app.get("/api/control/config")
    async def get_control_config() -> dict[str, Any]:
        return {
            **state.event_engine.config.model_dump(),
            "subscribers": state.broadcaster.subscriber_count,
        }

    @app.post("/api/control/config")
    async def update_control_config(cfg_req: ControlConfig) -> dict[str, Any]:
        merged = state.event_engine.config.model_copy(
            update=cfg_req.model_dump(exclude_unset=True)
        )
        if "enabled" in cfg_req.model_fields_set:
            state.user_enabled = cfg_req.enabled
        merged.enabled = state.user_enabled and bool(
            state.profiles.active.control.get("enabled", True)
        )
        updated = state.event_engine.update_config(merged)
        payload = {
            **updated.model_dump(),
            "subscribers": state.broadcaster.subscriber_count,
        }
        await state.broadcaster.broadcast(
            {"event": "config_updated", "config": updated.model_dump()}
        )
        await state.action_broadcaster.broadcast(
            {"event": "config_updated", "config": updated.model_dump()}
        )
        snap = state.overlay_hub.set_control_enabled(updated.enabled)
        await state.overlay_broadcaster.broadcast(snap)
        return payload

    async def _broadcast_profile(snap: dict[str, Any]) -> None:
        payload = {"event": "profile_changed", **snap}
        await state.broadcaster.broadcast(payload)
        await state.action_broadcaster.broadcast(payload)
        overlay_snap = state.overlay_hub.set_control_enabled(
            state.event_engine.config.enabled
        )
        await state.overlay_broadcaster.broadcast(overlay_snap)

    @app.get("/api/latency")
    async def get_latency() -> dict[str, Any]:
        return state.latency.snapshot()

    @app.post("/api/latency")
    async def post_latency(req: LatencySampleRequest) -> dict[str, Any]:
        """Accept actuation timings reported by the standalone PC controller."""
        if (req.samples is None) == (req.value_ms is None):
            raise HTTPException(status_code=422, detail="Provide either samples or value_ms")
        values = req.samples if req.samples is not None else [req.value_ms]
        for value in values:
            assert value is not None
            state.latency.record(req.stage, float(value))
        return {"recorded": True, "stage": req.stage, "count": len(values)}

    @app.post("/api/latency/reset")
    async def reset_latency() -> dict[str, Any]:
        state.latency.reset()
        return state.latency.snapshot()

    @app.get("/api/pointer/schema")
    async def get_pointer_schema() -> dict[str, Any]:
        return {
            **pointer_schema(),
            "tracked_hands": len(state.pointer_hub.keys()),
        }

    @app.get("/api/profiles")
    async def list_profiles() -> dict[str, Any]:
        return {
            **state.profiles.snapshot(),
            "control": state.event_engine.config.model_dump(),
            "context": dict(state.profile_context),
        }

    @app.post("/api/profiles/active")
    async def set_active_profile(req: ProfileActivateRequest) -> dict[str, Any]:
        try:
            snap = state.activate_profile(req.id, manual=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"场景不存在：{req.id}") from exc
        await _broadcast_profile(snap)
        return snap

    @app.get("/api/profiles/context")
    async def get_profile_context() -> dict[str, Any]:
        return {
            "context": dict(state.profile_context),
            "active": state.profiles.active_id,
            "control": state.event_engine.config.model_dump(),
        }

    @app.post("/api/profiles/context")
    async def update_profile_context(req: ProfileContextRequest) -> dict[str, Any]:
        matched = state.profiles.resolve_auto(req.process, req.title)
        state.profile_context.update(
            {
                "process": req.process,
                "title": req.title,
                "auto": bool(req.auto),
                "matched": matched,
                "updated_at": round(time.time(), 3),
            }
        )
        switched = False
        if req.auto:
            guard_snap = state.sync_science_guard()
            if guard_snap is not None:
                await _broadcast_profile(guard_snap)
                switched = True
            elif (
                matched
                and matched != state.profiles.active_id
                and not (matched != "science" and state.has_active_science_client())
            ):
                snap = state.activate_profile(matched, manual=False)
                await _broadcast_profile(snap)
                switched = True
        return {
            "context": dict(state.profile_context),
            "matched": matched,
            "active": state.profiles.active_id,
            "switched": switched,
            "control": state.event_engine.config.model_dump(),
        }

    def _resolve_local_overlay_ws_url(request: Request) -> str:
        port = request.url.port
        if port is None:
            host_hdr = request.headers.get("host", "127.0.0.1:8000")
            port = int(host_hdr.rsplit(":", 1)[1]) if ":" in host_hdr else 8000
        return f"ws://127.0.0.1:{port}/ws/overlay"

    @app.get("/api/overlay/status")
    async def overlay_status() -> dict[str, Any]:
        return {
            "running": state.overlay_manager.is_running(),
            "subscribers": state.overlay_broadcaster.subscriber_count,
            "display": state.overlay_hub.get_display_config().model_dump(),
            "state": state.overlay_hub.snapshot(),
        }

    @app.get("/api/overlay/display")
    async def get_overlay_display() -> dict[str, Any]:
        return state.overlay_hub.get_display_config().model_dump()

    @app.post("/api/overlay/display")
    async def update_overlay_display(cfg_req: OverlayDisplayConfig) -> dict[str, Any]:
        snap = state.overlay_hub.set_display_config(cfg_req)
        await state.overlay_broadcaster.broadcast(snap)
        return snap["display"]

    @app.post("/api/overlay/toggle")
    async def toggle_overlay(request: Request) -> dict[str, Any]:
        ws_url = _resolve_local_overlay_ws_url(request)
        try:
            res = state.overlay_manager.toggle(ws_url)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {**res, "subscribers": state.overlay_broadcaster.subscriber_count}

    @app.post("/api/overlay/stop")
    async def stop_overlay() -> dict[str, Any]:
        res = state.overlay_manager.stop()
        return {**res, "subscribers": state.overlay_broadcaster.subscriber_count}

    @app.websocket("/ws/overlay")
    async def ws_overlay(websocket: WebSocket) -> None:
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
        is_opaque_origin = websocket.headers.get("origin") == "null"
        await state.overlay_broadcaster.connect(websocket)
        try:
            await websocket.send_json(state.overlay_hub.snapshot())
            while True:
                msg = await websocket.receive_json()
                act = msg.get("action")
                if act == "ping":
                    await websocket.send_json({"event": "pong"})
                elif act in ("toggle_control", "toggle_display") and is_opaque_origin:
                    await websocket.send_json({"error": "opaque origin mutation forbidden"})
                elif act == "toggle_control":
                    cur = state.event_engine.config.model_copy()
                    state.user_enabled = not cur.enabled
                    cur.enabled = state.user_enabled and bool(
                        state.profiles.active.control.get("enabled", True)
                    )
                    updated = state.event_engine.update_config(cur)
                    await state.broadcaster.broadcast(
                        {"event": "config_updated", "config": updated.model_dump()}
                    )
                    await state.action_broadcaster.broadcast(
                        {"event": "config_updated", "config": updated.model_dump()}
                    )
                    snap = state.overlay_hub.set_control_enabled(updated.enabled)
                    await state.overlay_broadcaster.broadcast(snap)
                elif act == "toggle_display":
                    field = str(msg.get("field", ""))
                    snap = state.overlay_hub.toggle_display_field(field)
                    await state.overlay_broadcaster.broadcast(snap)
        except WebSocketDisconnect:
            return
        finally:
            state.overlay_broadcaster.disconnect(websocket)

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
        await state.broadcaster.connect(websocket)
        try:
            await websocket.send_json(
                {
                    "event": "connected",
                    "labels": state.recognizer.labels,
                    "config": state.event_engine.config.model_dump(),
                    "profile": state.profiles.active.to_dict(),
                }
            )
            while True:
                msg = await websocket.receive_json()
                if msg.get("action") == "ping":
                    await websocket.send_json({"event": "pong"})
        except WebSocketDisconnect:
            return
        finally:
            state.broadcaster.disconnect(websocket)

    @app.websocket("/ws/actions")
    async def ws_actions(websocket: WebSocket) -> None:
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
        conn_id = id(websocket)
        await state.action_broadcaster.connect(websocket)
        try:
            await websocket.send_json(
                {
                    "event": "connected",
                    "labels": state.recognizer.labels,
                    "config": state.event_engine.config.model_dump(),
                    "profile": state.profiles.active.to_dict(),
                    "schema": get_actions_schema(),
                }
            )
            while True:
                msg = await websocket.receive_json()
                act = msg.get("action")
                if act == "ping":
                    await websocket.send_json({"event": "pong"})
                elif act == "client_state":
                    visible = bool(msg.get("visible", False))
                    active = bool(msg.get("active", visible)) and visible
                    page = str(msg.get("page") or "")
                    guard_snap = state.update_action_client_state(
                        conn_id,
                        active=active,
                        visible=visible,
                        page=page,
                    )
                    if guard_snap is not None:
                        await _broadcast_profile(guard_snap)
        except WebSocketDisconnect:
            return
        finally:
            state.action_broadcaster.disconnect(websocket)
            guard_snap = state.remove_action_client(conn_id)
            if guard_snap is not None:
                with contextlib.suppress(RuntimeError):
                    await _broadcast_profile(guard_snap)

    def _run_predict_batch(
        seqs_by_key: dict[str, torch.Tensor],
        frame_time: float | None = None,
        world_seqs_by_key: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if frame_time is not None:
            kwargs["frame_time"] = frame_time
        if world_seqs_by_key:
            kwargs["world_seqs_by_hand"] = world_seqs_by_key
        with state.infer_lock:
            return state.recognizer.predict_batch(seqs_by_key, **kwargs)

    def _build_replay_config(
        preset: str,
        overrides: dict[str, Any] | None = None,
    ) -> ControlConfig:
        if preset == "live":
            base = state.event_engine.config.model_copy(update={"enabled": True})
        elif preset == "responsive":
            base = DEFAULT_RESPONSIVE_CONFIG.model_copy(
                update={"enabled": True, "dual_conflict_static_dwell_sec": 0.45}
            )
        elif preset == "classic":
            base = ControlConfig(enabled=True)
        elif preset == "fixed_2frame":
            base = ControlConfig(
                enabled=True,
                dynamic_hold_frames=2,
                dynamic_cooldown_sec=0.24,
                dynamic_opposite_cooldown_sec=0.55,
                max_triggers_per_sec=6,
            )
        else:
            raise ValueError(f"未知回放预设: {preset}")
        if overrides:
            return ControlConfig.model_validate({**base.model_dump(), **overrides, "enabled": True})
        return base

    @app.websocket("/ws/predict")
    async def ws_predict(websocket: WebSocket) -> None:
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
        await prediction_session(websocket, replay=False)

    @app.websocket("/ws/replay")
    async def ws_replay(websocket: WebSocket) -> None:
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
        await prediction_session(websocket, replay=True)

    async def prediction_session(websocket: WebSocket, *, replay: bool) -> None:
        await websocket.accept()
        engine = state.event_engine
        frame_time = None
        last_ms = -1
        if replay:
            preset_name = websocket.query_params.get("preset", "live")
            try:
                replay_cfg = _build_replay_config(preset_name)
            except ValueError as exc:
                await websocket.send_json({"error": str(exc)})
                await websocket.close(code=1008, reason="invalid replay preset")
                return
            engine = GestureEventEngine(replay_cfg)
            await websocket.send_json(
                {"control": engine.config.model_dump(), "preset": preset_name}
            )
        conn_id = id(websocket)
        if not replay:
            state.active_predict_conns.add(conn_id)
        ptr_source = f"studio-{conn_id:x}"
        ptr_prefix = ptr_source + ":"
        ptr_tracked: set[str] = set()
        hands = ("Left", "Right")
        bufs: dict[str, SlidingWindowBuffer] = {
            hand: SlidingWindowBuffer(
                seq_len=state.cfg.data.seq_len,
                num_joints=state.spec.num_joints,
            )
            for hand in hands
        }
        world_bufs: dict[str, SlidingWindowBuffer] = {
            hand: SlidingWindowBuffer(
                seq_len=state.cfg.data.seq_len,
                num_joints=state.spec.num_joints,
            )
            for hand in hands
        }

        def hand_key(hand: str) -> str:
            return f"{conn_id}:{hand}"

        async def fanout_inline_pointer(frames: list[dict[str, Any]]) -> None:
            if not frames or not state.pointer_subs:
                return
            payload = {
                "type": "pointer_batch",
                "source": ptr_source,
                "frames": frames,
                "ts": round(time.time(), 3),
            }
            for sub in state.pointer_subs.copy():
                try:
                    await asyncio.wait_for(
                        sub.send_json(payload), timeout=POINTER_FANOUT_SEND_TIMEOUT_S
                    )
                except (TimeoutError, asyncio.TimeoutError):
                    state.pointer_subs.discard(sub)
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(sub.close(code=1013), timeout=1.0)
                except (WebSocketDisconnect, OSError, RuntimeError):
                    state.pointer_subs.discard(sub)

        was_two_hand_zoom = False

        def reset_hand(hand: str | None, *, closing: bool = False) -> None:
            nonlocal was_two_hand_zoom
            targets = hands if hand is None else (hand,)
            was_two_hand_zoom = False
            can_reset_shared_engine = replay or not (
                closing and len(state.active_predict_conns) > 0
            )
            with state.infer_lock:
                for name in targets:
                    if name in bufs:
                        bufs[name].clear()
                        world_bufs[name].clear()
                        state.recognizer.reset_smoothing(hand_key(name))
                    if hand is not None and can_reset_shared_engine:
                        engine.reset(name)
                if hand is None and can_reset_shared_engine:
                    engine.reset(None)

        def _display_pred(pred: Any, suppress: bool = False) -> Any:
            if suppress:
                return pred
            motion = getattr(pred, "motion", None)
            if (
                motion is not None
                and getattr(motion, "thumb_pose", None) in THUMB_FINE_TUNE_GESTURES
                and motion.resting
                and pred.label in IDLE_LABELS
            ):
                return replace(
                    pred,
                    label=motion.thumb_pose,
                    confidence=max(float(motion.thumb_score), 0.90),
                    is_dynamic=False,
                )
            return pred

        def serialize_pred(
            hand: str,
            pred: Any,
            triggered_event: dict[str, Any] | None = None,
            guard_status: str = "",
        ) -> dict[str, Any]:
            out: dict[str, Any] = {
                "hand": hand,
                "label": pred.label,
                "confidence": round(pred.confidence, 4),
                "probabilities": pred.probabilities,
                "motion_energy": pred.motion_energy,
                "is_dynamic": pred.is_dynamic,
                "latency_ms": pred.latency_ms,
                "buffer_fill": len(bufs[hand]) / bufs[hand].seq_len,
            }
            if guard_status:
                out["guard_status"] = guard_status
            if triggered_event is not None:
                out["triggered_event"] = triggered_event
            return out

        try:
            while True:
                msg = await websocket.receive_json()
                if replay:
                    if isinstance(msg, dict) and msg.get("action") == "configure":
                        req_preset = str(msg.get("preset") or "live")
                        raw_overrides = msg.get("overrides")
                        if raw_overrides is not None and not isinstance(raw_overrides, dict):
                            await websocket.send_json({"error": "配置覆盖参数格式错误"})
                            continue
                        try:
                            new_cfg = _build_replay_config(req_preset, raw_overrides)
                        except (ValueError, ValidationError) as exc:
                            await websocket.send_json({"error": f"回放配置无效: {exc}"})
                            continue
                        reset_hand(None)
                        engine = GestureEventEngine(new_cfg)
                        last_ms = -1
                        await websocket.send_json(
                            {"control": engine.config.model_dump(), "preset": req_preset}
                        )
                        continue
                    try:
                        frame = ReplayFrame.model_validate(msg)
                    except ValidationError:
                        await websocket.send_json({"error": "视频时间或手部关键点格式错误"})
                        continue
                    if frame.ms <= last_ms:
                        await websocket.send_json({"error": "视频时间必须严格递增"})
                        continue
                    last_ms = frame.ms
                    frame_time = 60.0 + last_ms / 1000
                    for name in frame.reset:
                        reset_hand(name)
                    if not frame.hands:
                        await websocket.send_json({"events": []})
                        continue
                    msg = {"hands": frame.hands}
                action = msg.get("action")
                if action == "reset":
                    h_side = msg.get("hand")
                    reset_hand(h_side)
                    removed_ptr = [h_side] if h_side in hands else sorted(ptr_tracked)
                    if removed_ptr:
                        ptr_lost = []
                        for s_name in removed_ptr:
                            ptr_tracked.discard(s_name)
                            state.pointer_hub.release(ptr_prefix + s_name)
                            ptr_lost.append({"type": "pointer_lost", "hand": s_name})
                        await fanout_inline_pointer(ptr_lost)
                    snap = state.overlay_hub.reset(h_side)
                    await state.overlay_broadcaster.broadcast(snap)
                    await websocket.send_json({"status": "reset", "hand": h_side})
                    continue

                if action == "hands_idle":
                    h_side = msg.get("hand")
                    if h_side in ptr_tracked:
                        ptr_tracked.discard(h_side)
                        state.pointer_hub.release(ptr_prefix + h_side)
                        await fanout_inline_pointer([{"type": "pointer_lost", "hand": h_side}])
                    snap = state.overlay_hub.reset(h_side)
                    await state.overlay_broadcaster.broadcast(snap)
                    await websocket.send_json({"status": "hands_idle", "hand": h_side})
                    continue

                if state.device.type == "mps" and state.train_progress.get("running"):
                    await websocket.send_json({"status": "training"})
                    continue

                capture_ts = msg.get("t")
                if isinstance(capture_ts, (int, float)):
                    elapsed = time.time() * 1000.0 - capture_ts
                    if 0 <= elapsed <= 60000:
                        state.latency.record("capture_to_server", elapsed)
                    else:
                        capture_ts = None
                else:
                    capture_ts = None

                hands_payload = msg.get("hands")
                world_payload = msg.get("world_hands")
                inline_pointer = bool(msg.get("pointer")) and not replay
                if isinstance(hands_payload, dict) and hands_payload:
                    seqs_by_key: dict[str, torch.Tensor] = {}
                    world_seqs_by_key: dict[str, torch.Tensor] = {}
                    key_to_hand: dict[str, str] = {}
                    landmarks_by_hand: dict[str, list[list[float]]] = {}
                    try:
                        ordered_items = sorted(
                            hands_payload.items(),
                            key=lambda kv: 0 if kv[0] == "Left" else 1,
                        )
                        for raw_hand, lms in ordered_items:
                            if not lms:
                                continue
                            hand = "Left" if raw_hand == "Left" else "Right"
                            bufs[hand].push(lms)
                            k = hand_key(hand)
                            seqs_by_key[k] = bufs[hand].get_sequence()
                            if isinstance(world_payload, dict) and world_payload.get(raw_hand):
                                with contextlib.suppress(ValueError):
                                    world_bufs[hand].push(world_payload[raw_hand])
                                    world_seqs_by_key[k] = world_bufs[hand].get_sequence()
                            key_to_hand[k] = hand
                            landmarks_by_hand[hand] = lms
                    except ValueError as exc:
                        await websocket.send_json({"error": str(exc)})
                        continue

                    if not seqs_by_key:
                        continue

                    t_infer = time.perf_counter()
                    preds = await asyncio.to_thread(
                        _run_predict_batch,
                        seqs_by_key,
                        frame_time,
                        world_seqs_by_key or None,
                    )
                    if not replay:
                        state.latency.record("infer", (time.perf_counter() - t_infer) * 1000.0)
                    results: dict[str, Any] = {}
                    fired_events: list[dict[str, Any]] = []
                    t_decision = time.perf_counter()

                    suppress_single = False
                    zoom_evt: dict[str, Any] | None = None
                    zoom_ui: dict[str, Any] = {"active": False}
                    if "Left" in landmarks_by_hand and "Right" in landmarks_by_hand:
                        suppress_single, zoom_evt, zoom_ui = engine.process_two_hand_zoom(
                            landmarks_by_hand["Left"],
                            landmarks_by_hand["Right"],
                            preds[hand_key("Left")],
                            preds[hand_key("Right")],
                            now=frame_time,
                        )
                    else:
                        engine.reset_two_hand_zoom()

                    if was_two_hand_zoom and not suppress_single:
                        for h_name in hands:
                            bufs[h_name].truncate(keep_last=3)
                            with state.infer_lock:
                                state.recognizer.reset_smoothing(hand_key(h_name))
                    was_two_hand_zoom = suppress_single

                    if zoom_evt is not None:
                        fired_events.append(zoom_evt)

                    for k, pred in preds.items():
                        hand = key_to_hand[k]
                        buf_len = len(bufs[hand]) if pred.motion is not None else None
                        evt = (
                            None
                            if suppress_single
                            else engine.process(hand, pred, now=frame_time, buffer_frames=buf_len)
                        )
                        if evt is not None:
                            fired_events.append(evt)
                        if not replay:
                            results[hand] = serialize_pred(
                                hand,
                                _display_pred(pred, suppress_single),
                                triggered_event=evt,
                                guard_status="" if suppress_single else engine.guard_reason(hand),
                            )
                        if evt is not None and evt.get("is_dynamic"):
                            bufs[hand].truncate(keep_last=3)
                            world_bufs[hand].truncate(keep_last=3)
                            with state.infer_lock:
                                state.recognizer.commit_trigger(k, evt["gesture"], now=frame_time)
                                state.recognizer.reset_smoothing(k, keep_swipe_guard=True)

                    if replay:
                        await websocket.send_json(
                            {
                                "events": [
                                    {"gesture": e["gesture"], "hand": e["hand"], "ms": last_ms}
                                    for e in fired_events
                                ]
                            }
                        )
                        continue

                    state.latency.record(
                        "decision", (time.perf_counter() - t_decision) * 1000.0
                    )
                    t_broadcast = time.perf_counter()
                    for evt in fired_events:
                        await state.emit_gesture(evt, capture_ts)
                    if fired_events:
                        state.latency.record(
                            "broadcast", (time.perf_counter() - t_broadcast) * 1000.0
                        )

                    if inline_pointer:
                        now_ptr = time.time()
                        ptr_frames: list[dict[str, Any]] = []
                        for h_side, h_lms in landmarks_by_hand.items():
                            pkey = ptr_prefix + h_side
                            if (
                                not state.profiles.active.semantic
                                or not state.event_engine.config.enabled
                            ):
                                if h_side in ptr_tracked:
                                    ptr_tracked.discard(h_side)
                                    state.pointer_hub.release(pkey)
                                    ptr_frames.append({"type": "pointer_lost", "hand": h_side})
                                continue
                            pframe = state.pointer_hub.update(
                                pkey,
                                h_side,
                                h_lms,
                                ts=now_ptr,
                                gesture=str((results.get(h_side) or {}).get("label") or ""),
                                capture_ts=(
                                    float(capture_ts)
                                    if isinstance(capture_ts, (int, float))
                                    and math.isfinite(capture_ts)
                                    else None
                                ),
                            )
                            if pframe is not None:
                                ptr_tracked.add(h_side)
                                ptr_frames.append(pframe)
                        await fanout_inline_pointer(ptr_frames)

                    overlay_snap = state.overlay_hub.update_frame(
                        results_by_hand=results,
                        control_enabled=state.event_engine.config.enabled,
                        require_left_lock=state.event_engine.config.require_left_lock,
                        lock_gesture=state.event_engine.config.lock_gesture,
                        two_hand_zoom=zoom_ui,
                        two_hand_event=zoom_evt,
                    )
                    await state.overlay_broadcaster.broadcast(overlay_snap)

                    resp: dict[str, Any] = {
                        "results": results,
                        "subscribers": state.broadcaster.subscriber_count,
                        "control_enabled": state.event_engine.config.enabled,
                        "overlay_display": state.overlay_hub.get_display_config().model_dump(),
                        "overlay_running": (
                            state.overlay_manager.is_running()
                            or state.overlay_broadcaster.subscriber_count > 0
                        ),
                        "two_hand_zoom": zoom_ui,
                    }
                    if zoom_evt is not None:
                        resp["triggered_event"] = zoom_evt
                    resp["server_ts"] = round(time.time(), 3)
                    if isinstance(capture_ts, (int, float)):
                        resp["t"] = capture_ts
                    await websocket.send_json(resp)
                    continue

                landmarks = msg.get("landmarks")
                if not landmarks:
                    continue

                state.event_engine.reset_two_hand_zoom()
                if was_two_hand_zoom:
                    for h_name in hands:
                        bufs[h_name].truncate(keep_last=3)
                        with state.infer_lock:
                            state.recognizer.reset_smoothing(hand_key(h_name))
                    was_two_hand_zoom = False

                hand = "Left" if msg.get("hand") == "Left" else "Right"
                try:
                    bufs[hand].push(landmarks)
                    k = hand_key(hand)
                    preds = await asyncio.to_thread(
                        _run_predict_batch, {k: bufs[hand].get_sequence()}
                    )
                except ValueError as exc:
                    await websocket.send_json({"error": str(exc), "hand": hand})
                    continue

                pred_single = preds[k]
                buf_len = len(bufs[hand]) if pred_single.motion is not None else None
                evt = state.event_engine.process(hand, pred_single, buffer_frames=buf_len)
                if evt is not None:
                    await state.emit_gesture(evt, capture_ts)
                payload = serialize_pred(hand, _display_pred(pred_single), triggered_event=evt)
                overlay_snap = state.overlay_hub.update_frame(
                    results_by_hand={hand: payload},
                    control_enabled=state.event_engine.config.enabled,
                    require_left_lock=state.event_engine.config.require_left_lock,
                    lock_gesture=state.event_engine.config.lock_gesture,
                )
                await state.overlay_broadcaster.broadcast(overlay_snap)
                if evt is not None and evt.get("is_dynamic"):
                    bufs[hand].truncate(keep_last=3)
                    with state.infer_lock:
                        state.recognizer.commit_trigger(k, evt["gesture"])
                        state.recognizer.reset_smoothing(k, keep_swipe_guard=True)
                await websocket.send_json(payload)
        except WebSocketDisconnect:
            return
        finally:
            if not replay:
                state.active_predict_conns.discard(conn_id)
            reset_hand(None, closing=True)
            if not replay:
                if ptr_tracked:
                    lost_frames = [
                        {"type": "pointer_lost", "hand": s_name}
                        for s_name in sorted(ptr_tracked)
                    ]
                    ptr_tracked.clear()
                    state.pointer_hub.reset(ptr_prefix)
                    with contextlib.suppress(RuntimeError):
                        asyncio.get_running_loop().create_task(fanout_inline_pointer(lost_frames))
                if not state.active_predict_conns:
                    snap = state.overlay_hub.reset(None)
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(state.overlay_broadcaster.broadcast(snap))
                    except RuntimeError:
                        logger.debug("Event loop closed before overlay reset broadcast")

    @app.websocket("/ws/pointer")
    async def ws_pointer(websocket: WebSocket) -> None:
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
        await websocket.accept()
        is_opaque_origin = websocket.headers.get("origin") == "null"
        source = uuid4().hex
        prefix = source + ":"
        tracked: set[str] = set()

        async def publish(frames: list[dict[str, Any]], *, echo: bool = False) -> None:
            if not frames:
                return
            payload = {
                "type": "pointer_batch",
                "source": source,
                "frames": frames,
                "ts": round(time.time(), 3),
            }
            if echo:
                await websocket.send_json(payload)
            for sub in state.pointer_subs.copy():
                if sub is websocket:
                    continue
                try:
                    await asyncio.wait_for(
                        sub.send_json(payload), timeout=POINTER_FANOUT_SEND_TIMEOUT_S
                    )
                except (TimeoutError, asyncio.TimeoutError):
                    state.pointer_subs.discard(sub)
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(sub.close(code=1013), timeout=1.0)
                except (WebSocketDisconnect, OSError, RuntimeError):
                    state.pointer_subs.discard(sub)

        def lost(hand: str) -> dict[str, str]:
            tracked.discard(hand)
            state.pointer_hub.release(prefix + hand)
            return {"type": "pointer_lost", "hand": hand}

        try:
            while True:
                msg = await websocket.receive_json()
                action = msg.get("action")
                if action == "subscribe":
                    state.pointer_subs.add(websocket)
                    await websocket.send_json({"status": "subscribed"})
                    continue
                if action == "reset":
                    hand = msg.get("hand")
                    removed = [hand] if hand in ("Left", "Right") else sorted(tracked)
                    await publish([lost(side) for side in removed])
                    await websocket.send_json({"status": "reset", "hand": hand})
                    continue

                if is_opaque_origin:
                    continue
                hands_payload = msg.get("hands")
                if not isinstance(hands_payload, dict) or not hands_payload:
                    continue

                capture_ts = msg.get("t")
                now = time.time()
                gesture = str(msg.get("gesture") or "")
                frames: list[dict[str, Any]] = []
                for raw_hand, lms in hands_payload.items():
                    hand = "Left" if raw_hand == "Left" else "Right"
                    key = f"{prefix}{hand}"
                    if (
                        not lms
                        or not state.profiles.active.semantic
                        or not state.event_engine.config.enabled
                    ):
                        frames.append(lost(hand))
                        continue
                    frame = state.pointer_hub.update(
                        key,
                        hand,
                        lms,
                        ts=now,
                        gesture=gesture,
                        capture_ts=(
                            float(capture_ts)
                            if isinstance(capture_ts, (int, float))
                            and math.isfinite(capture_ts)
                            else None
                        ),
                    )
                    if frame is not None:
                        tracked.add(hand)
                        frames.append(frame)
                    else:
                        frames.append(lost(hand))
                await publish(frames, echo=True)
        except WebSocketDisconnect:
            return
        finally:
            state.pointer_subs.discard(websocket)
            await publish([lost(side) for side in sorted(tracked)])
            state.pointer_hub.reset(prefix)
