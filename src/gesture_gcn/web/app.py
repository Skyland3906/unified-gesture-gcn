"""FastAPI + WebSocket backend serving real-time UnifiedGestureGCN inference & live training."""

from __future__ import annotations

import asyncio
import logging
import math
import mimetypes
import threading
import time
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

logger = logging.getLogger(__name__)

# Ensure ES module (.mjs) and WebAssembly (.wasm) serve with proper MIME types on all platforms
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

import torch
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat, ValidationError

from gesture_gcn.config import ExperimentConfig
from gesture_gcn.data.skeleton import get_skeleton_spec
from gesture_gcn.data.synthetic import GESTURE_LABELS, build_synthetic_dataloaders
from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.engine.trainer import Trainer, resolve_device
from gesture_gcn.inference.actions import (
    build_action_event,
    get_actions_schema,
    translate_gesture_event,
)
from gesture_gcn.inference.buffer import SlidingWindowBuffer
from gesture_gcn.inference.custom_registry import (
    BUILTIN_GESTURE_IDS,
    PC_ACTION_PRESETS,
    SEMANTIC_ACTION_PRESETS,
    CustomGestureEntry,
    CustomGestureRegistry,
    PcActionBinding,
    SemanticActionBinding,
)
from gesture_gcn.inference.events import (
    DEFAULT_RESPONSIVE_CONFIG,
    PRESET_GESTURES,
    ControlConfig,
    EventBroadcaster,
    GestureEventEngine,
    action_for_gesture,
)
from gesture_gcn.inference.latency import LatencyMonitor
from gesture_gcn.inference.pointer import PointerStreamHub, pointer_schema
from gesture_gcn.inference.profiles import ProfileManager
from gesture_gcn.inference.recognizer import CustomPrototype, GestureRecognizer
from gesture_gcn.inference.recorder import CustomGestureStore
from gesture_gcn.models.network import UnifiedGestureGCN
from gesture_gcn.overlay import OverlayDisplayConfig, OverlayProcessManager, OverlayStateHub
from gesture_gcn.web.case_store import TeachingCaseStore, build_ai_prompt_template

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Upper bound for a single `/ws/pointer` fan-out send. See `ws_pointer.publish`.
POINTER_FANOUT_SEND_TIMEOUT_S = 0.5

# 教师上传案例的同源隔离策略：不给 allow-same-origin，浏览器会把案例页放进「不透明源」
# （origin = null），因此它无法读取本站 API 响应（/api/cases 等因 CORS 失败）、无法访问
# localStorage / cookie / IndexedDB，也无法调用摄像头等需要源权限的能力。
# 保留的沙箱能力都是 ScienceCase v1.1 单文件案例实际用到的：
#   allow-scripts（canvas 绘制、/static/gesture-sdk.js、/static/vendor/three.min.js）
#   allow-forms / allow-modals / allow-popups / allow-downloads（CSV 导出）
#   allow-top-navigation-by-user-activation（「← 返回案例广场」这类用户点击链接）
# 顶层导航刻意不用裸的 allow-top-navigation：后者允许案例脚本在无任何用户操作的情况下
# 把顶层窗口跳到任意 URL（钓鱼/跳转风险）。按用户激活版本保留了点击链接跳转的能力，
# 但拦掉了脚本自动跳转。
# 语义动作仍可工作：SDK 用 location.host 拼 ws://…/ws/actions，WebSocket 不受 CORS 限制，
# 且 /ws/actions 的 Origin 校验（见 _ws_origin_allowed）显式放行不透明源的 `null`。
UPLOADED_CASE_CSP = (
    "sandbox allow-scripts allow-forms allow-modals allow-popups allow-downloads "
    "allow-top-navigation-by-user-activation"
)


def _ws_origin_allowed(websocket: WebSocket) -> bool:
    """Reject cross-site browser WebSocket handshakes (CSWSH guard).

    Browsers do not apply CORS to WebSocket, so any page the user visits can open
    ``ws://127.0.0.1:8000/ws/...`` and subscribe to the gesture stream — or, on
    ``/ws/predict``, feed synthetic landmarks that trigger real semantic actions.
    Binding to 127.0.0.1 does not help: the victim's own browser makes the request.

    Accepted:
      * no ``Origin`` header — native clients (``pc_controller.py``, ``gesture_overlay.py``,
        ``laser_pointer.py``, probe scripts) and the FastAPI ``TestClient``.
      * ``Origin: null`` — uploaded cases, which are deliberately served from an
        opaque origin by :data:`UPLOADED_CASE_CSP`.
      * same-origin — the Studio pages served by this app.

    Everything else (e.g. ``https://evil.example``) is rejected.
    """
    origin = websocket.headers.get("origin")
    if origin is None or origin == "null":
        return True
    host = websocket.headers.get("host")
    if not host:
        return False
    # Origin is a full URL ("http://host:port"); compare against the Host header.
    parsed = urlsplit(origin)
    return parsed.netloc == host


HandSide = Literal["Left", "Right"]
HandPoints = Annotated[
    list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]], Field(min_length=21, max_length=21)
]


class ReplayFrame(BaseModel):
    ms: int = Field(strict=True, ge=0, le=2**53)
    hands: dict[HandSide, HandPoints]
    reset: list[HandSide] = Field(default_factory=list)


class RecordSampleRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=48)
    frames: list[list[list[float]]] = Field(..., min_length=4)
    num_slices: int = Field(default=1, ge=1, le=6)


class TrainRequest(BaseModel):
    epochs: int = Field(default=18, ge=4, le=100)
    use_shape_branch: bool | None = None


class CreateCustomGestureRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=32)
    kind: str = Field(default="static", pattern="^(static|dynamic)$")
    threshold: float = Field(default=0.78, ge=0.55, le=0.96)
    enabled: bool = True
    mirror_hands: bool | None = None
    semantic_action: SemanticActionBinding | None = None
    pc_action: PcActionBinding | None = None


class UpdateCustomGestureRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=32)
    kind: str | None = Field(default=None, pattern="^(static|dynamic)$")
    threshold: float | None = Field(default=None, ge=0.55, le=0.96)
    enabled: bool | None = None
    mirror_hands: bool | None = None
    semantic_action: SemanticActionBinding | None = None
    pc_action: PcActionBinding | None = None
    clear_semantic_action: bool = False
    clear_pc_action: bool = False


class CustomSampleRequest(BaseModel):
    frames: list[list[list[float]]] = Field(..., min_length=4)
    num_slices: int = Field(default=1, ge=1, le=6)


class FinetuneCustomRequest(BaseModel):
    epochs: int = Field(default=16, ge=4, le=80)
    use_shape_branch: bool | None = None


class TriggerActionRequest(BaseModel):
    action: str = Field(..., min_length=1, max_length=48)
    params: dict[str, Any] = Field(default_factory=dict)
    source_gesture: str = Field(default="api_trigger", max_length=64)


LatencyMs = Annotated[float, Field(ge=0.0, le=60000.0, allow_inf_nan=False)]


class LatencySampleRequest(BaseModel):
    stage: Literal["actuation", "event_to_key", "frame_to_key"] = "actuation"
    value_ms: LatencyMs | None = None
    samples: list[LatencyMs] | None = Field(default=None, min_length=1, max_length=240)


class ProfileActivateRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=32)


class ProfileContextRequest(BaseModel):
    process: str | None = Field(default=None, max_length=160)
    title: str | None = Field(default=None, max_length=240)
    auto: bool = True


class UploadCaseRequest(BaseModel):
    filename: str = Field(default="custom_case.html", max_length=128)
    html: str = Field(..., min_length=16)
    title: str | None = Field(default=None, max_length=64)
    emoji: str | None = Field(default=None, max_length=8)
    grade: str | None = Field(default=None, max_length=32)
    subject: str | None = Field(default=None, max_length=40)
    author: str | None = Field(default=None, max_length=32)
    summary: str | None = Field(default=None, max_length=240)
    engine: str | None = Field(default=None, max_length=24)
    tags: list[str] | str | None = None


class _AppState:
    def __init__(
        self,
        cfg: ExperimentConfig,
        checkpoint_path: Path,
        custom_store_path: Path,
        project_root: Path,
        cases_dir: Path | None = None,
        custom_registry_path: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.train_device = resolve_device(cfg.device)
        # On Apple Silicon (auto -> mps), run real-time B=1/2 inference on CPU + TorchScript
        # so small ops avoid Metal dispatch overhead and don't contend with browser WebGL HandLandmarker.
        self.device = (
            torch.device("cpu")
            if (cfg.device == "auto" and self.train_device.type == "mps")
            else self.train_device
        )
        self.checkpoint_path = checkpoint_path
        self.spec = get_skeleton_spec(cfg.data.skeleton_type)
        self.store = CustomGestureStore(
            store_path=custom_store_path,
            seq_len=cfg.data.seq_len,
            num_joints=self.spec.num_joints,
        )
        self.registry = CustomGestureRegistry(
            custom_registry_path or custom_store_path.with_name("custom_gesture_registry.json")
        )
        self.recognizer = self._load_or_bootstrap_recognizer()
        # Keep the reported device in sync with the recognizer that actually serves
        # inference (P0-5 latency-based selection may swap a CUDA model for a CPU one).
        self.device = self.recognizer.device
        self.infer_lock = threading.Lock()
        self.train_lock = threading.Lock()
        self.train_progress: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "progress": 0.0,
            "epoch": 0,
            "total_epochs": 0,
            "train_loss": None,
            "train_acc": None,
            "use_shape_branch": self.recognizer.model.shape_branch is not None,
            "message": "就绪",
            "error": None,
        }
        # P0: boot with the low-latency preset (2-frame confirm / 240 ms dynamic cooldown)
        # plus 450 ms dwell for single-hand poses that share shapes with two-hand combos.
        self.event_engine = GestureEventEngine(
            DEFAULT_RESPONSIVE_CONFIG.model_copy(update={"dual_conflict_static_dwell_sec": 0.45})
        )
        self.latency = LatencyMonitor()
        self.pointer_hub = PointerStreamHub()
        # Passive listeners (desktop laser overlay, projector HUD) that only *read*
        # the smoothed stream, so one browser tab can drive any number of overlays.
        self.pointer_subs: set[Any] = set()
        self.profiles = self.load_profiles(project_root / "configs" / "profiles.yaml")
        self.profile_context: dict[str, Any] = {
            "process": None,
            "title": None,
            "auto": True,
            "matched": None,
            "updated_at": 0.0,
        }
        self.broadcaster = EventBroadcaster()
        self.action_broadcaster = EventBroadcaster()
        self.overlay_hub = OverlayStateHub(
            control_enabled=self.event_engine.config.enabled,
            pc_control_path=project_root / "configs" / "pc_control.yaml",
        )
        self.overlay_broadcaster = EventBroadcaster()
        self.overlay_manager = OverlayProcessManager(project_root)
        self.case_store = TeachingCaseStore(cases_dir or (project_root / "data" / "cases"))
        self.sync_custom_gestures()
        # A profile may start with control disabled (e.g. "纯演示")
        self.user_enabled = True
        self.sync_profile_control()

    # -- scenario profiles -------------------------------------------------
    def load_profiles(self, path: Path) -> ProfileManager:
        if path.exists():
            try:
                return ProfileManager.from_file(path)
            except Exception as exc:  # pragma: no cover - config guard
                logger.warning("Failed to load profiles from %s (%s); using defaults", path, exc)
        return ProfileManager.default()

    def sync_profile_control(self) -> dict[str, Any]:
        """Push the active profile's control switches into the live event engine."""
        profile = self.profiles.active
        enabled = self.user_enabled and bool(profile.control.get("enabled", True))
        self.event_engine.update_config(
            self.event_engine.config.model_copy(update={"enabled": enabled})
        )
        return self.event_engine.config.model_dump()

    def allows_semantic(self, action: str) -> bool:
        return self.profiles.active.semantic and self.profiles.allows_action(action)

    async def emit_gesture(self, event: dict[str, Any], frame_ts: float | None) -> None:
        """Filter each channel by the action actually bound to it."""
        enriched = self.enrich_gesture_event(event)
        if frame_ts is not None:
            enriched = {**enriched, "frame_ts_ms": frame_ts}
        pc_action = (enriched.get("pc_action") or {}).get("action")
        pc_action = pc_action or action_for_gesture(enriched["gesture"])
        if self.profiles.active.system_control and self.profiles.allows_action(pc_action):
            await self.broadcaster.broadcast(enriched)
        semantic = translate_gesture_event(
            enriched,
            extra_map=self.registry.semantic_action_map(),
            zh_names=self.registry.zh_name_map(),
        )
        if semantic is not None and self.allows_semantic(semantic["action"]):
            await self.action_broadcaster.broadcast(semantic)

    def activate_profile(self, profile_id: str) -> dict[str, Any]:
        previous = self.profiles.active_id
        self.profiles.activate(profile_id)
        if previous != profile_id:
            self.event_engine.reset()
        control = self.sync_profile_control()
        return {**self.profiles.snapshot(), "control": control}

    def sync_custom_gestures(self) -> None:
        """Rebuild active few-shot custom prototypes and sync overlay/recognizer metadata."""
        entries = self.registry.list_all()
        zh_map = self.registry.zh_name_map()
        func_map = {
            e.id: short
            for e in entries
            if e.enabled and (short := self.registry.func_short_zh(e.id))
        }
        self.overlay_hub.set_custom_metadata(zh_map, func_map)

        with self.infer_lock:
            head_set = set(self.recognizer.labels)
            prototypes: list[CustomPrototype] = []
            for e in entries:
                if not e.enabled or e.id in head_set:
                    continue
                clips = self.store.get_clip_tensors(e.id, target_t=self.cfg.data.seq_len)
                if not clips:
                    continue
                try:
                    proto = self.recognizer.build_prototype(
                        label=e.id,
                        kind=e.kind,
                        raw_seqs=clips,
                        threshold=e.threshold,
                        mirror_hands=e.mirror_hands,
                    )
                    prototypes.append(proto)
                except (ValueError, RuntimeError) as exc:
                    logger.warning("Failed to build prototype for %s: %s", e.id, exc)
            self.recognizer.set_custom_prototypes(
                prototypes,
                custom_kinds=self.registry.kind_map(),
            )

    def serialize_custom_gesture(self, entry: CustomGestureEntry) -> dict[str, Any]:
        counts = self.store.counts()
        clip_count = counts.get(entry.id, 0)
        in_head = entry.id in self.recognizer.labels
        if not entry.enabled:
            mode = "disabled"
        elif in_head:
            mode = "finetuned"
        elif clip_count > 0:
            mode = "prototype"
        else:
            mode = "needs_samples"
        return {
            **entry.model_dump(),
            "clip_count": clip_count,
            "mode": mode,
            "in_neural_head": in_head,
        }

    def enrich_gesture_event(self, evt: dict[str, Any]) -> dict[str, Any]:
        """Attach custom gesture Chinese display name & live PC action binding if configured."""
        gesture = str(evt.get("gesture") or "")
        entry = self.registry.get(gesture)
        if entry is None:
            return evt
        enriched = dict(evt)
        enriched["gesture_zh"] = entry.name
        pc_map = self.registry.pc_action_map()
        if gesture in pc_map:
            enriched["pc_action"] = pc_map[gesture]
        return enriched

    def set_train_progress(self, **updates: Any) -> None:
        with self.train_lock:
            self.train_progress.update(updates)

    def get_train_progress(self) -> dict[str, Any]:
        with self.train_lock:
            return dict(self.train_progress)

    def _load_or_bootstrap_recognizer(self) -> GestureRecognizer:
        if self.checkpoint_path.exists():
            # P0-5: when device selection is "auto", let measured latency decide.
            recognizer, _ = GestureRecognizer.from_checkpoint(
                self.checkpoint_path,
                self.device,
                pick_device_by_latency=self.cfg.device == "auto",
            )
            return recognizer

        # Bootstrap a ready-to-run checkpoint using the synthetic static+dynamic benchmark
        torch.manual_seed(self.cfg.seed)
        train_loader, val_loader, spec, in_channels = build_synthetic_dataloaders(
            self.cfg.data, seed=self.cfg.seed
        )
        model = UnifiedGestureGCN(cfg=self.cfg.model, spec=spec, in_channels=in_channels)
        trainer = Trainer(model=model, cfg=self.cfg.train, device=self.train_device)
        trainer.fit(train_loader, val_loader)

        preprocessor = SkeletonPreprocessor(
            spec=spec,
            use_bone_fusion=self.cfg.data.use_bone_fusion,
            scale_floor=self.cfg.data.norm_scale_floor,
            use_velocity=self.cfg.data.use_velocity,
        )
        recognizer = GestureRecognizer(
            model=model,
            preprocessor=preprocessor,
            labels=list(GESTURE_LABELS),
            device=self.device,
        )
        if self.cfg.device == "auto" and self.train_device.type == "cuda":
            import copy

            from gesture_gcn.engine.trainer import median_forward_ms

            # P0-5: serve B=1 real-time inference on the fastest device measured
            # through the compiled forward (CUDA can lose to CPU at batch=1).
            seq_len = self.cfg.data.seq_len
            cpu_rec = GestureRecognizer(
                model=copy.deepcopy(model),
                preprocessor=preprocessor,
                labels=list(GESTURE_LABELS),
                device=torch.device("cpu"),
            )
            cpu_rec.compile_for_inference(seq_len)
            recognizer.compile_for_inference(seq_len)
            x0 = torch.zeros(1, in_channels, seq_len, spec.num_joints)
            dr0 = torch.zeros(1, 3, spec.num_joints)
            cpu_ms = median_forward_ms(cpu_rec._forward, x0, dr0)
            train_ms = median_forward_ms(
                recognizer._forward, x0.to(self.train_device), dr0.to(self.train_device)
            )
            if cpu_ms < train_ms:
                recognizer = cpu_rec
        recognizer.compile_for_inference(self.cfg.data.seq_len)
        recognizer.save_checkpoint(self.checkpoint_path, self.cfg.data)
        return recognizer


def create_app(
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
    custom_store_path: Path | None = None,
    cases_dir: Path | None = None,
    custom_registry_path: Path | None = None,
) -> FastAPI:
    project_root = Path(__file__).resolve().parents[3]
    cfg = (
        ExperimentConfig.from_yaml(config_path)
        if config_path is not None
        else ExperimentConfig.from_yaml(project_root / "configs" / "default.yaml")
    )
    ckpt = checkpoint_path or (project_root / "checkpoints" / "unified_gesture_gcn.pt")
    store = custom_store_path or (project_root / "data" / "custom_gestures.json")

    state = _AppState(
        cfg=cfg,
        checkpoint_path=ckpt,
        custom_store_path=store,
        project_root=project_root,
        cases_dir=cases_dir,
        custom_registry_path=custom_registry_path,
    )
    app = FastAPI(title="Unified Gesture GCN Live Studio", version="0.1.0")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/replay")
    async def replay_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "replay.html", headers={"Cache-Control": "no-store"})

    @app.get("/science")
    async def science_lab() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "science_lab.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/microscope")
    async def microscope_lab() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "microscope_lab.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/optics")
    async def optics_lab() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "optics_lab.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/pendulum")
    async def pendulum_lab() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "pendulum_lab.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/lens")
    async def lens_lab() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "lens_lab.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/cases")
    @app.get("/hub")
    async def cases_hub() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "cases_hub.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/cases/{case_id}")
    async def serve_uploaded_case(case_id: str) -> FileResponse:
        html_path = state.case_store.get_uploaded_html_path(case_id)
        if html_path is None:
            raise HTTPException(status_code=404, detail="教学案例不存在")
        return FileResponse(
            html_path,
            media_type="text/html; charset=utf-8",
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": UPLOADED_CASE_CSP,
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
            },
        )

    @app.get("/api/cases")
    async def list_cases(q: str = "", engine: str = "", source: str = "") -> dict[str, Any]:
        cases = state.case_store.list_cases(query=q, engine=engine, source=source)
        return {
            "total": len(cases),
            "cases": cases,
        }

    @app.get("/api/cases/prompt-template")
    async def get_case_prompt_template(topic: str = "", grade: str = "小学科学") -> dict[str, Any]:
        return {
            "topic": topic or "小学四年级《简单电路与串并联》",
            "grade": grade or "小学科学",
            "prompt": build_ai_prompt_template(topic=topic, grade=grade),
        }

    @app.post("/api/cases/upload")
    async def upload_case(req: UploadCaseRequest) -> dict[str, Any]:
        overrides = {
            k: v
            for k, v in req.model_dump(exclude={"filename", "html"}).items()
            if v is not None and v != ""
        }
        try:
            record = state.case_store.save_uploaded_case(
                html=req.html,
                filename=req.filename,
                overrides=overrides,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "uploaded": True,
            "case": record,
        }

    @app.delete("/api/cases/{case_id}")
    async def delete_case(case_id: str) -> dict[str, Any]:
        if case_id.startswith("builtin-"):
            raise HTTPException(status_code=400, detail="官方标杆案例不可删除")
        removed = state.case_store.delete_case(case_id)
        if not removed:
            raise HTTPException(status_code=404, detail="未找到可删除的上传案例")
        return {"deleted": True, "id": case_id}

    @app.get("/api/actions")
    async def list_actions() -> dict[str, Any]:
        return {
            **get_actions_schema(),
            "control_enabled": state.event_engine.config.enabled,
            "action_subscribers": state.action_broadcaster.subscriber_count,
        }

    @app.post("/api/actions/trigger")
    async def trigger_action(req: TriggerActionRequest) -> dict[str, Any]:
        action_evt = build_action_event(
            action=req.action,
            params=req.params,
            source_gesture=req.source_gesture,
        )
        if not state.event_engine.config.enabled or not state.allows_semantic(action_evt["action"]):
            raise HTTPException(status_code=403, detail="当前场景已禁用该动作")
        await state.action_broadcaster.broadcast(action_evt)
        return {
            "dispatched": True,
            "subscribers": state.action_broadcaster.subscriber_count,
            "event": action_evt,
        }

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
        # Older clients send only the toggle and classic fields. Explicit null still
        # removes an optional override, while absent keys keep their current values.
        merged = state.event_engine.config.model_copy(update=cfg_req.model_dump(exclude_unset=True))
        if "enabled" in cfg_req.model_fields_set:
            state.user_enabled = cfg_req.enabled
        merged.enabled = state.user_enabled and bool(state.profiles.active.control.get("enabled", True))
        updated = state.event_engine.update_config(merged)
        payload = {
            **updated.model_dump(),
            "subscribers": state.broadcaster.subscriber_count,
        }
        await state.broadcaster.broadcast({"event": "config_updated", "config": updated.model_dump()})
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
            snap = state.activate_profile(req.id)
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
        """Foreground app report from `pc_controller --auto-profile`.

        Matches the first profile whose auto rules hit the process / window title and
        switches to it, which is what makes "切回 PPT 自动恢复翻页" work.
        """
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
        if req.auto and matched and matched != state.profiles.active_id:
            snap = state.activate_profile(matched)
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
        """Continuous ~26 FPS dual-hand state stream for the floating circular orb overlay."""
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
        await state.overlay_broadcaster.connect(websocket)
        try:
            await websocket.send_json(state.overlay_hub.snapshot())
            while True:
                msg = await websocket.receive_json()
                act = msg.get("action")
                if act == "ping":
                    await websocket.send_json({"event": "pong"})
                elif act == "toggle_control":
                    cur = state.event_engine.config.model_copy()
                    state.user_enabled = not cur.enabled
                    cur.enabled = state.user_enabled and bool(state.profiles.active.control.get("enabled", True))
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
        """Public event stream API for decoupled OS controllers (e.g. Windows pc_controller.py)."""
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
        """Abstracted semantic interaction action stream for HTML scenes & third-party apps."""
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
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
                if msg.get("action") == "ping":
                    await websocket.send_json({"event": "pong"})
        except WebSocketDisconnect:
            return
        finally:
            state.action_broadcaster.disconnect(websocket)

    @app.get("/api/custom-gestures")
    async def list_custom_gestures() -> dict[str, Any]:
        items = [state.serialize_custom_gesture(e) for e in state.registry.list_all()]
        builtin_in_model = [lbl for lbl in state.recognizer.labels if lbl in BUILTIN_GESTURE_IDS]
        return {
            "gestures": items,
            "builtin_labels": builtin_in_model,
            "active_labels": state.recognizer.active_labels,
            "pc_action_presets": PC_ACTION_PRESETS,
            "semantic_action_presets": SEMANTIC_ACTION_PRESETS,
        }

    @app.post("/api/custom-gestures")
    async def create_custom_gesture(req: CreateCustomGestureRequest) -> dict[str, Any]:
        try:
            entry = state.registry.create(
                name=req.name,
                kind=req.kind,
                threshold=req.threshold,
                enabled=req.enabled,
                mirror_hands=req.mirror_hands,
                semantic_action=req.semantic_action,
                pc_action=req.pc_action,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.sync_custom_gestures()
        return {
            "created": True,
            "gesture": state.serialize_custom_gesture(entry),
            "active_labels": state.recognizer.active_labels,
        }

    @app.patch("/api/custom-gestures/{gesture_id}")
    async def update_custom_gesture(
        gesture_id: str,
        req: UpdateCustomGestureRequest,
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if req.name is not None:
            updates["name"] = req.name
        if req.kind is not None:
            updates["kind"] = req.kind
        if req.threshold is not None:
            updates["threshold"] = req.threshold
        if req.enabled is not None:
            updates["enabled"] = req.enabled
        if req.mirror_hands is not None:
            updates["mirror_hands"] = req.mirror_hands
        if req.clear_semantic_action:
            updates["semantic_action"] = None
        elif req.semantic_action is not None:
            updates["semantic_action"] = req.semantic_action
        if req.clear_pc_action:
            updates["pc_action"] = None
        elif req.pc_action is not None:
            updates["pc_action"] = req.pc_action
        try:
            entry = state.registry.update(gesture_id, **updates)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.sync_custom_gestures()
        return {
            "updated": True,
            "gesture": state.serialize_custom_gesture(entry),
            "active_labels": state.recognizer.active_labels,
        }

    @app.post("/api/custom-gestures/{gesture_id}/samples")
    async def add_custom_gesture_sample(
        gesture_id: str,
        req: CustomSampleRequest,
    ) -> dict[str, Any]:
        entry = state.registry.get(gesture_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"自定义手势 '{gesture_id}' 不存在。")
        try:
            if req.num_slices > 1:
                added_slices, count = state.store.add_multi_angle_clips(
                    gesture_id,
                    req.frames,
                    num_slices=req.num_slices,
                )
            else:
                count = state.store.add_clip(gesture_id, req.frames)
                added_slices = 1
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await asyncio.to_thread(state.sync_custom_gestures)
        return {
            "gesture_id": gesture_id,
            "added_slices": added_slices,
            "count": count,
            "gesture": state.serialize_custom_gesture(entry),
            "active_labels": state.recognizer.active_labels,
        }

    @app.delete("/api/custom-gestures/{gesture_id}")
    async def delete_custom_gesture(gesture_id: str) -> dict[str, Any]:
        if gesture_id in BUILTIN_GESTURE_IDS:
            raise HTTPException(status_code=400, detail="内置手势不可删除。")
        removed = state.registry.delete(gesture_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"自定义手势 '{gesture_id}' 不存在。")
        state.store.delete_label(gesture_id)
        await asyncio.to_thread(state.sync_custom_gestures)
        return {
            "deleted": True,
            "gesture_id": gesture_id,
            "active_labels": state.recognizer.active_labels,
        }

    @app.post("/api/custom-gestures/finetune")
    async def finetune_custom_gestures(req: FinetuneCustomRequest) -> dict[str, Any]:
        """Warm-start incremental fusion fine-tuning preserving all built-in gestures."""
        with state.train_lock:
            if state.train_progress.get("running"):
                raise HTTPException(status_code=409, detail="当前已有训练任务正在进行，请稍候。")
            use_shape = (
                state.cfg.model.use_shape_branch
                if req.use_shape_branch is None
                else bool(req.use_shape_branch)
            )
            state.train_progress.update(
                {
                    "running": True,
                    "stage": "preparing",
                    "progress": 0.02,
                    "epoch": 0,
                    "total_epochs": req.epochs,
                    "train_loss": None,
                    "train_acc": None,
                    "use_shape_branch": use_shape,
                    "message": "正在初始化增量融合训练（保留全部内置手势）...",
                    "error": None,
                }
            )

        counts = state.store.counts()
        # Preserve all built-in labels that have clips + all enabled custom gestures that have clips
        builtin_labels = [lbl for lbl in state.recognizer.labels if lbl in BUILTIN_GESTURE_IDS and counts.get(lbl, 0) > 0]
        # Also include any built-in preset that exists in store even if not in current head
        for lbl in BUILTIN_GESTURE_IDS:
            if counts.get(lbl, 0) > 0 and lbl not in builtin_labels:
                builtin_labels.append(lbl)
        custom_labels = [
            e.id for e in state.registry.list_all() if e.enabled and counts.get(e.id, 0) > 0
        ]
        if not custom_labels:
            state.set_train_progress(
                running=False,
                stage="error",
                message="请至少先为一个自定义手势录制样本后再进行融合训练。",
                error="no_custom_samples",
            )
            raise HTTPException(
                status_code=400,
                detail="请至少先为一个自定义手势录制样本后再进行融合训练。",
            )

        include_labels = sorted(set(builtin_labels) | set(custom_labels))
        train_model_cfg = state.cfg.model.model_copy(update={"use_shape_branch": use_shape})
        try:
            with state.infer_lock:
                base_model = state.recognizer.model
                base_labels = list(state.recognizer.labels)
            model, labels, train_acc = await asyncio.to_thread(
                state.store.train_incremental,
                base_model=base_model,
                base_labels=base_labels,
                include_labels=include_labels,
                base_model_cfg=train_model_cfg,
                data_cfg=state.cfg.data,
                spec=state.spec,
                device=state.train_device,
                epochs=req.epochs,
                on_progress=lambda payload: state.set_train_progress(**payload),
                mirror_label_names=state.registry.mirror_label_names(),
            )

            state.set_train_progress(
                stage="compiling",
                progress=0.95,
                message="正在编译加速引擎、保留内置手势并热加载...",
            )
            preprocessor = SkeletonPreprocessor(
                spec=state.spec,
                use_bone_fusion=state.cfg.data.use_bone_fusion,
                scale_floor=state.cfg.data.norm_scale_floor,
                use_velocity=state.cfg.data.use_velocity,
            )
            new_recognizer = GestureRecognizer(
                model=model,
                preprocessor=preprocessor,
                labels=labels,
                device=state.device,
            )
            await asyncio.to_thread(new_recognizer.compile_for_inference, state.cfg.data.seq_len)
            await asyncio.to_thread(new_recognizer.save_checkpoint, state.checkpoint_path, state.cfg.data)
            with state.infer_lock:
                state.recognizer = new_recognizer
            await asyncio.to_thread(state.sync_custom_gestures)
        except ValueError as exc:
            state.set_train_progress(
                running=False,
                stage="error",
                message=f"融合训练失败: {exc}",
                error=str(exc),
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Incremental finetune failed")
            state.set_train_progress(
                running=False,
                stage="error",
                message=f"融合训练异常: {type(exc).__name__}: {exc}",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

        state.set_train_progress(
            running=False,
            stage="done",
            progress=1.0,
            epoch=req.epochs,
            total_epochs=req.epochs,
            train_acc=round(train_acc, 4),
            use_shape_branch=use_shape,
            message=(
                f"增量融合训练完成！（共 {len(labels)} 类，含 {len(builtin_labels)} 类内置 + "
                f"{len(custom_labels)} 类自定义 · 准确率 {train_acc * 100:.1f}%）"
            ),
            error=None,
        )
        return {
            "labels": labels,
            "builtin_count": len(builtin_labels),
            "custom_count": len(custom_labels),
            "train_acc": round(train_acc, 4),
            "params_m": round(model.count_parameters() / 1e6, 3),
            "use_shape_branch": use_shape,
            "gestures": [state.serialize_custom_gesture(e) for e in state.registry.list_all()],
        }

    @app.post("/api/samples")
    async def add_sample(req: RecordSampleRequest) -> dict[str, Any]:
        try:
            if req.num_slices > 1:
                added_slices, count = state.store.add_multi_angle_clips(
                    req.label,
                    req.frames,
                    num_slices=req.num_slices,
                )
            else:
                count = state.store.add_clip(req.label, req.frames)
                added_slices = 1
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "label": req.label,
            "added_slices": added_slices,
            "count": count,
            "recorded_counts": state.store.counts(),
        }

    @app.delete("/api/samples")
    async def clear_samples() -> dict[str, Any]:
        state.store.clear()
        return {"recorded_counts": {}}

    @app.delete("/api/samples/{label}")
    async def delete_label_samples(label: str) -> dict[str, Any]:
        state.store.delete_label(label)
        return {"deleted": label, "recorded_counts": state.store.counts()}

    @app.get("/api/train/progress")
    async def train_progress() -> dict[str, Any]:
        return state.get_train_progress()

    @app.post("/api/train")
    async def train_custom(req: TrainRequest) -> dict[str, Any]:
        with state.train_lock:
            if state.train_progress.get("running"):
                raise HTTPException(status_code=409, detail="当前已有训练任务正在进行，请稍候。")
            use_shape = (
                state.cfg.model.use_shape_branch
                if req.use_shape_branch is None
                else bool(req.use_shape_branch)
            )
            state.train_progress.update(
                {
                    "running": True,
                    "stage": "preparing",
                    "progress": 0.02,
                    "epoch": 0,
                    "total_epochs": req.epochs,
                    "train_loss": None,
                    "train_acc": None,
                    "use_shape_branch": use_shape,
                    "message": "正在初始化训练任务...",
                    "error": None,
                }
            )

        train_model_cfg = state.cfg.model.model_copy(update={"use_shape_branch": use_shape})
        try:
            # Drain any in-flight inference call before training starts (prevents MPS Metal thread contention)
            with state.infer_lock:
                pass
            model, labels, train_acc = await asyncio.to_thread(
                state.store.train_model,
                base_model_cfg=train_model_cfg,
                data_cfg=state.cfg.data,
                spec=state.spec,
                device=state.train_device,
                epochs=req.epochs,
                on_progress=lambda payload: state.set_train_progress(**payload),
            )

            state.set_train_progress(
                stage="compiling",
                progress=0.95,
                message="正在编译 TorchScript 加速引擎并保存权重...",
            )
            preprocessor = SkeletonPreprocessor(
                spec=state.spec,
                use_bone_fusion=state.cfg.data.use_bone_fusion,
                scale_floor=state.cfg.data.norm_scale_floor,
                use_velocity=state.cfg.data.use_velocity,
            )
            new_recognizer = GestureRecognizer(
                model=model,
                preprocessor=preprocessor,
                labels=labels,
                device=state.device,
            )
            await asyncio.to_thread(new_recognizer.compile_for_inference, state.cfg.data.seq_len)
            await asyncio.to_thread(new_recognizer.save_checkpoint, state.checkpoint_path, state.cfg.data)
            with state.infer_lock:
                state.recognizer = new_recognizer
            await asyncio.to_thread(state.sync_custom_gestures)
        except ValueError as exc:
            state.set_train_progress(
                running=False,
                stage="error",
                message=f"训练失败: {exc}",
                error=str(exc),
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Online training failed")
            state.set_train_progress(
                running=False,
                stage="error",
                message=f"训练异常: {type(exc).__name__}: {exc}",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise HTTPException(
                status_code=500,
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc

        state.set_train_progress(
            running=False,
            stage="done",
            progress=1.0,
            epoch=req.epochs,
            total_epochs=req.epochs,
            train_acc=round(train_acc, 4),
            use_shape_branch=use_shape,
            message=f"训练完成并已热加载！（训练集准确率 {train_acc * 100:.1f}%）",
            error=None,
        )
        return {
            "labels": labels,
            "train_acc": round(train_acc, 4),
            "params_m": round(model.count_parameters() / 1e6, 3),
            "use_shape_branch": use_shape,
        }

    def _run_predict_batch(
        seqs_by_key: dict[str, torch.Tensor], frame_time: float | None = None
    ) -> dict[str, Any]:
        with state.infer_lock:
            if frame_time is not None:
                return state.recognizer.predict_batch(seqs_by_key, frame_time=frame_time)
            return state.recognizer.predict_batch(seqs_by_key)

    @app.websocket("/ws/predict")
    async def ws_predict(websocket: WebSocket) -> None:
        # This endpoint accepts client-supplied landmarks and drives the semantic
        # action pipeline, so a cross-site page could inject fake gestures.
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
        await prediction_session(websocket, replay=False)

    @app.websocket("/ws/replay")
    async def ws_replay(websocket: WebSocket) -> None:
        # Same threat as /ws/predict: a cross-site page could feed a forged video
        # timeline and read back which gestures it produces.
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
            # Simulate control even if the live switch is off. Never publish replay events.
            engine = GestureEventEngine(engine.config.model_copy(update={"enabled": True}))
            await websocket.send_json({"control": engine.config.model_dump()})
        conn_id = id(websocket)
        hands = ("Left", "Right")
        bufs: dict[str, SlidingWindowBuffer] = {
            hand: SlidingWindowBuffer(
                seq_len=state.cfg.data.seq_len,
                num_joints=state.spec.num_joints,
            )
            for hand in hands
        }

        def hand_key(hand: str) -> str:
            return f"{conn_id}:{hand}"

        was_two_hand_zoom = False

        def reset_hand(hand: str | None) -> None:
            nonlocal was_two_hand_zoom
            targets = hands if hand is None else (hand,)
            was_two_hand_zoom = False
            with state.infer_lock:
                for name in targets:
                    if name in bufs:
                        bufs[name].clear()
                        state.recognizer.reset_smoothing(hand_key(name))
                    if hand is not None:
                        # Per-hand reset; must hit this session's engine so a replay
                        # session never disturbs live control state.
                        engine.reset(name)
                if hand is None:
                    # Full reset also clears trigger times and the two-hand exit
                    # holdoff, which per-hand reset() intentionally leaves alone.
                    engine.reset(None)

        def serialize_pred(
            hand: str,
            pred: Any,
            triggered_event: dict[str, Any] | None = None,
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
            if triggered_event is not None:
                out["triggered_event"] = triggered_event
            return out

        try:
            while True:
                msg = await websocket.receive_json()
                if replay:
                    try:
                        frame = ReplayFrame.model_validate(msg)
                    except ValidationError:
                        await websocket.send_json({"error": "视频时间或手部关键点格式错误"})
                        continue
                    if frame.ms <= last_ms:
                        await websocket.send_json({"error": "视频时间必须严格递增"})
                        continue
                    last_ms = frame.ms
                    # Leave room before frame zero for cooldowns initialized to zero.
                    frame_time = 60.0 + last_ms / 1000
                    for name in frame.reset:
                        reset_hand(name)
                    if not frame.hands:
                        await websocket.send_json({"events": []})
                        continue
                    # Only the batch protocol may reach the shared prediction path.
                    msg = {"hands": frame.hands}
                action = msg.get("action")
                if action == "reset":
                    reset_hand(msg.get("hand"))
                    snap = state.overlay_hub.reset(msg.get("hand"))
                    await state.overlay_broadcaster.broadcast(snap)
                    await websocket.send_json({"status": "reset", "hand": msg.get("hand")})
                    continue

                if action == "hands_idle":
                    snap = state.overlay_hub.reset(msg.get("hand"))
                    await state.overlay_broadcaster.broadcast(snap)
                    await websocket.send_json({"status": "hands_idle", "hand": msg.get("hand")})
                    continue

                # Avoid concurrent PyTorch MPS/Metal thread contention while online training is running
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
                if isinstance(hands_payload, dict) and hands_payload:
                    seqs_by_key: dict[str, torch.Tensor] = {}
                    key_to_hand: dict[str, str] = {}
                    landmarks_by_hand: dict[str, list[list[float]]] = {}
                    try:
                        # Process Left before Right so optional Left-hand safety lock sees fresh Left state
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
                            key_to_hand[k] = hand
                            landmarks_by_hand[hand] = lms
                    except ValueError as exc:
                        await websocket.send_json({"error": str(exc)})
                        continue

                    if not seqs_by_key:
                        continue

                    t_infer = time.perf_counter()
                    preds = await asyncio.to_thread(_run_predict_batch, seqs_by_key, frame_time)
                    if not replay:
                        state.latency.record("infer", (time.perf_counter() - t_infer) * 1000.0)
                    results: dict[str, Any] = {}
                    fired_events: list[dict[str, Any]] = []
                    t_decision = time.perf_counter()

                    # Plan A: Two-hand continuous step zoom (overrides single-hand swipes while active)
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
                        # Trim residual zoom spread/pinch motion from buffers so releasing one hand
                        # never fires an accidental single-hand left/right swipe.
                        for h_name in hands:
                            bufs[h_name].truncate(keep_last=3)
                            with state.infer_lock:
                                state.recognizer.reset_smoothing(hand_key(h_name))
                    was_two_hand_zoom = suppress_single

                    if zoom_evt is not None:
                        fired_events.append(zoom_evt)

                    for k, pred in preds.items():
                        hand = key_to_hand[k]
                        evt = None if suppress_single else engine.process(hand, pred, now=frame_time)
                        if evt is not None:
                            fired_events.append(evt)
                        if not replay:
                            results[hand] = serialize_pred(hand, pred, triggered_event=evt)
                        if evt is not None and evt.get("is_dynamic"):
                            # Clear old gesture tail so consecutive actions start from a clean 3-frame anchor
                            bufs[hand].truncate(keep_last=3)
                            with state.infer_lock:
                                state.recognizer.reset_smoothing(k, keep_swipe_guard=True)

                    if replay:
                        await websocket.send_json({
                            "events": [
                                {"gesture": e["gesture"], "hand": e["hand"], "ms": last_ms}
                                for e in fired_events
                            ]
                        })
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

                # Backwards-compatible single-hand protocol: {"landmarks": [[...]], "hand": "Right"}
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
                    preds = await asyncio.to_thread(_run_predict_batch, {k: bufs[hand].get_sequence()})
                except ValueError as exc:
                    await websocket.send_json({"error": str(exc), "hand": hand})
                    continue

                evt = state.event_engine.process(hand, preds[k])
                if evt is not None:
                    await state.emit_gesture(evt, capture_ts)
                payload = serialize_pred(hand, preds[k], triggered_event=evt)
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
                        state.recognizer.reset_smoothing(k, keep_swipe_guard=True)
                await websocket.send_json(payload)
        except WebSocketDisconnect:
            return
        finally:
            reset_hand(None)
            if not replay:
                snap = state.overlay_hub.reset(None)
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(state.overlay_broadcaster.broadcast(snap))
                except RuntimeError:
                    logger.debug("Event loop closed before overlay reset broadcast")

    @app.websocket("/ws/pointer")
    async def ws_pointer(websocket: WebSocket) -> None:
        """Continuous pointer/pinch stream (smoothed) for air-drag, laser pointer, 3D rotate."""
        if not _ws_origin_allowed(websocket):
            await websocket.close(code=1008, reason="cross-origin WebSocket rejected")
            return
        await websocket.accept()
        source = uuid4().hex
        prefix = source + ":"
        tracked: set[str] = set()

        async def publish(frames: list[dict[str, Any]], *, echo: bool = False) -> None:
            if not frames:
                return
            payload = {
                "type": "pointer_batch", "source": source, "frames": frames,
                "ts": round(time.time(), 3),
            }
            if echo:
                await websocket.send_json(payload)
            # Fan-out runs inside the producer's receive loop, so an unbounded send lets a
            # single back-pressured subscriber (multi-screen / multi-tab, a backgrounded
            # tab, a half-open link) stall frame production for *every* other client.
            # Each send is therefore bounded by POINTER_FANOUT_SEND_TIMEOUT_S.
            # On timeout we **drop this frame for that subscriber and disconnect it**:
            # the in-flight send is cancelled, the subscriber is removed from
            # `state.pointer_subs` so later frames skip it entirely, and its socket is
            # closed best-effort so the client reconnects and resubscribes instead of
            # silently missing an unbounded tail of frames. The producer loop continues.
            for sub in state.pointer_subs.copy():
                if sub is websocket:
                    continue
                try:
                    await asyncio.wait_for(
                        sub.send_json(payload), timeout=POINTER_FANOUT_SEND_TIMEOUT_S
                    )
                except (TimeoutError, asyncio.TimeoutError):
                    state.pointer_subs.discard(sub)
                    try:
                        await asyncio.wait_for(sub.close(code=1013), timeout=1.0)
                    except Exception:  # noqa: BLE001 - best effort, never stall the producer
                        pass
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
                    # Read-only client: never sends landmarks, only consumes frames
                    state.pointer_subs.add(websocket)
                    await websocket.send_json({"status": "subscribed"})
                    continue
                if action == "reset":
                    hand = msg.get("hand")
                    removed = [hand] if hand in ("Left", "Right") else sorted(tracked)
                    await publish([lost(side) for side in removed])
                    await websocket.send_json({"status": "reset", "hand": hand})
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
                        not lms or not state.profiles.active.semantic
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
                        # `t` is client-controlled and JSON allows the bare tokens NaN /
                        # Infinity; `PointerTracker` sanitises it again, but reject it here
                        # too so a non-finite value never enters the pipeline at all.
                        capture_ts=(
                            float(capture_ts)
                            if isinstance(capture_ts, (int, float)) and math.isfinite(capture_ts)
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

    return app
