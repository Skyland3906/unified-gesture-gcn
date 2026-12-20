"""FastAPI + WebSocket backend composition root for UnifiedGestureGCN Live Studio."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from gesture_gcn.config import ExperimentConfig
from gesture_gcn.web.routes_pages_cases import register_page_and_case_routes
from gesture_gcn.web.routes_realtime import register_realtime_routes
from gesture_gcn.web.routes_training import register_custom_and_training_routes
from gesture_gcn.web.schemas import (
    CreateCustomGestureRequest,
    CustomSampleRequest,
    FinetuneCustomRequest,
    HandPoints,
    HandSide,
    ImportCasesBundleRequest,
    LatencyMs,
    LatencySampleRequest,
    ProfileActivateRequest,
    ProfileContextRequest,
    RecordSampleRequest,
    ReplayFrame,
    RestoreCheckpointRequest,
    TrainRequest,
    TriggerActionRequest,
    UpdateCaseRequest,
    UpdateCustomGestureRequest,
    UploadCaseRequest,
)
from gesture_gcn.web.security import (
    POINTER_FANOUT_SEND_TIMEOUT_S,
    STATIC_DIR,
    UPLOADED_CASE_CSP,
    _ws_origin_allowed,
    verify_http_request_access,
)
from gesture_gcn.web.state import AppState

# Ensure ES module (.mjs) and WebAssembly (.wasm) serve with proper MIME types on all platforms
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

# Backwards-compatible alias for tests or callers referencing `_AppState`
_AppState = AppState

__all__ = [
    "POINTER_FANOUT_SEND_TIMEOUT_S",
    "STATIC_DIR",
    "UPLOADED_CASE_CSP",
    "AppState",
    "CreateCustomGestureRequest",
    "CustomSampleRequest",
    "FinetuneCustomRequest",
    "HandPoints",
    "HandSide",
    "ImportCasesBundleRequest",
    "LatencyMs",
    "LatencySampleRequest",
    "ProfileActivateRequest",
    "ProfileContextRequest",
    "RecordSampleRequest",
    "ReplayFrame",
    "RestoreCheckpointRequest",
    "TrainRequest",
    "TriggerActionRequest",
    "UpdateCaseRequest",
    "UpdateCustomGestureRequest",
    "UploadCaseRequest",
    "_AppState",
    "_ws_origin_allowed",
    "create_app",
]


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

    state = AppState(
        cfg=cfg,
        checkpoint_path=ckpt,
        custom_store_path=store,
        project_root=project_root,
        cases_dir=cases_dir,
        custom_registry_path=custom_registry_path,
    )
    app = FastAPI(title="Unified Gesture GCN Live Studio", version="0.1.0")

    @app.middleware("http")
    async def _access_guard_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        try:
            verify_http_request_access(request)
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        return await call_next(request)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    register_page_and_case_routes(app, state)
    register_realtime_routes(app, state)
    register_custom_and_training_routes(app, state)
    return app
