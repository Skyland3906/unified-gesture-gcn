"""Static lab HTML routes, uploaded-case sandbox serving, and semantic action REST routes."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response

from gesture_gcn.inference.actions import build_action_event, get_actions_schema
from gesture_gcn.web.case_store import build_ai_prompt_template
from gesture_gcn.web.schemas import (
    ImportCasesBundleRequest,
    TriggerActionRequest,
    UpdateCaseRequest,
    UploadCaseRequest,
)
from gesture_gcn.web.security import STATIC_DIR, UPLOADED_CASE_CSP
from gesture_gcn.web.state import AppState


def register_page_and_case_routes(app: FastAPI, state: AppState) -> None:
    """Mount Studio HTML pages, teaching-case store REST endpoints, and semantic action APIs."""

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/replay")
    async def replay_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "replay.html", headers={"Cache-Control": "no-store"})

    @app.get("/science")
    async def science_lab() -> FileResponse:
        return FileResponse(STATIC_DIR / "science_lab.html", headers={"Cache-Control": "no-store"})

    @app.get("/microscope")
    async def microscope_lab() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "microscope_lab.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/optics")
    async def optics_lab() -> FileResponse:
        return FileResponse(STATIC_DIR / "optics_lab.html", headers={"Cache-Control": "no-store"})

    @app.get("/pendulum")
    async def pendulum_lab() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "pendulum_lab.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/lens")
    async def lens_lab() -> FileResponse:
        return FileResponse(STATIC_DIR / "lens_lab.html", headers={"Cache-Control": "no-store"})

    @app.get("/circuit")
    async def circuit_lab() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "circuit_lab.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/cases")
    @app.get("/hub")
    async def cases_hub() -> FileResponse:
        return FileResponse(STATIC_DIR / "cases_hub.html", headers={"Cache-Control": "no-store"})

    @app.get("/cases/export.zip")
    @app.get("/api/cases/export.zip")
    async def export_cases_bundle() -> Response:
        data = state.case_store.export_bundle_zip()
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="science_cases_bundle.zip"'},
        )

    @app.post("/api/cases/import")
    async def import_cases_bundle(req: ImportCasesBundleRequest) -> dict[str, Any]:
        try:
            imported = state.case_store.import_bundle_zip(req.zip_base64)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"imported": len(imported), "cases": imported}

    @app.patch("/api/cases/{case_id}")
    async def update_uploaded_case(case_id: str, req: UpdateCaseRequest) -> dict[str, Any]:
        if case_id.startswith("builtin-"):
            raise HTTPException(status_code=400, detail="官方标杆案例不可修改")
        updates = {
            k: v for k, v in req.model_dump().items() if v is not None and v != ""
        }
        try:
            updated = state.case_store.update_case(case_id, updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail="未找到可修改的上传案例")
        return {"updated": True, "case": updated}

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
        return {"total": len(cases), "cases": cases}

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
        return {"uploaded": True, "case": record}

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
        if not state.event_engine.config.enabled or not state.allows_semantic(
            action_evt["action"]
        ):
            raise HTTPException(status_code=403, detail="当前场景已禁用该动作")
        await state.action_broadcaster.broadcast(action_evt)
        return {
            "dispatched": True,
            "subscribers": state.action_broadcaster.subscriber_count,
            "event": action_evt,
        }
