"""Custom gesture enrollment, sample recording, and live warm-start fine-tuning REST routes."""

from __future__ import annotations

import asyncio
import copy
import logging
from typing import Any

from fastapi import FastAPI, HTTPException

from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.inference.custom_registry import (
    BUILTIN_GESTURE_IDS,
    PC_ACTION_PRESETS,
    SEMANTIC_ACTION_PRESETS,
)
from gesture_gcn.inference.recognizer import GestureRecognizer
from gesture_gcn.inference.recorder import assess_clip_quality
from gesture_gcn.web.schemas import (
    CreateCustomGestureRequest,
    CustomSampleRequest,
    FinetuneCustomRequest,
    RecordSampleRequest,
    RestoreCheckpointRequest,
    TrainRequest,
    UpdateCustomGestureRequest,
)
from gesture_gcn.web.state import AppState

logger = logging.getLogger(__name__)


def register_custom_and_training_routes(app: FastAPI, state: AppState) -> None:
    """Mount custom-gesture CRUD, clip recording, and online training endpoints."""

    @app.get("/api/custom-gestures")
    async def list_custom_gestures() -> dict[str, Any]:
        items = [state.serialize_custom_gesture(e) for e in state.registry.list_all()]
        builtin_in_model = [
            lbl for lbl in state.recognizer.labels if lbl in BUILTIN_GESTURE_IDS
        ]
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
        quality = assess_clip_quality(
            req.frames,
            kind=entry.kind,
            mirror_hands=bool(entry.mirror_hands),
        )
        await asyncio.to_thread(state.sync_custom_gestures)
        return {
            "gesture_id": gesture_id,
            "added_slices": added_slices,
            "count": count,
            "quality": quality,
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
        # Preserve ALL built-in classes already in the active checkpoint even if local clips == 0.
        builtin_labels = [
            lbl for lbl in state.recognizer.labels if lbl in BUILTIN_GESTURE_IDS
        ]
        for lbl in BUILTIN_GESTURE_IDS:
            if counts.get(lbl, 0) > 0 and lbl not in builtin_labels:
                builtin_labels.append(lbl)
        if req.include_idle_negatives and "static_idle" not in builtin_labels:
            builtin_labels.append("static_idle")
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
                base_model = copy.deepcopy(state.recognizer.model)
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
                include_idle_negatives=req.include_idle_negatives,
            )

            state.set_train_progress(
                stage="compiling",
                progress=0.95,
                message="正在备份旧权重、编译加速引擎并热加载...",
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
            await asyncio.to_thread(state.backup_current_checkpoint)
            await asyncio.to_thread(
                new_recognizer.save_checkpoint, state.checkpoint_path, state.cfg.data
            )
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

        val_acc = float(getattr(model, "_last_val_acc", train_acc))
        state.set_train_progress(
            running=False,
            stage="done",
            progress=1.0,
            epoch=req.epochs,
            total_epochs=req.epochs,
            train_acc=round(train_acc, 4),
            val_acc=round(val_acc, 4),
            use_shape_branch=use_shape,
            message=(
                f"增量融合训练完成！（共 {len(labels)} 类，含 {len(builtin_labels)} 类内置 + "
                f"{len(custom_labels)} 类自定义 · 训练 {train_acc * 100:.1f}% · 验证 {val_acc * 100:.1f}%）"
            ),
            error=None,
        )
        return {
            "labels": labels,
            "builtin_count": len(builtin_labels),
            "custom_count": len(custom_labels),
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
            "params_m": round(model.count_parameters() / 1e6, 3),
            "use_shape_branch": use_shape,
            "backups": state.checkpoint_backups_info(),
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
        kind = "static" if req.label.startswith("static_") else (
            "dynamic" if req.label.startswith("dynamic_") else None
        )
        quality = assess_clip_quality(req.frames, kind=kind)
        return {
            "label": req.label,
            "added_slices": added_slices,
            "count": count,
            "quality": quality,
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
        return {**state.get_train_progress(), "backups": state.checkpoint_backups_info()}

    @app.post("/api/train/restore")
    async def restore_checkpoint(
        req: RestoreCheckpointRequest | None = None,
    ) -> dict[str, Any]:
        with state.train_lock:
            if state.train_progress.get("running"):
                raise HTTPException(status_code=409, detail="训练进行中，无法恢复权重。")
        target = "previous" if req is None else req.target
        try:
            restored_labels = await asyncio.to_thread(state.restore_checkpoint, target)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        state.set_train_progress(
            running=False,
            stage="restored",
            progress=1.0,
            message=f"已恢复{'出厂默认' if target == 'factory' else '上一版'}模型权重（共 {len(restored_labels)} 类）。",
            error=None,
        )
        return {
            "restored": True,
            "target": target,
            "labels": restored_labels,
            "active_labels": state.recognizer.active_labels,
            "backups": state.checkpoint_backups_info(),
        }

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
                include_idle_negatives=req.include_idle_negatives,
            )

            state.set_train_progress(
                stage="compiling",
                progress=0.95,
                message="正在备份旧权重、编译 TorchScript 加速引擎并保存权重...",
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
            await asyncio.to_thread(state.backup_current_checkpoint)
            await asyncio.to_thread(
                new_recognizer.save_checkpoint, state.checkpoint_path, state.cfg.data
            )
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

        val_acc = float(getattr(model, "_last_val_acc", train_acc))
        state.set_train_progress(
            running=False,
            stage="done",
            progress=1.0,
            epoch=req.epochs,
            total_epochs=req.epochs,
            train_acc=round(train_acc, 4),
            val_acc=round(val_acc, 4),
            use_shape_branch=use_shape,
            message=(
                f"训练完成并已热加载！（训练 {train_acc * 100:.1f}% · 验证 {val_acc * 100:.1f}%）"
            ),
            error=None,
        )
        return {
            "labels": labels,
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
            "params_m": round(model.count_parameters() / 1e6, 3),
            "use_shape_branch": use_shape,
            "backups": state.checkpoint_backups_info(),
        }
