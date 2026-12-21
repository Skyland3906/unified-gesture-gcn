"""Runtime application state holding recognizer, event engine, profiles, hubs, and stores."""

from __future__ import annotations

import asyncio
import copy
import logging
import shutil
import threading
from pathlib import Path
from typing import Any

import torch

from gesture_gcn.config import ExperimentConfig
from gesture_gcn.data.skeleton import get_skeleton_spec
from gesture_gcn.data.synthetic import GESTURE_LABELS, build_synthetic_dataloaders
from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.engine.trainer import Trainer, median_forward_ms, resolve_device
from gesture_gcn.inference.actions import translate_gesture_event
from gesture_gcn.inference.custom_registry import CustomGestureEntry, CustomGestureRegistry
from gesture_gcn.inference.events import (
    DEFAULT_RESPONSIVE_CONFIG,
    EventBroadcaster,
    GestureEventEngine,
    action_for_gesture,
)
from gesture_gcn.inference.latency import LatencyMonitor
from gesture_gcn.inference.pointer import PointerStreamHub
from gesture_gcn.inference.profiles import ProfileManager
from gesture_gcn.inference.recognizer import CustomPrototype, GestureRecognizer
from gesture_gcn.inference.recorder import CustomGestureStore
from gesture_gcn.models.network import UnifiedGestureGCN
from gesture_gcn.overlay import OverlayProcessManager, OverlayStateHub
from gesture_gcn.web.case_store import TeachingCaseStore

logger = logging.getLogger(__name__)


class AppState:
    """Shared runtime state owned by a FastAPI application instance."""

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
        # Keep the reported device in sync with the recognizer that actually serves inference.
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
            "val_loss": None,
            "val_acc": None,
            "use_shape_branch": self.recognizer.model.shape_branch is not None,
            "message": "就绪",
            "error": None,
        }
        self.active_predict_conns: set[int] = set()
        self.event_engine = GestureEventEngine(
            DEFAULT_RESPONSIVE_CONFIG.model_copy(update={"dual_conflict_static_dwell_sec": 0.45})
        )
        self.latency = LatencyMonitor()
        self.pointer_hub = PointerStreamHub()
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
        self.action_client_states: dict[int, dict[str, Any]] = {}
        self._auto_guarded_from: str | None = None
        self._manual_profile_override = False
        self.overlay_hub = OverlayStateHub(
            control_enabled=self.event_engine.config.enabled,
            pc_control_path=project_root / "configs" / "pc_control.yaml",
        )
        self.overlay_broadcaster = EventBroadcaster(send_timeout_s=0.15)
        self.overlay_manager = OverlayProcessManager(project_root)
        self.case_store = TeachingCaseStore(cases_dir or (project_root / "data" / "cases"))
        self.sync_custom_gestures()
        self.user_enabled = True
        self.sync_profile_control()

    def load_profiles(self, path: Path) -> ProfileManager:
        if path.exists():
            try:
                return ProfileManager.from_file(path)
            except (OSError, ValueError, KeyError, TypeError) as exc:  # pragma: no cover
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
        """Filter each channel by the action actually bound to it and fan out concurrently."""
        enriched = self.enrich_gesture_event(event)
        if frame_ts is not None:
            enriched = {**enriched, "frame_ts_ms": frame_ts}
        pc_action = (enriched.get("pc_action") or {}).get("action")
        pc_action = pc_action or action_for_gesture(enriched["gesture"])
        tasks = []
        if self.profiles.active.system_control and self.profiles.allows_action(pc_action):
            tasks.append(self.broadcaster.broadcast(enriched))
        semantic = translate_gesture_event(
            enriched,
            extra_map=self.registry.semantic_action_map(),
            zh_names=self.registry.zh_name_map(),
        )
        if semantic is not None and self.allows_semantic(semantic["action"]):
            tasks.append(self.action_broadcaster.broadcast(semantic))
        if len(tasks) == 1:
            await tasks[0]
        elif len(tasks) > 1:
            await asyncio.gather(*tasks)

    def has_active_science_client(self) -> bool:
        """Return True if any connected teaching-case tab is currently visible and focused."""
        return any(bool(info.get("active")) for info in self.action_client_states.values())

    def _science_guard_engaged(self) -> bool:
        """Whether connected teaching-case tabs should currently mute system PC control."""
        if not self.action_client_states:
            return False
        if self.has_active_science_client():
            return True
        # Split-screen support: when a case tab is still visible while the user clicks Web Studio
        # (no PPT/Keynote foreground), keep system keys muted; yield immediately once PPT is active.
        if any(bool(info.get("visible")) for info in self.action_client_states.values()):
            ctx = self.profile_context
            if float(ctx.get("updated_at") or 0.0) > 0.0:
                return ctx.get("matched") != "ppt"
        return False

    def sync_science_guard(self) -> dict[str, Any] | None:
        """Automatically switch into/out of 'science' profile while teaching cases are in use.

        Returns a profile snapshot when the active profile changes so callers can broadcast it.
        """
        if self.profiles.get("science") is None:
            return None
        engaged = self._science_guard_engaged()
        if engaged:
            if (
                not self._manual_profile_override
                and self.profiles.active_id not in ("science", "idle")
            ):
                self._auto_guarded_from = self.profiles.active_id
                return self.activate_profile("science", manual=False)
            return None

        if not self.has_active_science_client():
            self._manual_profile_override = False
        if self._auto_guarded_from is not None:
            restore_id = self._auto_guarded_from
            self._auto_guarded_from = None
            if self.profiles.active_id == "science" and self.profiles.get(restore_id) is not None:
                return self.activate_profile(restore_id, manual=False)
        return None

    def update_action_client_state(
        self,
        conn_id: int,
        *,
        active: bool,
        visible: bool,
        page: str = "",
    ) -> dict[str, Any] | None:
        self.action_client_states[conn_id] = {
            "active": bool(active),
            "visible": bool(visible),
            "page": str(page)[:160],
        }
        return self.sync_science_guard()

    def remove_action_client(self, conn_id: int) -> dict[str, Any] | None:
        if self.action_client_states.pop(conn_id, None) is None:
            return None
        return self.sync_science_guard()

    def activate_profile(self, profile_id: str, *, manual: bool = False) -> dict[str, Any]:
        previous = self.profiles.active_id
        self.profiles.activate(profile_id)
        if manual:
            self._auto_guarded_from = None
            self._manual_profile_override = self.has_active_science_client()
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

    @property
    def backup_checkpoint_path(self) -> Path:
        return self.checkpoint_path.with_suffix(".bak.pt")

    @property
    def factory_checkpoint_path(self) -> Path:
        return self.checkpoint_path.with_suffix(".factory.pt")

    def checkpoint_backups_info(self) -> dict[str, bool]:
        return {
            "has_previous_backup": self.backup_checkpoint_path.is_file(),
            "has_factory_backup": self.factory_checkpoint_path.is_file(),
        }

    def backup_current_checkpoint(self) -> None:
        """Preserve factory checkpoint (first overwrite) and previous checkpoint (.bak.pt)."""
        if not self.checkpoint_path.is_file():
            return
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.factory_checkpoint_path.is_file():
            shutil.copy2(self.checkpoint_path, self.factory_checkpoint_path)
        shutil.copy2(self.checkpoint_path, self.backup_checkpoint_path)

    def restore_checkpoint(self, target: str = "previous") -> list[str]:
        """Restore recognizer weights from previous (.bak.pt) or factory (.factory.pt) backup."""
        src = (
            self.factory_checkpoint_path
            if target == "factory"
            else self.backup_checkpoint_path
        )
        if not src.is_file():
            raise FileNotFoundError(f"未找到可恢复的备份权重文件: {src.name}")
        tmp = self.checkpoint_path.with_suffix(".restore.tmp")
        shutil.copy2(src, tmp)
        tmp.replace(self.checkpoint_path)
        restored_rec, data_cfg = GestureRecognizer.from_checkpoint(
            self.checkpoint_path,
            self.device,
            pick_device_by_latency=self.cfg.device == "auto",
        )
        self.cfg.data = data_cfg
        with self.infer_lock:
            self.recognizer = restored_rec
            self.device = restored_rec.device
        self.sync_custom_gestures()
        return list(self.recognizer.labels)

    def set_train_progress(self, **updates: Any) -> None:
        with self.train_lock:
            self.train_progress.update(updates)

    def get_train_progress(self) -> dict[str, Any]:
        with self.train_lock:
            return dict(self.train_progress)

    def _load_or_bootstrap_recognizer(self) -> GestureRecognizer:
        if self.checkpoint_path.exists():
            recognizer, _ = GestureRecognizer.from_checkpoint(
                self.checkpoint_path,
                self.device,
                pick_device_by_latency=self.cfg.device == "auto",
            )
            return recognizer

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
