"""Interactive real-hand gesture clip store & fast on-device UnifiedGestureGCN trainer."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from gesture_gcn.config import DataConfig, ModelConfig, TrainConfig
from gesture_gcn.data.skeleton import HandSkeletonSpec
from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.engine.trainer import EpochMetrics, Trainer
from gesture_gcn.models.network import UnifiedGestureGCN


def mirror_raw_sequence(seq: torch.Tensor) -> torch.Tensor:
    """Horizontally mirror a (3, T, N) normalized MediaPipe hand sequence (Left <-> Right)."""
    mirrored = seq.clone()
    mirrored[0] = 1.0 - mirrored[0]
    return mirrored


def assess_clip_quality(
    frames: list[list[list[float]]],
    *,
    kind: str | None = None,
    mirror_hands: bool = False,
) -> dict[str, Any]:
    """Evaluate recorded clip quality and warn on horizontal-mirror direction conflicts."""
    tensor = torch.as_tensor(frames, dtype=torch.float32)
    n_frames = int(tensor.shape[0]) if tensor.ndim == 3 else 0
    if tensor.ndim != 3 or n_frames < 2 or tensor.shape[2] < 2:
        return {
            "score": 0.2,
            "num_frames": n_frames,
            "palm_scale": 0.0,
            "motion_energy": 0.0,
            "horizontal_dominant": False,
            "warnings": ["样本格式异常或帧数不足"],
        }

    seq = tensor.permute(2, 0, 1).contiguous()  # (3, T, N)
    t_max = seq.max(dim=1).values
    t_min = seq.min(dim=1).values
    motion_energy = float((t_max - t_min).clamp(min=0.0).mean().item())
    palm_scale = 0.12
    if seq.shape[2] >= 10:
        palm_scale = float(torch.linalg.norm(seq[:2, :, 9] - seq[:2, :, 0], dim=0).median().item())

    dx = float((seq[0, -1, 0] - seq[0, 0, 0]).item())
    dy = float((seq[1, -1, 0] - seq[1, 0, 0]).item())
    horizontal_dominant = abs(dx) >= max(0.06, 1.35 * abs(dy))

    warnings: list[str] = []
    score = 1.0
    if n_frames < 8:
        warnings.append("录制帧数较少（< 8 帧），建议适当放慢并保持完整动作。")
        score -= 0.25
    if palm_scale < 0.035:
        warnings.append("手部画面占比较小，建议靠近摄像头或开启远距增强。")
        score -= 0.20
    if kind == "static" and motion_energy > 0.16:
        warnings.append("静态手势位移较大，建议保持掌心位置稳定慢转。")
        score -= 0.20
    if kind == "dynamic" and motion_energy < 0.035:
        warnings.append("动态手势运动幅度偏小，建议加大挥动距离。")
        score -= 0.25
    if mirror_hands and horizontal_dominant and kind in (None, "dynamic"):
        warnings.append(
            "检测到明显的水平方向运动且开启了左右手镜像：镜像会将左右相反方向混入同一类别，建议关闭左右镜像。"
        )
        score -= 0.15

    return {
        "score": round(max(0.1, min(1.0, score)), 2),
        "num_frames": n_frames,
        "palm_scale": round(palm_scale, 4),
        "motion_energy": round(motion_energy, 4),
        "horizontal_dominant": horizontal_dominant,
        "warnings": warnings,
    }


def synthesize_builtin_anchor_clips(
    label: str,
    seq_len: int,
    num_joints: int = 21,
    count: int = 4,
    seed: int = 1337,
) -> list[torch.Tensor]:
    """Synthesize clean (3, seq_len, N) anchor clips so built-in or idle classes never drop out."""
    gen = torch.Generator().manual_seed(seed + sum(ord(c) for c in label))
    starts = [1, 5, 9, 13, 17] if num_joints == 21 else [2, 6, 10, 14, 18]
    x_offs = [-0.09, -0.045, 0.0, 0.045, 0.085]
    idle_profiles = (
        [0.8, 1.75, 0.65, 0.65, 0.65],   # single-index pointing
        [1.8, 0.62, 0.62, 0.62, 0.62],   # thumbs-up
        [0.9, 1.65, 1.65, 1.65, 0.65],   # three fingers
        [1.1, 1.05, 1.05, 1.05, 1.05],   # relaxed half-curled hand
    )

    out: list[torch.Tensor] = []
    for k in range(max(1, count)):
        base_scale = 0.11 + 0.04 * float(torch.rand((), generator=gen).item())
        cx = 0.44 + 0.12 * float(torch.rand((), generator=gen).item())
        cy = 0.48 + 0.12 * float(torch.rand((), generator=gen).item())
        frames: list[list[list[float]]] = []
        for t in range(seq_len):
            frac = t / max(seq_len - 1, 1)
            ease = 0.5 - 0.5 * math.cos(math.pi * frac)
            wx, wy, sc = cx, cy, base_scale
            exts = [1.6, 1.7, 1.8, 1.7, 1.6]
            pinch_close = False

            if label == "static_fist":
                exts = [0.68, 0.62, 0.62, 0.62, 0.62]
            elif label == "static_ok_pinch":
                exts = [0.95, 0.95, 1.68, 1.66, 1.60]
                pinch_close = True
            elif label == "static_peace":
                exts = [0.75, 1.72, 1.75, 0.64, 0.64]
            elif label == "dynamic_swipe_right":
                wx = cx + (0.5 - ease) * 0.22
            elif label == "dynamic_swipe_left":
                wx = cx - (0.5 - ease) * 0.22
            elif label == "dynamic_swipe_up":
                wy = cy + (0.5 - ease) * 0.22
            elif label == "dynamic_swipe_down":
                wy = cy - (0.5 - ease) * 0.22
            elif label == "dynamic_push":
                sc = base_scale * (0.82 + 0.42 * ease)
                wy = cy - 0.05 * ease
            elif label == "dynamic_pull":
                sc = base_scale * (1.24 - 0.42 * ease)
                wy = cy + 0.05 * ease
            elif label == "dynamic_grab_close":
                curl_ext = 1.72 - 1.10 * ease
                exts = [max(0.68, curl_ext * 0.92), curl_ext, curl_ext, curl_ext, curl_ext]
            elif label == "static_idle":
                exts = list(idle_profiles[k % len(idle_profiles)])
                wx = cx + 0.015 * math.sin(frac * math.pi * 2.0)

            pts = [[wx, wy, 0.0] for _ in range(num_joints)]
            for f_idx, (st, x_off, ext) in enumerate(zip(starts, x_offs, exts)):
                for seg in range(4):
                    j = st + seg
                    if j >= num_joints:
                        continue
                    seg_f = (seg + 1) / 4.0
                    y_dist = sc if (seg == 0 and f_idx == 2) else (
                        sc * 0.85 if seg == 0 else sc * (0.55 + (ext - 0.55) * seg_f)
                    )
                    nz = (torch.randn(3, generator=gen) * 0.0018).tolist()
                    pts[j] = [
                        wx + (x_off / 0.12) * sc * (0.7 + 0.3 * seg_f) + nz[0],
                        wy - y_dist + nz[1],
                        0.008 * seg + nz[2],
                    ]
            if pinch_close and num_joints >= 9:
                mid_x = 0.5 * (pts[4][0] + pts[8][0])
                mid_y = 0.5 * (pts[4][1] + pts[8][1])
                pts[4] = [mid_x - 0.006, mid_y, pts[4][2]]
                pts[8] = [mid_x + 0.006, mid_y, pts[8][2]]
            frames.append(pts)
        out.append(torch.tensor(frames, dtype=torch.float32).permute(2, 0, 1).contiguous())
    return out


def _split_train_val_clips(
    clips: list[tuple[torch.Tensor, int]],
) -> tuple[list[tuple[torch.Tensor, int]], list[tuple[torch.Tensor, int]]]:
    """Split raw clips per class BEFORE augmentation so augmented copies never leak into val."""
    by_label: dict[int, list[torch.Tensor]] = {}
    for seq, lbl in clips:
        by_label.setdefault(lbl, []).append(seq)
    train_clips: list[tuple[torch.Tensor, int]] = []
    val_clips: list[tuple[torch.Tensor, int]] = []
    for lbl, seqs in by_label.items():
        if len(seqs) >= 3:
            n_val = max(1, len(seqs) // 4)
            for s in seqs[:-n_val]:
                train_clips.append((s, lbl))
            for s in seqs[-n_val:]:
                val_clips.append((s, lbl))
        else:
            # With 1-2 precious user clips, keep all in train and evaluate clean unaugmented val
            for s in seqs:
                train_clips.append((s, lbl))
            val_clips.append((seqs[-1].clone(), lbl))
    return train_clips, val_clips


def _augment_raw_sequence(
    seq: torch.Tensor,
    gen: torch.Generator,
    *,
    allow_mirror: bool = False,
) -> torch.Tensor:
    """Apply direction-preserving 3D viewpoint rotation (Yaw/Pitch/Roll), optional mirror,
    scale, translation, mild time-warp, and jitter."""
    src = mirror_raw_sequence(seq) if (allow_mirror and torch.rand((), generator=gen).item() < 0.5) else seq

    # 3D viewpoint rotation around the hand's local centroid:
    # - Yaw (Y-axis, ±22°): simulates viewing the hand from slightly left/right camera angles
    # - Pitch (X-axis, ±16°): simulates higher/lower hand elevation or camera tilt
    # - Roll (Z-axis, ±10°): mild in-plane wrist tilt while keeping swipe directions separated
    yaw = (torch.rand((), generator=gen).item() * 2.0 - 1.0) * math.radians(22.0)
    pitch = (torch.rand((), generator=gen).item() * 2.0 - 1.0) * math.radians(16.0)
    roll = (torch.rand((), generator=gen).item() * 2.0 - 1.0) * math.radians(10.0)

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    rot_y = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=torch.float32)
    rot_x = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=torch.float32)
    rot_z = torch.tensor([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    rot = rot_z @ rot_y @ rot_x

    center = src.mean(dim=(1, 2), keepdim=True)
    rotated = torch.einsum("ij,jtn->itn", rot, src - center) + center

    # Mild temporal trim/speed warp (85%~100% of clip resampled back to T)
    t_len = int(src.shape[1])
    if t_len >= 12 and torch.rand((), generator=gen).item() < 0.5:
        keep = max(8, round(t_len * (0.85 + 0.15 * torch.rand((), generator=gen).item())))
        max_start = max(0, t_len - keep)
        start = int(torch.randint(0, max_start + 1, (), generator=gen).item()) if max_start > 0 else 0
        cropped = rotated[:, start : start + keep, :]
        rotated = torch.nn.functional.interpolate(
            cropped.unsqueeze(0),
            size=(t_len, src.shape[2]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    scale = 0.86 + 0.28 * torch.rand((), generator=gen).item()
    shift = (torch.rand((3, 1, 1), generator=gen) * 2.0 - 1.0) * 0.06
    jitter = torch.randn(src.shape, generator=gen) * 0.004
    return (rotated - center) * scale + center + shift + jitter


class _RecordedClipDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    def __init__(
        self,
        clips: list[tuple[torch.Tensor, int]],
        preprocessor: SkeletonPreprocessor,
        augment_factor: int = 8,
        seed: int = 42,
        mirror_labels: set[int] | None = None,
    ) -> None:
        self.preprocessor = preprocessor
        self.items: list[tuple[torch.Tensor, int]] = []
        gen = torch.Generator().manual_seed(seed)
        mirror_set = mirror_labels or set()

        # Class-balanced augmentation so newly recorded 2~3 clip classes aren't drowned out
        by_label: dict[int, list[torch.Tensor]] = {}
        for seq, label in clips:
            by_label.setdefault(label, []).append(seq)
        max_clips = max((len(v) for v in by_label.values()), default=1)
        target_per_class = (
            0 if augment_factor <= 0 else min(48, max(24, max_clips * (augment_factor + 1)))
        )

        for label, seqs in by_label.items():
            allow_mirror = label in mirror_set
            for seq in seqs:
                self.items.append((seq, label))
                if allow_mirror:
                    self.items.append((mirror_raw_sequence(seq), label))
            if augment_factor <= 0:
                continue
            added_base = len(seqs) * (2 if allow_mirror else 1)
            needed = max(0, target_per_class - added_base)
            for i in range(needed):
                base_seq = seqs[i % len(seqs)]
                self.items.append(
                    (_augment_raw_sequence(base_seq, gen, allow_mirror=allow_mirror), label)
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        seq, label = self.items[idx]
        feat, dr = self.preprocessor(seq)
        return feat, dr, label


class CustomGestureStore:
    """Persists real user-recorded 3D skeleton clips and trains UnifiedGestureGCN on them."""

    def __init__(self, store_path: str | Path, seq_len: int = 32, num_joints: int = 21) -> None:
        self.store_path = Path(store_path)
        self.seq_len = seq_len
        self.num_joints = num_joints
        self._clips_by_label: dict[str, list[list[list[list[float]]]]] = {}
        self._load()

    def _load(self) -> None:
        if self.store_path.exists():
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            self._clips_by_label = data.get("clips", {})

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seq_len": self.seq_len,
            "num_joints": self.num_joints,
            "clips": self._clips_by_label,
        }
        tmp_path = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(self.store_path)

    def add_clip(self, label: str, frames: list[list[list[float]]]) -> int:
        """Add a recorded clip of shape (T, N, 3) and resample linearly to self.seq_len."""
        label = label.strip()
        if not label:
            raise ValueError("Label cannot be empty.")
        tensor = torch.as_tensor(frames, dtype=torch.float32)
        if tensor.ndim != 3 or tensor.shape[1:] != (self.num_joints, 3):
            raise ValueError(
                f"Expected frames shape (T, {self.num_joints}, 3), got {tuple(tensor.shape)}"
            )
        # Convert (T, N, 3) -> (3, T, N) and resample to fixed seq_len
        seq = tensor.permute(2, 0, 1).contiguous()
        if seq.shape[1] != self.seq_len:
            seq = torch.nn.functional.interpolate(
                seq.unsqueeze(0),
                size=(self.seq_len, self.num_joints),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        self._clips_by_label.setdefault(label, []).append(seq.tolist())
        self._save()
        return len(self._clips_by_label[label])

    def add_multi_angle_clips(
        self,
        label: str,
        frames: list[list[list[float]]],
        num_slices: int = 4,
    ) -> tuple[int, int]:
        """Auto-slice a continuous multi-angle capture (e.g. 3.5s slow wrist turn) into distinct viewpoint clips.

        Returns ``(added_slices, total_count_for_label)``.
        """
        label = label.strip()
        if not label:
            raise ValueError("Label cannot be empty.")
        n_frames = len(frames)
        if n_frames < 4:
            raise ValueError(f"Expected at least 4 frames, got {n_frames}")

        # Fall back to a single clip if capture is too short to slice meaningfully
        effective_slices = max(1, min(int(num_slices), n_frames // 6))
        if effective_slices <= 1:
            total = self.add_clip(label, frames)
            return 1, total

        # Slightly overlapping 32% windows so each slice has rich temporal context & distinct angle
        win = max(6, round(n_frames * max(0.32, 1.0 / effective_slices)))
        max_start = max(0, n_frames - win)
        added = 0
        for i in range(effective_slices):
            frac = i / max(effective_slices - 1, 1)
            start = round(frac * max_start)
            sub_frames = frames[start : start + win]
            tensor = torch.as_tensor(sub_frames, dtype=torch.float32)
            if tensor.ndim != 3 or tensor.shape[1:] != (self.num_joints, 3):
                raise ValueError(
                    f"Expected frames shape (T, {self.num_joints}, 3), got {tuple(tensor.shape)}"
                )
            seq = tensor.permute(2, 0, 1).contiguous()
            if seq.shape[1] != self.seq_len:
                seq = torch.nn.functional.interpolate(
                    seq.unsqueeze(0),
                    size=(self.seq_len, self.num_joints),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            self._clips_by_label.setdefault(label, []).append(seq.tolist())
            added += 1

        self._save()
        return added, len(self._clips_by_label[label])

    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._clips_by_label.items()}

    def get_clip_tensors(self, label: str, target_t: int | None = None) -> list[torch.Tensor]:
        """Return all stored clips for ``label`` as (3, T, N) float32 tensors."""
        raw_clips = self._clips_by_label.get(label.strip(), [])
        out: list[torch.Tensor] = []
        seq_t = target_t or self.seq_len
        for raw_list in raw_clips:
            seq = torch.tensor(raw_list, dtype=torch.float32)
            if seq.shape[1] != seq_t:
                seq = torch.nn.functional.interpolate(
                    seq.unsqueeze(0),
                    size=(seq_t, seq.shape[2]),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            out.append(seq)
        return out

    def delete_label(self, label: str) -> bool:
        label = label.strip()
        if label in self._clips_by_label:
            del self._clips_by_label[label]
            self._save()
            return True
        return False

    def clear(self) -> None:
        self._clips_by_label.clear()
        if self.store_path.exists():
            self.store_path.unlink()

    def train_model(
        self,
        base_model_cfg: ModelConfig,
        data_cfg: DataConfig,
        spec: HandSkeletonSpec,
        device: torch.device,
        epochs: int = 18,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        mirror_label_names: set[str] | None = None,
        include_idle_negatives: bool = False,
    ) -> tuple[UnifiedGestureGCN, list[str], float]:
        """Train a fresh UnifiedGestureGCN on all recorded real-hand clips."""
        label_set = {k for k, v in self._clips_by_label.items() if len(v) > 0}
        if include_idle_negatives:
            label_set.add("static_idle")
        labels = sorted(label_set)
        if len(labels) < 2:
            raise ValueError("请至少录制 2 个不同手势类别的样本后再训练。")

        if on_progress is not None:
            on_progress(
                {
                    "stage": "preparing",
                    "progress": 0.05,
                    "epoch": 0,
                    "total_epochs": epochs,
                    "message": f"正在构建 {len(labels)} 类手势的增强训练样本...",
                }
            )

        clips: list[tuple[torch.Tensor, int]] = []
        target_t = data_cfg.seq_len
        for idx, label in enumerate(labels):
            raw_entries = self._clips_by_label.get(label, [])
            if raw_entries:
                for raw_list in raw_entries:
                    seq = torch.tensor(raw_list, dtype=torch.float32)
                    if seq.shape[1] != target_t:
                        seq = torch.nn.functional.interpolate(
                            seq.unsqueeze(0),
                            size=(target_t, seq.shape[2]),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)
                    clips.append((seq, idx))
            else:
                for seq in synthesize_builtin_anchor_clips(
                    label, seq_len=target_t, num_joints=spec.num_joints, count=4
                ):
                    clips.append((seq, idx))

        preprocessor = SkeletonPreprocessor(
            spec=spec,
            use_bone_fusion=data_cfg.use_bone_fusion,
            scale_floor=data_cfg.norm_scale_floor,
            use_velocity=data_cfg.use_velocity,
        )
        mirror_indices = {
            idx for idx, lbl in enumerate(labels) if mirror_label_names and lbl in mirror_label_names
        }
        train_clips, val_clips = _split_train_val_clips(clips)
        dataset = _RecordedClipDataset(
            train_clips,
            preprocessor,
            augment_factor=8,
            mirror_labels=mirror_indices,
        )
        val_dataset = _RecordedClipDataset(
            val_clips,
            preprocessor,
            augment_factor=0,
            mirror_labels=mirror_indices,
        )
        loader = DataLoader(dataset, batch_size=min(16, len(dataset)), shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=min(16, max(1, len(val_dataset))), shuffle=False)

        cfg_dict = base_model_cfg.model_dump()
        cfg_dict["num_classes"] = len(labels)
        model_cfg = ModelConfig.model_validate(cfg_dict)
        model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=preprocessor.out_channels)

        train_cfg = TrainConfig(
            epochs=epochs,
            lr=3e-3,
            weight_decay=8e-4,
            label_smoothing=0.08,
            log_interval=6,
        )
        trainer = Trainer(model=model, cfg=train_cfg, device=device)

        def _handle_epoch(metrics: EpochMetrics, total_epochs: int) -> None:
            if on_progress is None:
                return
            ratio = 0.08 + 0.84 * (metrics.epoch / max(total_epochs, 1))
            on_progress(
                {
                    "stage": "training",
                    "progress": round(ratio, 4),
                    "epoch": metrics.epoch,
                    "total_epochs": total_epochs,
                    "train_loss": round(metrics.train_loss, 4),
                    "train_acc": round(metrics.train_acc, 4),
                    "val_loss": round(metrics.val_loss, 4),
                    "val_acc": round(metrics.val_acc, 4),
                    "message": (
                        f"正在训练第 {metrics.epoch}/{total_epochs} 轮"
                        f" · 训练 {metrics.train_acc * 100:.1f}%"
                        f" · 验证 {metrics.val_acc * 100:.1f}%"
                        f" · Loss {metrics.train_loss:.3f}"
                    ),
                }
            )

        history = trainer.fit(loader, val_loader, on_epoch_end=_handle_epoch)
        final_acc = history[-1].train_acc
        model._last_val_acc = history[-1].val_acc  # type: ignore[attr-defined]
        return model, labels, final_acc

    def train_incremental(
        self,
        base_model: UnifiedGestureGCN,
        base_labels: list[str],
        include_labels: list[str],
        base_model_cfg: ModelConfig,
        data_cfg: DataConfig,
        spec: HandSkeletonSpec,
        device: torch.device,
        epochs: int = 16,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        mirror_label_names: set[str] | None = None,
        include_idle_negatives: bool = False,
    ) -> tuple[UnifiedGestureGCN, list[str], float]:
        """Warm-start incremental fine-tuning preserving built-in classes + adding custom classes.

        Transfers matching backbone & shape-branch weights from ``base_model``, copies existing
        classifier head rows for overlapping labels, synthesizes clean anchor clips for any
        built-in class lacking local recorded clips, and imprints normalized prototype embeddings
        for newly added classes before joint fine-tuning.
        """
        from gesture_gcn.inference.custom_registry import BUILTIN_GESTURE_IDS

        requested = set(include_labels)
        if include_idle_negatives:
            requested.add("static_idle")
        labels = sorted(
            lbl
            for lbl in requested
            if (
                len(self._clips_by_label.get(lbl, [])) > 0
                or lbl in BUILTIN_GESTURE_IDS
                or lbl in base_labels
            )
        )
        if len(labels) < 2:
            raise ValueError("请至少保留 2 个有样本的手势类别后再进行融合训练。")

        if on_progress is not None:
            on_progress(
                {
                    "stage": "preparing",
                    "progress": 0.05,
                    "epoch": 0,
                    "total_epochs": epochs,
                    "message": f"正在准备 {len(labels)} 类手势的增量融合样本（保留内置手势）...",
                }
            )

        clips: list[tuple[torch.Tensor, int]] = []
        clips_by_new_idx: dict[int, list[torch.Tensor]] = {}
        target_t = data_cfg.seq_len
        for idx, label in enumerate(labels):
            tensors = self.get_clip_tensors(label, target_t=target_t)
            if not tensors:
                tensors = synthesize_builtin_anchor_clips(
                    label, seq_len=target_t, num_joints=spec.num_joints, count=4
                )
            clips_by_new_idx[idx] = tensors
            for seq in tensors:
                clips.append((seq, idx))

        preprocessor = SkeletonPreprocessor(
            spec=spec,
            use_bone_fusion=data_cfg.use_bone_fusion,
            scale_floor=data_cfg.norm_scale_floor,
            use_velocity=data_cfg.use_velocity,
        )
        mirror_indices = {
            idx for idx, lbl in enumerate(labels) if mirror_label_names and lbl in mirror_label_names
        }
        train_clips, val_clips = _split_train_val_clips(clips)
        dataset = _RecordedClipDataset(
            train_clips,
            preprocessor,
            augment_factor=8,
            mirror_labels=mirror_indices,
        )
        val_dataset = _RecordedClipDataset(
            val_clips,
            preprocessor,
            augment_factor=0,
            mirror_labels=mirror_indices,
        )
        loader = DataLoader(dataset, batch_size=min(16, len(dataset)), shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=min(16, max(1, len(val_dataset))), shuffle=False)

        cfg_dict = base_model_cfg.model_dump()
        cfg_dict["num_classes"] = len(labels)
        model_cfg = ModelConfig.model_validate(cfg_dict)
        model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=preprocessor.out_channels)

        # Deep-copy base_model on CPU so live GPU/MPS serving parameters are never moved in-place!
        base_model_cpu = copy.deepcopy(base_model).to(torch.device("cpu")).eval()

        # 1. Warm-start transfer of backbone + shape_branch weights when compatible
        base_sd = base_model_cpu.state_dict()
        new_sd = model.state_dict()
        transferred = {
            k: v.detach().cpu().clone()
            for k, v in base_sd.items()
            if k in new_sd and not k.startswith("classifier.") and v.shape == new_sd[k].shape
        }
        new_sd.update(transferred)
        model.load_state_dict(new_sd, strict=False)

        # 2. Copy existing classifier rows + imprint prototype weights for newly added classes
        old_index = {lbl: i for i, lbl in enumerate(base_labels)}
        old_w = base_model_cpu.classifier.weight.detach().cpu()
        old_b = base_model_cpu.classifier.bias.detach().cpu()
        can_copy_head = old_w.shape[1] == model.classifier.weight.shape[1]
        if can_copy_head:
            mean_norm = float(old_w.norm(dim=1).mean().clamp(min=0.25).item())
            with torch.no_grad():
                for new_idx, lbl in enumerate(labels):
                    if lbl in old_index and old_index[lbl] < old_w.shape[0]:
                        oi = old_index[lbl]
                        model.classifier.weight[new_idx].copy_(old_w[oi])
                        model.classifier.bias[new_idx].copy_(old_b[oi])
                    elif clips_by_new_idx.get(new_idx):
                        # Weight imprinting from base backbone embeddings
                        f_list, dr_list = [], []
                        for seq in clips_by_new_idx[new_idx]:
                            f, dr = preprocessor(seq)
                            f_list.append(f)
                            dr_list.append(dr)
                        emb = base_model_cpu.extract_embedding(
                            torch.stack(f_list, dim=0),
                            torch.stack(dr_list, dim=0),
                        )
                        proto = torch.nn.functional.normalize(emb.mean(dim=0), p=2, dim=0)
                        model.classifier.weight[new_idx].copy_(proto * mean_norm)
                        model.classifier.bias[new_idx].zero_()

        train_cfg = TrainConfig(
            epochs=epochs,
            lr=1.5e-3 if transferred else 3e-3,
            weight_decay=8e-4,
            label_smoothing=0.06,
            log_interval=6,
        )
        trainer = Trainer(model=model, cfg=train_cfg, device=device)

        def _handle_epoch(metrics: EpochMetrics, total_epochs: int) -> None:
            if on_progress is None:
                return
            ratio = 0.08 + 0.84 * (metrics.epoch / max(total_epochs, 1))
            on_progress(
                {
                    "stage": "training",
                    "progress": round(ratio, 4),
                    "epoch": metrics.epoch,
                    "total_epochs": total_epochs,
                    "train_loss": round(metrics.train_loss, 4),
                    "train_acc": round(metrics.train_acc, 4),
                    "val_loss": round(metrics.val_loss, 4),
                    "val_acc": round(metrics.val_acc, 4),
                    "message": (
                        f"正在增量融合训练第 {metrics.epoch}/{total_epochs} 轮"
                        f" · 训练 {metrics.train_acc * 100:.1f}%"
                        f" · 验证 {metrics.val_acc * 100:.1f}%"
                        f" · Loss {metrics.train_loss:.3f}"
                    ),
                }
            )

        history = trainer.fit(loader, val_loader, on_epoch_end=_handle_epoch)
        final_acc = history[-1].train_acc
        model._last_val_acc = history[-1].val_acc  # type: ignore[attr-defined]
        return model, labels, final_acc
