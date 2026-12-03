"""Interactive real-hand gesture clip store & fast on-device UnifiedGestureGCN trainer."""

from __future__ import annotations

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


def _augment_raw_sequence(seq: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Apply direction-preserving 3D rotation, scale, translation, mild time-warp, and jitter."""
    # Mild Z-axis rotation within [-10, 10] degrees (keeps left/right/up/down cleanly separated)
    angle = (torch.rand((), generator=gen).item() * 2.0 - 1.0) * math.radians(10.0)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rot = torch.tensor(
        [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    rotated = torch.einsum("ij,jtn->itn", rot, seq)

    # Mild temporal trim/speed warp (85%~100% of clip resampled back to T)
    t_len = int(seq.shape[1])
    if t_len >= 12 and torch.rand((), generator=gen).item() < 0.5:
        keep = max(8, int(round(t_len * (0.85 + 0.15 * torch.rand((), generator=gen).item()))))
        max_start = max(0, t_len - keep)
        start = int(torch.randint(0, max_start + 1, (), generator=gen).item()) if max_start > 0 else 0
        cropped = rotated[:, start : start + keep, :]
        rotated = torch.nn.functional.interpolate(
            cropped.unsqueeze(0),
            size=(t_len, seq.shape[2]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    scale = 0.88 + 0.24 * torch.rand((), generator=gen).item()
    shift = (torch.rand((3, 1, 1), generator=gen) * 2.0 - 1.0) * 0.06
    jitter = torch.randn(seq.shape, generator=gen) * 0.004
    return rotated * scale + shift + jitter


class _RecordedClipDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    def __init__(
        self,
        clips: list[tuple[torch.Tensor, int]],
        preprocessor: SkeletonPreprocessor,
        augment_factor: int = 8,
        seed: int = 42,
    ) -> None:
        self.preprocessor = preprocessor
        self.items: list[tuple[torch.Tensor, int]] = []
        gen = torch.Generator().manual_seed(seed)

        # Class-balanced augmentation so newly recorded 2~3 clip classes aren't drowned out
        by_label: dict[int, list[torch.Tensor]] = {}
        for seq, label in clips:
            by_label.setdefault(label, []).append(seq)
        max_clips = max((len(v) for v in by_label.values()), default=1)
        target_per_class = min(48, max(24, max_clips * (augment_factor + 1)))

        for label, seqs in by_label.items():
            for seq in seqs:
                self.items.append((seq, label))
            needed = max(0, target_per_class - len(seqs))
            for i in range(needed):
                base_seq = seqs[i % len(seqs)]
                self.items.append((_augment_raw_sequence(base_seq, gen), label))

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
        self.store_path.write_text(json.dumps(payload), encoding="utf-8")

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
    ) -> tuple[UnifiedGestureGCN, list[str], float]:
        """Train a fresh UnifiedGestureGCN on all recorded real-hand clips."""
        labels = sorted(k for k, v in self._clips_by_label.items() if len(v) > 0)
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
            for raw_list in self._clips_by_label[label]:
                seq = torch.tensor(raw_list, dtype=torch.float32)
                if seq.shape[1] != target_t:
                    seq = torch.nn.functional.interpolate(
                        seq.unsqueeze(0),
                        size=(target_t, seq.shape[2]),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                clips.append((seq, idx))

        preprocessor = SkeletonPreprocessor(
            spec=spec,
            use_bone_fusion=data_cfg.use_bone_fusion,
            scale_floor=data_cfg.norm_scale_floor,
            use_velocity=data_cfg.use_velocity,
        )
        dataset = _RecordedClipDataset(clips, preprocessor, augment_factor=8)
        loader = DataLoader(dataset, batch_size=min(16, len(dataset)), shuffle=True)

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
                    "message": (
                        f"正在训练第 {metrics.epoch}/{total_epochs} 轮"
                        f" · 准确率 {metrics.train_acc * 100:.1f}%"
                        f" · Loss {metrics.train_loss:.3f}"
                    ),
                }
            )

        history = trainer.fit(loader, loader, on_epoch_end=_handle_epoch)
        final_acc = history[-1].train_acc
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
    ) -> tuple[UnifiedGestureGCN, list[str], float]:
        """Warm-start incremental fine-tuning preserving built-in classes + adding custom classes.

        Transfers matching backbone & shape-branch weights from ``base_model``, copies existing
        classifier head rows for overlapping labels, and imprints normalized prototype embeddings
        for newly added classes before joint fine-tuning.
        """
        # Keep deterministic sorted order of all requested labels that have clips
        labels = sorted({lbl for lbl in include_labels if len(self._clips_by_label.get(lbl, [])) > 0})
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
            clips_by_new_idx[idx] = tensors
            for seq in tensors:
                clips.append((seq, idx))

        preprocessor = SkeletonPreprocessor(
            spec=spec,
            use_bone_fusion=data_cfg.use_bone_fusion,
            scale_floor=data_cfg.norm_scale_floor,
            use_velocity=data_cfg.use_velocity,
        )
        dataset = _RecordedClipDataset(clips, preprocessor, augment_factor=8)
        loader = DataLoader(dataset, batch_size=min(16, len(dataset)), shuffle=True)

        cfg_dict = base_model_cfg.model_dump()
        cfg_dict["num_classes"] = len(labels)
        model_cfg = ModelConfig.model_validate(cfg_dict)
        model = UnifiedGestureGCN(cfg=model_cfg, spec=spec, in_channels=preprocessor.out_channels)

        # 1. Warm-start transfer of backbone + shape_branch weights when compatible
        base_sd = base_model.state_dict()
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
        old_w = base_model.classifier.weight.detach().cpu()
        old_b = base_model.classifier.bias.detach().cpu()
        can_copy_head = old_w.shape[1] == model.classifier.weight.shape[1]
        if can_copy_head:
            mean_norm = float(old_w.norm(dim=1).mean().clamp(min=0.25).item())
            base_model_cpu = base_model.to(torch.device("cpu")).eval()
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
                    "message": (
                        f"正在增量融合训练第 {metrics.epoch}/{total_epochs} 轮"
                        f" · 准确率 {metrics.train_acc * 100:.1f}%"
                        f" · Loss {metrics.train_loss:.3f}"
                    ),
                }
            )

        history = trainer.fit(loader, loader, on_epoch_end=_handle_epoch)
        final_acc = history[-1].train_acc
        return model, labels, final_acc
