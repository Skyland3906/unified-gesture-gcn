"""Unified Static & Dynamic Hand Gesture Recognition Network (Plan A)."""

from __future__ import annotations

import torch
from torch import nn

from gesture_gcn.config import ModelConfig
from gesture_gcn.data.skeleton import HandSkeletonSpec
from gesture_gcn.models.block import UnifiedGestureBlock
from gesture_gcn.models.shape import RelativeShapeBranch


class UnifiedGestureGCN(nn.Module):
    """Lightweight 4-layer unified skeleton gesture recognition network.

    Architecture (Plan A):
      - Input: Joint + Bone early fusion (6, T, N) + Dynamic Range (3, N)
      - Backbone: 4 x UnifiedGestureBlock (DA-GC + Grouped Static Topology + DRE + MS-TCN)
      - Head: Global Average Pooling + Dropout + Linear Classifier
    """

    def __init__(
        self,
        cfg: ModelConfig,
        spec: HandSkeletonSpec,
        in_channels: int = 6,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.spec = spec
        natural_adj = spec.build_adjacency(self_loops=True, normalize=True)

        self.input_bn = nn.GroupNorm(1, in_channels)

        blocks: list[UnifiedGestureBlock] = []
        prev_ch = in_channels
        for out_ch in cfg.channels:
            blocks.append(
                UnifiedGestureBlock(
                    in_channels=prev_ch,
                    out_channels=out_ch,
                    num_joints=spec.num_joints,
                    natural_adj=natural_adj,
                    num_groups=cfg.num_groups,
                    use_aru=cfg.use_aru,
                    use_dru=cfg.use_dru,
                    use_dre=cfg.use_dre,
                    use_mstcn=cfg.use_mstcn,
                    mstcn_dilations=cfg.mstcn_dilations,
                )
            )
            prev_ch = out_ch

        self.blocks = nn.ModuleList(blocks)
        self.shape_branch: RelativeShapeBranch | None = (
            RelativeShapeBranch(
                spec=spec,
                out_channels=prev_ch,
                grid_size=cfg.shape_grid_size,
            )
            if cfg.use_shape_branch
            else None
        )
        self.temporal_attn: nn.Module | None = None
        self.recency_slope: nn.Parameter | None = None
        if cfg.use_temporal_attn_pool:
            attn_hidden = max(16, prev_ch // 4)
            self.temporal_attn = nn.Sequential(
                nn.Linear(prev_ch, attn_hidden),
                nn.GELU(),
                nn.Linear(attn_hidden, 1),
            )
            self.recency_slope = nn.Parameter(torch.tensor(0.35))
        self.dropout = nn.Dropout(p=cfg.dropout)
        self.classifier = nn.Linear(prev_ch, cfg.num_classes)

    def extract_embedding(self, x: torch.Tensor, dynamic_range: torch.Tensor) -> torch.Tensor:
        """Extract the pre-classifier pooled embedding of shape (B, C_out)."""
        h = self.input_bn(x)
        for block in self.blocks:
            h = block(h, dynamic_range)
        if self.temporal_attn is not None and self.recency_slope is not None:
            # Joint-mean -> recency-biased temporal attention pooling (reduces onset dilution)
            h_t = h.mean(dim=3)  # (B, C, T)
            t_len = h_t.shape[2]
            t_bias = torch.linspace(-1.0, 1.0, t_len, device=h.device, dtype=h.dtype)
            scores = self.temporal_attn(h_t.transpose(1, 2)).squeeze(-1) + self.recency_slope * t_bias
            weights = torch.softmax(scores, dim=-1).unsqueeze(1)
            pooled = (h_t * weights).sum(dim=2)
        else:
            # Global Average Pooling over (T, N)
            pooled = h.mean(dim=(2, 3))
        if self.shape_branch is not None:
            pooled = self.shape_branch(x, pooled)
        return pooled

    def forward_with_embedding(
        self,
        x: torch.Tensor,
        dynamic_range: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both (logits, pooled_embedding) in a single forward pass."""
        pooled = self.extract_embedding(x, dynamic_range)
        logits = self.classifier(self.dropout(pooled))
        return logits, pooled

    def forward(self, x: torch.Tensor, dynamic_range: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Preprocessed skeleton features of shape (B, C_in, T, N).
            dynamic_range: Per-joint temporal range of shape (B, 3, N).

        Returns:
            Class logits of shape (B, num_classes).
        """
        pooled = self.extract_embedding(x, dynamic_range)
        return self.classifier(self.dropout(pooled))

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
