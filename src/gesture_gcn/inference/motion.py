"""Short-window intent evidence in palm-relative coordinates for MediaPipe hands."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HandMotion:
    # Distinguish a held pose from the onset or tail of a moving stroke.
    resting: bool
    open_hand: bool
    scale_change: float
    peace: bool
    curled: bool
    swipe: str | None = None
    travel: float = 0.0
    straightness: float = 0.0
    depth_motion: bool = False
    # Kinematic metadata for return-stroke recovery and active-zone gating
    palm_xy: tuple[float, float] | None = None
    origin_xy: tuple[float, float] | None = None
    move_vec: tuple[float, float] | None = None  # 8-frame displacement in palm lengths
    palm_scale: float = 0.0


def measure_motion(seq: torch.Tensor) -> HandMotion | None:
    if seq.shape[2] != 21 or seq.shape[1] < 8:
        return None
    xy = seq[:2]
    wrist = xy[:, :, 0]
    palm = xy[:, :, 9] - wrist
    lengths = palm.norm(dim=0)
    scale = lengths[-8:].median().item()
    if scale < 0.01:
        return None

    # Average multiple rigid landmarks to reduce fingertip and wrist jitter.
    center = xy[:, -8:, (0, 5, 9, 13, 17)].mean(dim=2)
    palm_xy = (float(center[0, -1].item()), float(center[1, -1].item()))
    origin_xy = (float(center[0, 0].item()), float(center[1, 0].item()))
    steps = center.diff(dim=1) / scale
    dx, dy = steps.sum(dim=1).tolist()
    move_vec = (float(dx), float(dy))
    drift = steps[:, -4:].sum(dim=1).norm().item()
    # A push can start with almost no lateral displacement. Require a
    # consistent scale trend so isolated tracking jitter still counts as rest.
    depth_steps = lengths[-7:].diff()
    depth_motion = abs(depth_steps.sum().item()) > 0.02 * scale and (
        depth_steps.min().item() > 0 or depth_steps.max().item() < 0
    )
    resting = drift < 0.10
    tips = (xy[:, :, (8, 12, 16, 20)] - wrist.unsqueeze(-1)).norm(dim=0)
    reach = tips / lengths.clamp_min(0.01).unsqueeze(-1)
    fingers = reach[-3:].mean(dim=0)
    open_hand = fingers.min().item() >= 1.15 and fingers.mean().item() >= 1.45
    pinch = (xy[:, -3:, 4] - xy[:, -3:, 8]).norm(dim=0).mean().item() / scale
    change = (lengths[-2:].mean() - lengths[:3].mean()).item() / scale
    peace = fingers[:2].min().item() > 1.45 and fingers[2:].max().item() < 1.30
    curled = fingers.mean().item() < 1.35 and fingers.max().item() < 1.8
    motion = HandMotion(
        resting,
        open_hand,
        change,
        peace,
        curled,
        depth_motion=depth_motion,
        palm_xy=palm_xy,
        origin_xy=origin_xy,
        move_vec=move_vec,
        palm_scale=float(scale),
    )
    if not open_hand or pinch < 0.5 or resting:
        return motion

    def _eval_subwindow(sub_steps: torch.Tensor, min_dist: float) -> tuple[str, float, float] | None:
        sdx, sdy = sub_steps.sum(dim=1).tolist()
        axis = int(abs(sdy) > abs(sdx))
        dom = sdy if axis else sdx
        distance = abs(dom)
        path = sub_steps.norm(dim=0)
        straightness = distance / max(path.sum().item(), 1e-6)
        if distance < min_dist or straightness < 0.82:
            return None
        sign = 1.0 if dom >= 0.0 else -1.0
        axis_steps = sub_steps[axis] * sign
        consistent_steps = int((axis_steps > 0.025).sum().item())
        # Reject 1-2 frame tracker teleports while allowing brisk 3-4 frame fast swipes.
        max_ratio = 0.58 if consistent_steps >= 3 else 0.48
        if consistent_steps < 2 or path.max().item() > max_ratio * distance:
            return None
        if axis:
            direction = "down" if sdy > 0 else "up"
        else:
            direction = "left" if sdx > 0 else "right"
        return ("dynamic_swipe_" + direction, distance, straightness)

    # Prefer full 8-frame evidence when valid; fall back to 5-frame fast sub-window for brisk onset.
    hit = _eval_subwindow(steps, 0.30) or _eval_subwindow(steps[:, -4:], 0.32)
    if hit is None:
        return motion
    swipe_lbl, distance, straightness = hit
    return HandMotion(
        resting,
        open_hand,
        change,
        peace,
        curled,
        swipe_lbl,
        distance,
        straightness,
        depth_motion,
        palm_xy=palm_xy,
        origin_xy=origin_xy,
        move_vec=move_vec,
        palm_scale=float(scale),
    )
