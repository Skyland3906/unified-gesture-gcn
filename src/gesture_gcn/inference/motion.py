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
    steps = center.diff(dim=1) / scale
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
    motion = HandMotion(resting, open_hand, change, peace, curled, depth_motion=depth_motion)
    if not open_hand or pinch < 0.5 or resting:
        return motion

    dx, dy = steps.sum(dim=1).tolist()
    axis = int(abs(dy) > abs(dx))
    distance = abs((dx, dy)[axis])
    path = steps.norm(dim=0)
    # Reject diagonal drift, teleporting tracker identities and direction reversals.
    straightness = distance / max(path.sum().item(), 1e-6)
    if distance < 0.30 or straightness < 0.82 or path.max().item() > 0.48 * distance:
        return motion
    if axis:
        direction = "down" if dy > 0 else "up"
    else:
        direction = "left" if dx > 0 else "right"
    return HandMotion(
        resting,
        open_hand,
        change,
        peace,
        curled,
        "dynamic_swipe_" + direction,
        distance,
        straightness,
        depth_motion,
    )
