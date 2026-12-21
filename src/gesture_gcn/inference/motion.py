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
    # Scale-invariant 2D vertical thumb-up / thumb-down fine-tune evidence
    thumb_pose: str | None = None
    thumb_score: float = 0.0


_FOUR_FINGER_CHAINS: tuple[tuple[int, int, int, int], ...] = (
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)


def _detect_thumb_pose(
    xy: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    fingers: torch.Tensor,
) -> tuple[str | None, float]:
    """Detect scale-invariant 2D thumbs-up (👍) / thumbs-down (👎) with all 4 fingers curled.

    Reuses the same anatomical gates as the non-fist thumb track in GestureRecognizer so
    fists (thumb resting on index MCP/PIP), bent/tucked thumbs, and any extended finger
    (single-point, peace, OK pinch, open palm) are cleanly rejected at 0.5m–2.5m.
    """
    # Fast reject: any clearly extended finger disqualifies a thumb-only gesture immediately.
    if fingers.max().item() >= 1.35 or fingers.mean().item() >= 1.25:
        return None, 0.0

    tail = min(3, int(xy.shape[1]))
    tail_xy = xy[:, -tail:, :]  # (2, tail, 21)
    # Guard against synthetic stub tensors where intermediate finger/thumb joints are zeroed.
    if (
        float(tail_xy[:, :, 2].abs().max().item()) < 1e-4
        or float(tail_xy[:, :, 6].abs().max().item()) < 1e-4
    ):
        return None, 0.0

    tail_scales = lengths[-tail:].clamp_min(0.01)  # (tail,)

    # Reject if any of the 4 fingers is straight and pointing outward (e.g. side-view pointing).
    palm_dir = (tail_xy[:, :, 9] - tail_xy[:, :, 0]).mean(dim=1)
    palm_norm = float(palm_dir.norm().item())
    if palm_norm > 1e-4:
        for i, (mcp, pip, dip, tip) in enumerate(_FOUR_FINGER_CHAINS):
            if fingers[i].item() < 1.05:
                continue
            seg1 = (tail_xy[:, :, pip] - tail_xy[:, :, mcp]).norm(dim=0)
            seg2 = (tail_xy[:, :, dip] - tail_xy[:, :, pip]).norm(dim=0)
            seg3 = (tail_xy[:, :, tip] - tail_xy[:, :, dip]).norm(dim=0)
            path = float((seg1 + seg2 + seg3).mean().item())
            if path < 0.25 * scale:
                continue
            chord = float((tail_xy[:, :, tip] - tail_xy[:, :, mcp]).norm(dim=0).mean().item())
            straight = chord / max(path, 1e-6)
            f_vec = (tail_xy[:, :, tip] - tail_xy[:, :, mcp]).mean(dim=1)
            f_norm = float(f_vec.norm().item())
            out_cos = float(torch.dot(f_vec, palm_dir).item()) / max(f_norm * palm_norm, 1e-6)
            if straight >= 0.85 and out_cos >= 0.25:
                return None, 0.0

    # Thumb bone straightness over (CMC=1, MCP=2, IP=3, TIP=4).
    t_seg1 = (tail_xy[:, :, 2] - tail_xy[:, :, 1]).norm(dim=0)
    t_seg2 = (tail_xy[:, :, 3] - tail_xy[:, :, 2]).norm(dim=0)
    t_seg3 = (tail_xy[:, :, 4] - tail_xy[:, :, 3]).norm(dim=0)
    t_path = float((t_seg1 + t_seg2 + t_seg3).mean().item())
    if t_path < 0.25 * scale:
        return None, 0.0
    t_chord = float((tail_xy[:, :, 4] - tail_xy[:, :, 1]).norm(dim=0).mean().item())
    s_thumb = t_chord / max(t_path, 1e-6)
    if s_thumb < 0.82:
        return None, 0.0

    thumb_len_ratio = float(
        ((tail_xy[:, :, 4] - tail_xy[:, :, 1]).norm(dim=0) / tail_scales).mean().item()
    )
    r_thumb = float(
        ((tail_xy[:, :, 4] - tail_xy[:, :, 0]).norm(dim=0) / tail_scales).mean().item()
    )
    if thumb_len_ratio < 0.72 or r_thumb < 1.08:
        return None, 0.0

    # Clearance from thumb tip (4) to ALL 16 four-finger joints (5..20): blocks real fists.
    thumb_tip = tail_xy[:, :, 4:5]  # (2, tail, 1)
    gaps = (thumb_tip - tail_xy[:, :, 5:21]).norm(dim=0) / tail_scales.unsqueeze(1)
    clearance = float(gaps.min(dim=1).values.mean().item())
    if clearance < 0.42:
        return None, 0.0

    # Vertical orientation in screen coords (+y downward, -y upward).
    t_vec = (tail_xy[:, :, 4] - tail_xy[:, :, 1]).mean(dim=1)
    t_norm = float(t_vec.norm().item())
    if t_norm < 1e-4:
        return None, 0.0
    vert_cos = float(-t_vec[1].item() / t_norm)  # +1 = straight up, -1 = straight down
    if abs(vert_cos) < 0.65:
        return None, 0.0

    tip_y = float(tail_xy[1, :, 4].mean().item())
    mcp2_y = float(tail_xy[1, :, 2].mean().item())
    knuckle_y = float(tail_xy[1, :, (5, 9, 13, 17)].mean().item())
    margin_y = 0.15 * scale

    align_bonus = 0.08 * min(1.0, max(0.0, (abs(vert_cos) - 0.65) / 0.35))
    clear_bonus = 0.04 * min(1.0, max(0.0, (clearance - 0.42) / 0.40))
    score = round(min(0.98, 0.86 + align_bonus + clear_bonus), 4)

    if vert_cos >= 0.65 and tip_y < mcp2_y - margin_y and tip_y < knuckle_y - margin_y:
        return "static_thumb_up", score
    if vert_cos <= -0.65 and tip_y > mcp2_y + margin_y and tip_y > knuckle_y + margin_y:
        return "static_thumb_down", score
    return None, 0.0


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
    thumb_pose, thumb_score = _detect_thumb_pose(xy, lengths, scale, fingers)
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
        thumb_pose=thumb_pose,
        thumb_score=thumb_score,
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
