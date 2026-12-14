"""Canonical label constants shared by the inference and event layers.

This module intentionally has **no heavy dependencies** (no torch / fastapi) so the
event engine, profile manager and the continuous pointer stream can be imported and
unit-tested on a bare Python install.
"""

from __future__ import annotations

# Labels that mean "no action" for every downstream consumer (event engine, overlay, web UI).
IDLE_LABELS: frozenset[str] = frozenset({"static_idle", "idle", "none", "无动作"})

# When an unknown / out-of-distribution pose is detected the window degrades to this label
# so no control event can fire.
UNKNOWN_LABEL = "static_idle"

# Label spellings that count as "this taxonomy already knows the pointing class".
SINGLE_POINT_LABEL_CANDIDATES: tuple[str, ...] = (
    "static_point",
    "single_point",
    "static_single_point",
    "static_index_point",
)
