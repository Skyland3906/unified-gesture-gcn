"""Reproducible decision-layer tiering & noisy continuous-pointer anticipation probe.

Run without a camera or running server:

    python scripts/probes/benchmark_baseline.py
    python scripts/probes/benchmark_baseline.py --out /tmp/benchmark_baseline.json

Evaluates:
  1. Decision-layer confirmation timing & 1-frame / 2-frame transient spike rejection across
     ``classic`` (4-frame), ``fixed_2frame`` (uniform 2-frame control), and ``responsive``
     (confidence-tiered DEFAULT_RESPONSIVE_CONFIG).
  2. Continuous pointer stream under Gaussian landmark noise directly on the output coordinate
     ``xa`` across ``raw``, ``one_euro`` (0 ms), ``predict_30ms`` (default), and ``predict_60ms``,
     reporting noisy resting jitter, deadzone idle leakage, sweep RMSE, sub-frame interpolated
     phase lag (ms), and ramp-to-stop maximum overshoot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gesture_gcn.evaluation.benchmark import (
    evaluate_decision_tiers,
    evaluate_pointer_anticipation,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Decision tiering & noisy pointer probe")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    decision = evaluate_decision_tiers()
    pointer = evaluate_pointer_anticipation()
    payload = {"decision": decision, "pointer": pointer}

    print("=== Decision-Layer Confirmation & Spike Rejection ===")
    for name, row in decision.items():
        print(
            f"  {name:14s} | mean={row['confirm_latency_ms_mean']:6.2f} ms "
            f"p95={row['confirm_latency_ms_p95']:6.2f} ms | "
            f"1f_false={row['idle_1frame_false_triggers_60s']:2d}/{row['idle_1frame_spikes']} "
            f"2f_false={row['idle_2frame_false_triggers_60s']:2d}/{row['idle_2frame_spikes']} | "
            f"flips_4s={row['flips_in_4s']:2d}"
        )

    print("\n=== Noisy Pointer Filtering & Velocity Anticipation (evaluated on xa) ===")
    for name, row in pointer.items():
        print(
            f"  {name:14s} | rest_std={row['rest_jitter_std']:.5f} "
            f"idle_leak={row['anticipation_idle_delta_max']:.5f} | "
            f"rmse={row['sweep_rmse']:.5f} lag={row['subframe_lag_ms']:5.2f} ms "
            f"overshoot={row['stop_overshoot_max']:.5f}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Acceptance assertions ensuring tiered confirmation and deadzone-gated anticipation hold
    ok = (
        decision["fixed_2frame"]["idle_2frame_false_triggers_60s"] == 39
        and decision["responsive"]["idle_2frame_false_triggers_60s"] == 0
        and decision["responsive"]["confirm_latency_ms_p95"]
        < decision["classic"]["confirm_latency_ms_p95"]
        and pointer["predict_30ms"]["rest_jitter_std"] < pointer["raw"]["rest_jitter_std"] * 0.75
        and pointer["predict_30ms"]["subframe_lag_ms"] < pointer["one_euro"]["subframe_lag_ms"]
        and pointer["predict_30ms"]["stop_overshoot_max"]
        < pointer["predict_60ms"]["stop_overshoot_max"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
