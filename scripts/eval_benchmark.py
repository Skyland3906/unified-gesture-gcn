"""CLI runner for the Unified Gesture GCN quantitative benchmark & defense report generator.

Usage:
    python scripts/eval_benchmark.py
    python scripts/eval_benchmark.py --interference-sec 120 --samples-per-class 20 --out-dir docs/benchmarks
    python scripts/eval_benchmark.py --real-clips data/custom_gestures.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gesture_gcn.evaluation.benchmark import render_markdown_report, run_full_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible quantitative evaluation (false triggers, latency, multi-distance accuracy)."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "unified_gesture_gcn.pt",
        help="Path to trained checkpoint (.pt).",
    )
    parser.add_argument(
        "--interference-sec",
        type=float,
        default=60.0,
        help="Simulated natural-speech interference stream duration in seconds (default: 60s).",
    )
    parser.add_argument(
        "--latency-iters",
        type=int,
        default=80,
        help="Number of iterations for latency profiling (default: 80).",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=16,
        help="Number of synthetic trials per gesture per distance tier (default: 16).",
    )
    parser.add_argument(
        "--no-ws",
        action="store_true",
        help="Skip FastAPI TestClient WebSocket round-trip measurement.",
    )
    parser.add_argument(
        "--real-clips",
        type=Path,
        default=None,
        help="Optional path to recorded clips JSON (Web Studio format) for real-sample evaluation.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "docs" / "benchmarks",
        help="Output directory for benchmark_results.json and BENCHMARK_REPORT.md.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        print(f"[错误] 未找到模型权重文件: {args.checkpoint}", file=sys.stderr)
        sys.exit(1)

    print("============================================================")
    print("  Unified Gesture GCN - 量化评测套件 (Quantitative Benchmark)")
    print(f"  模型权重   : {args.checkpoint}")
    print(f"  干扰时长   : {args.interference_sec:.0f}s @ 30 FPS")
    print(f"  每类样本数 : {args.samples_per_class} × 3 距离档位 (0.5m / 1.5m / 2.5m)")
    print("============================================================")

    results = run_full_benchmark(
        checkpoint_path=args.checkpoint,
        device=torch.device("cpu"),
        interference_sec=args.interference_sec,
        latency_iters=args.latency_iters,
        samples_per_class=args.samples_per_class,
        include_ws=not args.no_ws,
        real_clips_path=args.real_clips,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "benchmark_results.json"
    md_path = args.out_dir / "BENCHMARK_REPORT.md"

    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md_report = render_markdown_report(results)
    md_path.write_text(md_report, encoding="utf-8")

    ft = results["false_trigger_evaluation"]
    lat = results["latency_evaluation"]
    dist = results["multi_distance_evaluation"]
    print(
        f"\n[1/3] 防误触对比: Baseline {ft['baseline']['false_triggers_per_min']:.2f} 次/分 "
        f"-> Optimized {ft['optimized']['false_triggers_per_min']:.2f} 次/分 "
        f"(↓ {ft['false_trigger_reduction_pct']:.1f}%)"
    )
    print(
        f"[2/3] 延迟统计  : 单手均值 {lat['single_hand_inference']['mean_ms']:.2f} ms "
        f"(P95 {lat['single_hand_inference']['p95_ms']:.2f} ms) | "
        f"双手均值 {lat['dual_hand_inference']['mean_ms']:.2f} ms"
    )
    print(
        "[3/3] 多距离精度: "
        + " | ".join(f"{k}: {v['accuracy_pct']:.1f}%" for k, v in dist.items())
    )
    print(f"\n已生成评测结果:\n  - JSON: {json_path}\n  - 报告: {md_path}")


if __name__ == "__main__":
    main()
