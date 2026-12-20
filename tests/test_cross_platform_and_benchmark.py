"""Tests for cross-platform controller/overlay enhancements, preflight self-check, and benchmark suite."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch

from gesture_gcn.evaluation.benchmark import (
    DISTANCE_TIERS,
    render_markdown_report,
    run_full_benchmark,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str) -> Any:
    script_path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pc_controller_cross_platform_presentation_apps() -> None:
    pc = _load_script_module("pc_controller_test_mod", "scripts/pc_controller.py")

    # Function keys F1-F12 exist on both platforms
    for i in range(1, 13):
        assert f"f{i}" in pc.VK_MAP
        assert f"f{i}" in pc.MAC_KEYCODE_MAP

    # Windows PowerPoint & WPS profiles
    win_ppt = pc.create_executor(dry_run=True, platform_name="win32", presentation_app="powerpoint")
    assert "PPT" in win_ppt.execute({"action": "ppt_start"})
    assert "Shift+F5" in win_ppt.execute({"action": "ppt_current"})
    assert "黑屏" in win_ppt.execute({"action": "ppt_black_screen"})
    assert "白屏" in win_ppt.execute({"action": "ppt_white_screen"})

    win_wps = pc.create_executor(dry_run=True, platform_name="win32", presentation_app="wps")
    assert "WPS" in win_wps.execute({"action": "ppt_start"})
    assert "退出" in win_wps.execute({"action": "ppt_toggle_show"})
    assert "WPS" in win_wps.execute({"action": "ppt_toggle_show"})

    # macOS Keynote, WPS, and PowerPoint profiles
    mac_kn = pc.create_executor(dry_run=True, platform_name="darwin", presentation_app="keynote")
    assert "Keynote" in mac_kn.execute({"action": "ppt_start"})
    assert "退出" in mac_kn.execute({"action": "ppt_toggle_show"})
    assert "Keynote" in mac_kn.execute({"action": "ppt_toggle_show"})

    mac_wps = pc.create_executor(dry_run=True, platform_name="darwin", presentation_app="wps")
    assert "WPS" in mac_wps.execute({"action": "ppt_start"})
    assert "WPS" in mac_wps.execute({"action": "ppt_current"})

    mac_ppt = pc.create_executor(dry_run=True, platform_name="darwin", presentation_app="powerpoint")
    assert "Cmd+Shift+Return" in mac_ppt.execute({"action": "ppt_start"})
    assert "Cmd+Return" in mac_ppt.execute({"action": "ppt_current"})


def test_overlay_win32_helpers_safe_and_polygon() -> None:
    ov = _load_script_module("gesture_overlay_test_mod", "scripts/gesture_overlay.py")
    assert ov._enforce_win32_topmost(0) is False
    poly_l = ov.build_semicircle_liquid_polygon(96.0, 96.0, 80.0, "Left", 0.75, 0.3)
    poly_r = ov.build_semicircle_liquid_polygon(96.0, 96.0, 80.0, "Right", 0.60, 1.2)
    assert len(poly_l) >= 10
    assert len(poly_r) >= 10


def test_preflight_check_and_launchers() -> None:
    pf = _load_script_module("preflight_check_test_mod", "scripts/preflight_check.py")

    for plat in ("darwin", "win32"):
        summary = pf.run_preflight(project_root=PROJECT_ROOT, port=18999, platform_name=plat)
        assert summary["platform"] == plat
        assert isinstance(summary["checks"], list) and len(summary["checks"]) >= 6
        assert summary["ok"] is True
        report = pf.format_report(summary)
        assert "Preflight Check" in report

    # One-click full demo launchers exist for both platforms and wire up preflight_check.py
    mac_all = PROJECT_ROOT / "launchers" / "macos" / "start_all.sh"
    win_all = PROJECT_ROOT / "launchers" / "windows" / "start_all.bat"
    assert mac_all.is_file()
    assert win_all.is_file()
    assert "preflight_check.py" in mac_all.read_text(encoding="utf-8")
    assert "preflight_check.py" in win_all.read_text(encoding="utf-8")


def test_run_web_defaults_to_loopback_host(monkeypatch: Any) -> None:
    run_web = _load_script_module("run_web_test_mod", "scripts/run_web.py")

    monkeypatch.setattr(sys, "argv", ["run_web.py"])
    args = run_web.parse_args()
    # 摄像头画面与无鉴权 API 默认只对本机开放
    assert args.host == "127.0.0.1"
    assert args.port == 8000

    # 显式传参仍可对外监听（Docker / 局域网演示）
    monkeypatch.setattr(sys, "argv", ["run_web.py", "--host", "0.0.0.0"])
    assert run_web.parse_args().host == "0.0.0.0"


def test_quantitative_benchmark_and_markdown_report() -> None:
    ckpt = PROJECT_ROOT / "checkpoints" / "unified_gesture_gcn.pt"
    assert ckpt.is_file()

    results = run_full_benchmark(
        checkpoint_path=ckpt,
        device=torch.device("cpu"),
        interference_sec=3.0,
        latency_iters=6,
        samples_per_class=2,
        include_ws=False,
    )
    ft = results["false_trigger_evaluation"]
    assert ft["optimized"]["false_triggers_per_min"] <= ft["baseline"]["false_triggers_per_min"]

    lat = results["latency_evaluation"]
    assert lat["single_hand_inference"]["mean_ms"] > 0.0
    assert lat["dual_hand_inference"]["mean_ms"] > 0.0
    assert lat["event_engine"]["samples"] == 6

    dist = results["multi_distance_evaluation"]
    assert set(dist.keys()) == set(DISTANCE_TIERS.keys())
    for tier in DISTANCE_TIERS:
        assert 0.0 <= dist[tier]["accuracy_pct"] <= 100.0

    md = render_markdown_report(results)
    assert "防误触能力对比" in md
    assert "端到端响应延迟拆解" in md
    assert "不同演示距离识别准确率" in md
    assert "决策层置信度分档确认与毛刺抑制对比" in md
    assert "连续指针 1€ 滤波与速度前瞻" in md
    assert results["decision_tier_evaluation"]["responsive"]["idle_2frame_false_triggers_60s"] == 0
    assert (
        results["pointer_anticipation_evaluation"]["predict_30ms"]["subframe_lag_ms"]
        < results["pointer_anticipation_evaluation"]["one_euro"]["subframe_lag_ms"]
    )


def test_github_actions_ci_workflow_is_valid_and_complete() -> None:
    import yaml

    ci_path = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    raw_text = ci_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    assert isinstance(parsed, dict) and "jobs" in parsed
    assert "python-tests-and-probes" in parsed["jobs"]
    assert "frontend-node-tests" in parsed["jobs"]
    for required_cmd in (
        "ruff check src scripts tests",
        "pytest -q",
        "benchmark_baseline.py",
        "classroom.test.cjs",
        "replay-score.test.mjs",
        "studio_vision.test.cjs",
        "pointer_sdk.cjs",
        "gesture_sdk_keys.cjs",
        "science_records.cjs",
    ):
        assert required_cmd in raw_text, f"Missing CI step: {required_cmd}"


def test_controller_pairs_frame_and_key_timestamps() -> None:
    pc = _load_script_module("pc_controller_timings", "scripts/pc_controller.py")
    event = {"frame_ts_ms": 9900, "timestamp": 10}
    assert pc.action_timings(event, 3, 10020) == {
        "frame_to_key": 120, "event_to_key": 20, "actuation": 3
    }
    assert pc.action_timings({}, 3, 10020) == {"actuation": 3}
    assert "frame_to_key" not in pc.action_timings(event, 3, 9890)
