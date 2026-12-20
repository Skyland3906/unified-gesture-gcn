"""Tests for the Teacher Science Case Platform (case_store + FastAPI endpoints)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from gesture_gcn.web.app import create_app
from gesture_gcn.web.case_store import (
    TeachingCaseStore,
    build_ai_prompt_template,
    extract_manifest_from_html,
    validate_case_html,
)

SAMPLE_CASE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head><title>简单电路与串并联</title></head>
<body>
  <canvas id="c"></canvas>
  <script src="/static/gesture-sdk.js"></script>
  <script>
    window.SCIENCE_CASE_MANIFEST = {
      schemaVersion: "1.0",
      id: "simple-circuit",
      title: "简单电路与串并联",
      emoji: "⚡",
      grade: "小学四年级",
      subject: "物质科学 · 电学",
      engine: "canvas2d",
      author: "李老师",
      version: "1.0.0",
      tags: ["电路", "串联", "并联"],
      summary: "隔空控制开关通断与电源电压，观察串联与并联亮度变化。",
      gestures: {
        navigate: "切换串联/并联",
        adjust: "调节电压",
      },
    };
    const ctrl = new window.GestureControlClient();
  </script>
</body>
</html>
"""


def test_extract_manifest_and_validate() -> None:
    manifest = extract_manifest_from_html(SAMPLE_CASE_HTML)
    assert manifest["id"] == "simple-circuit"
    assert manifest["title"] == "简单电路与串并联"
    assert manifest["emoji"] == "⚡"
    assert manifest["tags"] == ["电路", "串联", "并联"]

    checks = validate_case_html(SAMPLE_CASE_HTML)
    assert checks["gesture_ready"] is True
    assert checks["offline_ready"] is True
    assert checks["detected_engine"] == "canvas2d"
    assert checks["warnings"] == []


def test_validate_detects_external_cdn_and_threejs() -> None:
    html = """<html><body>
      <script src="https://cdn.example.com/lib.js"></script>
      <script src="/static/vendor/three.min.js"></script>
    </body></html>"""
    checks = validate_case_html(html)
    assert checks["offline_ready"] is False
    assert checks["gesture_ready"] is False
    assert checks["detected_engine"] == "threejs"
    assert len(checks["warnings"]) == 2


def test_store_crud_and_deduplication(tmp_path: Path) -> None:
    store = TeachingCaseStore(tmp_path / "cases")
    initial = store.list_cases()
    # 7 个官方内置案例：太阳系、水的三态、3D 生物光学显微镜、光的反射与折射、
    # 单摆、凸透镜成像、简单电路与串并联
    assert len(initial) == 7
    assert all(c["builtin"] for c in initial)
    assert [c["id"] for c in initial] == [
        "builtin-solar-3d",
        "builtin-water-states",
        "builtin-microscope-3d",
        "builtin-light-optics",
        "builtin-pendulum",
        "builtin-convex-lens",
        "builtin-simple-circuit",
    ]
    # 每个内置案例都应声明全部 8 类语义手势（含 v1.1 新增的 fine_tune）
    for case in initial:
        assert set(case["gestures"]) == {
            "navigate",
            "adjust",
            "zoom",
            "fine_tune",
            "toggle_play",
            "toggle_info",
            "confirm",
            "reset",
        }

    rec1 = store.save_uploaded_case(SAMPLE_CASE_HTML, filename="circuit.html")
    assert rec1["id"] == "simple-circuit"
    assert rec1["builtin"] is False
    assert rec1["url"] == "/cases/simple-circuit"

    # Uploading a duplicate id auto-suffixes cleanly
    rec2 = store.save_uploaded_case(SAMPLE_CASE_HTML, filename="circuit.html")
    assert rec2["id"] == "simple-circuit-2"

    # Search & filters
    assert len(store.list_cases(source="uploaded")) == 2
    assert len(store.list_cases(query="李老师")) == 2
    # threejs 引擎案例：太阳系 + 3D 显微镜
    threejs_ids = {c["id"] for c in store.list_cases(engine="threejs")}
    assert threejs_ids == {"builtin-solar-3d", "builtin-microscope-3d"}

    # Delete
    assert store.delete_case("simple-circuit") is True
    assert store.get_uploaded_html_path("simple-circuit") is None
    assert store.delete_case("non-existent") is False


def test_prompt_template_contains_topic_and_manifest() -> None:
    prompt = build_ai_prompt_template("杠杆与滑轮", "小学六年级")
    assert "杠杆与滑轮" in prompt
    assert "小学六年级" in prompt
    assert "SCIENCE_CASE_MANIFEST" in prompt
    assert "GestureControlClient" in prompt
    assert "fine_tune" in prompt
    assert 'schemaVersion: "1.1"' in prompt


def test_cases_platform_api_endpoints(tmp_path: Path) -> None:
    app = create_app(cases_dir=tmp_path / "cases")
    client = TestClient(app)

    # Hub page loads and maps all 8 semantic gestures (including fine_tune)
    r_hub = client.get("/cases")
    assert r_hub.status_code == 200
    assert "教师科学案例共享平台" in r_hub.text
    assert 'fine_tune: "👉👈 前推/后拉"' in r_hub.text

    # List built-in cases
    r_list = client.get("/api/cases")
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 7

    # Unified /science lab keeps single-button scene switcher, embedded microscope, v1.1 fine_tune, and records panel
    r_science = client.get("/science")
    assert r_science.status_code == 200
    assert "btnSwitchScene" in r_science.text
    assert "microscopeFrame" in r_science.text
    assert 'ctrl.on("fine_tune"' in r_science.text
    assert "scienceRecordBox" in r_science.text
    assert "btnExportRecords" in r_science.text
    assert "season.angle * 180" in r_science.text
    assert "solar.angles[3].toFixed(1)" not in r_science.text

    # 显微镜案例应可通过 /microscope 路由访问，且静态页与圆角路径正常
    ids = {c["id"] for c in r_list.json()["cases"]}
    assert "builtin-microscope-3d" in ids
    r_micro = client.get("/microscope")
    assert r_micro.status_code == 200
    assert "3D 生物光学显微镜实验室" in r_micro.text
    assert "g.lineTo(x, y + cr);" in r_micro.text
    assert "g.lineTo(x + cr, y);" not in r_micro.text
    micro_manifest = extract_manifest_from_html(r_micro.text)
    assert micro_manifest["id"] == "builtin-microscope-3d"
    assert micro_manifest["engine"] == "threejs"
    micro_checks = validate_case_html(r_micro.text)
    assert micro_checks["offline_ready"] is True
    assert micro_checks["gesture_ready"] is True
    assert micro_checks["warnings"] == []

    # 光的反射与折射案例应可通过 /optics 路由访问，且全反射粒子沿真实反射光线方向喷发
    assert "builtin-light-optics" in ids
    r_optics = client.get("/optics")
    assert r_optics.status_code == 200
    assert "光的反射与折射" in r_optics.text
    assert "Math.atan2(geo.reflected.y, geo.reflected.x)" in r_optics.text
    assert "dir: -Math.PI * 0.25" not in r_optics.text

    # 单摆案例应可通过 /pendulum 路由访问
    assert "builtin-pendulum" in ids
    r_pendulum = client.get("/pendulum")
    assert r_pendulum.status_code == 200
    assert "单摆的秘密" in r_pendulum.text

    # 凸透镜成像案例应可通过 /lens 路由访问
    assert "builtin-convex-lens" in ids
    r_lens = client.get("/lens")
    assert r_lens.status_code == 200
    assert "凸透镜成像" in r_lens.text

    # 简单电路与串并联案例应可通过 /circuit 路由访问，且完整符合 ScienceCase v1.1
    assert "builtin-simple-circuit" in ids
    r_circuit = client.get("/circuit")
    assert r_circuit.status_code == 200
    assert "简单电路与串并联" in r_circuit.text
    circuit_manifest = extract_manifest_from_html(r_circuit.text)
    assert circuit_manifest["id"] == "builtin-simple-circuit"
    assert circuit_manifest["schemaVersion"] == "1.1"
    assert len(circuit_manifest["gestures"]) == 8
    circuit_checks = validate_case_html(r_circuit.text)
    assert circuit_checks["offline_ready"] is True
    assert circuit_checks["gesture_ready"] is True
    assert circuit_checks["warnings"] == []

    # 所有独立 2D 实验室均通过共享 science-kit.js 对齐 UTF-8 BOM CSV 实验记录导出能力
    r_kit = client.get("/static/science-kit.js")
    assert r_kit.status_code == 200
    assert "text/csv;charset=utf-8" in r_kit.text
    assert "\\uFEFF" in r_kit.text
    for lab_route, resp in (
        ("/optics", r_optics),
        ("/pendulum", r_pendulum),
        ("/lens", r_lens),
        ("/circuit", r_circuit),
    ):
        assert "/static/science-kit.js" in resp.text, lab_route
        assert "btnExportRecords" in resp.text, lab_route
        assert "function exportRecords()" in resp.text, lab_route
        assert "ScienceKit.downloadCsv" in resp.text, lab_route

    # Prompt generator API
    r_prompt = client.get("/api/cases/prompt-template", params={"topic": "光的反射", "grade": "小学五年级"})
    assert r_prompt.status_code == 200
    assert "光的反射" in r_prompt.json()["prompt"]

    # Upload case
    r_up = client.post(
        "/api/cases/upload",
        json={"filename": "simple_circuit.html", "html": SAMPLE_CASE_HTML},
    )
    assert r_up.status_code == 200
    created = r_up.json()["case"]
    assert created["id"] == "simple-circuit"
    assert created["gesture_ready"] is True
    assert created["offline_ready"] is True

    # Serve uploaded case HTML directly
    r_serve = client.get("/cases/simple-circuit")
    assert r_serve.status_code == 200
    assert "简单电路与串并联" in r_serve.text

    # Built-in protection
    r_del_builtin = client.delete("/api/cases/builtin-solar-3d")
    assert r_del_builtin.status_code == 400
    assert client.delete("/api/cases/builtin-microscope-3d").status_code == 400
    assert client.delete("/api/cases/builtin-simple-circuit").status_code == 400

    # Delete uploaded case
    r_del = client.delete("/api/cases/simple-circuit")
    assert r_del.status_code == 200
    assert client.get("/cases/simple-circuit").status_code == 404


def test_uploaded_case_served_in_opaque_origin_sandbox(tmp_path: Path) -> None:
    """上传案例与主站同源隔离：不给 allow-same-origin，案例页运行在不透明源里。"""
    app = create_app(cases_dir=tmp_path / "cases")
    client = TestClient(app)
    assert (
        client.post(
            "/api/cases/upload",
            json={"filename": "simple_circuit.html", "html": SAMPLE_CASE_HTML},
        ).status_code
        == 200
    )

    r = client.get("/cases/simple-circuit")
    assert r.status_code == 200
    csp = r.headers["content-security-policy"]
    assert "sandbox" in csp
    # 关键：不给 allow-same-origin，案例页无法读取本站 API 响应、localStorage 与 cookie
    assert "allow-same-origin" not in csp
    # 单文件案例仍需脚本、CSV 下载与「返回案例广场」导航
    for token in ("allow-scripts", "allow-downloads", "allow-top-navigation-by-user-activation"):
        assert token in csp
    # 顶层导航必须限定为用户激活：裸的 allow-top-navigation 会让案例脚本在无任何
    # 用户操作时把顶层窗口跳到任意 URL。
    assert "allow-top-navigation " not in csp + " "
    assert not csp.rstrip().endswith("allow-top-navigation")

    # 内置案例页不受沙箱限制，仍在主站源下运行
    assert "content-security-policy" not in client.get("/science").headers


def test_science_dock_adjust_hint_is_state_aware() -> None:
    """手势坞「上下划」文案按状态生成，不再是含糊的「流速 / 地球节气」。"""
    app = create_app()
    client = TestClient(app)
    r = client.get("/science")
    assert r.status_code == 200
    assert "流速 / 地球节气" not in r.text
    assert "function solarAdjustHint()" in r.text
    assert "function syncDockHint()" in r.text
    assert "拨地球节气 ±15° (↑/↓)" in r.text
    assert "调公转流速 ±0.4x (↑/↓)" in r.text
    # selectPlanet -> syncUI -> syncDockHint：切换聚焦星球时文案即时刷新
    assert "syncDockHint();" in r.text

