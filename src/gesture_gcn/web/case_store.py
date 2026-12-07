"""Storage, manifest extraction, and validation for teacher-uploaded science teaching cases."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

MAX_CASE_HTML_BYTES = 2 * 1024 * 1024  # 2 MB safety limit

BUILTIN_CASES: list[dict[str, Any]] = [
    {
        "id": "builtin-solar-3d",
        "title": "3D 太阳系与四季昼夜",
        "emoji": "🌌",
        "grade": "小学六年级",
        "subject": "地球与宇宙科学",
        "engine": "threejs",
        "author": "官方标杆案例",
        "version": "2.0.0",
        "summary": "离线 Three.js 真 3D 太阳系与八大行星、小行星带、23.5° 地轴倾角、操场立竿见影与实时月相联动。",
        "tags": ["太阳系", "四季", "昼夜交替", "月相", "3D"],
        "url": "/science?scene=solar",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划切换 3D 行星",
            "adjust": "上下划调节公转流速",
            "zoom": "双手拉开/合拢缩放特写",
            "toggle_play": "握拳/张掌定格与继续",
            "toggle_info": "剪刀手开关科学标注",
            "confirm": "OK 捏合切换至水的三态",
            "reset": "双手握拳→张掌全景复位",
        },
        "created_at": 0,
    },
    {
        "id": "builtin-water-states",
        "title": "水的三态与水分子",
        "emoji": "💧",
        "grade": "小学三年级",
        "subject": "物质科学 · 物态变化",
        "engine": "canvas2d",
        "author": "官方标杆案例",
        "version": "2.0.0",
        "summary": "宏观烧杯结冰膨胀与沸腾气泡变化 + 36 个微观 H₂O 分子六角晶格、弹性碰撞物理模拟及实时温度—时间曲线。",
        "tags": ["三态变化", "水分子", "沸腾", "结冰膨胀", "物态"],
        "url": "/science?scene=water",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划切换冰/水/汽预设",
            "adjust": "上下划隔空升温 / 降温",
            "zoom": "双手拉开放大微观水分子",
            "toggle_play": "握拳/张掌定格分子运动",
            "toggle_info": "剪刀手开关原理卡片",
            "confirm": "OK 捏合切换至太阳系",
            "reset": "双手握拳→张掌复位 25℃",
        },
        "created_at": 0,
    },
    {
        "id": "builtin-microscope-3d",
        "title": "3D 生物光学显微镜实验室",
        "emoji": "🔬",
        "grade": "小学六年级",
        "subject": "生命科学 · 微小世界",
        "engine": "threejs",
        "author": "官方标杆案例",
        "version": "1.0.0",
        "summary": "3D 精密光学显微镜实验台：洋葱表皮细胞、叶片气孔、池塘草履虫与人体血细胞，支持 7 类语义手势与离线 MediaPipe 单手转手调焦/张合变倍及明场/荧光成像切换。",
        "tags": ["显微镜", "洋葱细胞", "气孔", "草履虫", "血细胞", "光学调焦", "3D"],
        "url": "/science?scene=microscope",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划切换 4 种生物玻片",
            "adjust": "上下划旋转准焦螺旋调焦",
            "zoom": "双手拉开/合拢切换 40×~1000×",
            "toggle_play": "握拳/张掌定格活体微观运动",
            "toggle_info": "剪刀手开关细胞标注与原理卡",
            "confirm": "OK 捏合切换明场/荧光显微",
            "reset": "双手握拳→张掌复位默认玻片",
        },
        "created_at": 0,
    },
]

_EXTERNAL_ASSET_RE = re.compile(
    r"""<(?:script|link|img)[^>]+\b(?:src|href)\s*=\s*["']https?://[^"']+["']""",
    re.IGNORECASE,
)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_MANIFEST_ANCHOR_RE = re.compile(
    r"window\.SCIENCE_CASE_MANIFEST\s*=\s*\{",
    re.IGNORECASE,
)


def _slugify(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9\-]+", "-", raw.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:48]


def _extract_balanced_brace_object(text: str, open_brace_idx: int) -> str | None:
    """Extract a `{...}` block starting at `open_brace_idx`, ignoring strings."""
    depth = 0
    in_str: str | None = None
    escaped = False
    for idx in range(open_brace_idx, len(text)):
        ch = text[idx]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'", "`"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx : idx + 1]
    return None


def _parse_js_object_loose(obj_src: str) -> dict[str, Any] | None:
    """Parse a JSON or JS-literal manifest object safely without eval."""
    try:
        parsed = json.loads(obj_src)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    # Strip single-line // comments (outside URLs like http://)
    cleaned = re.sub(r"(?<!:)//[^\n]*", "", obj_src)
    # Quote unquoted JS identifier keys: { foo: 1 } -> { "foo": 1 }
    cleaned = re.sub(r'([{\[,]\s*)([A-Za-z_$][A-Za-z0-9_$]*)(\s*:)', r'\1"\2"\3', cleaned)
    # Remove trailing commas before } or ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def extract_manifest_from_html(html: str) -> dict[str, Any]:
    """Extract `window.SCIENCE_CASE_MANIFEST` from HTML if present."""
    match = _MANIFEST_ANCHOR_RE.search(html)
    if not match:
        return {}
    open_idx = match.end() - 1
    raw_obj = _extract_balanced_brace_object(html, open_idx)
    if not raw_obj:
        return {}
    return _parse_js_object_loose(raw_obj) or {}


def validate_case_html(html: str) -> dict[str, Any]:
    """Inspect HTML for offline-readiness, gesture SDK usage, and rendering engine."""
    warnings: list[str] = []
    gesture_ready = ("GestureControlClient" in html) or ("gesture-sdk.js" in html)
    if not gesture_ready:
        warnings.append("未检测到 GestureControlClient（gesture-sdk.js），将仅支持键鼠交互。")

    external_matches = _EXTERNAL_ASSET_RE.findall(html)
    offline_ready = len(external_matches) == 0
    if not offline_ready:
        warnings.append(f"检测到 {len(external_matches)} 处外部网络资源引用，离线教室可能无法加载。")

    uses_three = ("three.min.js" in html) or ("THREE." in html)
    detected_engine = "threejs" if uses_three else "canvas2d"

    return {
        "gesture_ready": gesture_ready,
        "offline_ready": offline_ready,
        "detected_engine": detected_engine,
        "warnings": warnings,
    }


def build_ai_prompt_template(topic: str, grade: str = "小学科学") -> str:
    """Generate a ready-to-copy prompt for teachers to ask any AI to build an uploadable case."""
    clean_topic = topic.strip() or "小学四年级《简单电路与串并联》"
    clean_grade = grade.strip() or "小学科学"
    return f"""请你作为一名资深小学科学教具前端工程师，帮我制作一个【可直接上传到小学科学手势互动平台】的单文件 HTML 交互教学案例。

- 课程主题：{clean_topic}
- 适用年级：{clean_grade}

请严格遵守以下规范（ScienceCase v1.0）：
1. **100% 离线单文件 HTML**：禁止引入任何外部 CDN、网络图片或外部音频文件。
   - 若为 2D 物理/实验模型，直接使用高分屏 HTML5 Canvas 2D；
   - 若为 3D 空间模型，引入本地 `/static/vendor/three.min.js` 并用 Canvas 程序化生成材质。
2. **接入统一手势交互 SDK**：引入 `<script src="/static/gesture-sdk.js"></script>`，实例化 `new GestureControlClient({{ enableKeyboardFallback: true }})`，完整映射 7 类语义动作：
   - `navigate`（左右划）：切换 3~4 个核心教学预设状态
   - `adjust`（上下划）：连续调节最核心的物理参数
   - `zoom`（双手拉开/合拢）：放大观察局部细节或微观原理
   - `toggle_play`（握拳/张掌）：定格或继续动态模拟
   - `toggle_info`（剪刀手）：开关科学标注与右侧知识卡片
   - `confirm`（OK 捏合）：切换实验模式或触发关键开关
   - `reset`（双手握拳→张掌）：一键复位初始状态
3. **教学精致度要求**：
   - 深空玻璃拟态 UI（支持 `F` 键投影纯净模式），提供至少 1 个实时科学数据联动小窗（如曲线图、仪表盘或对比示意图）。
   - 提供 2 个「🎯 课堂互动闯关」手势任务（横幅堆叠在左上角预设栏下方，不遮挡画布），并内建 Web Audio API 轻量拟真音效（可静音）。
4. **必须声明平台清单元数据** `window.SCIENCE_CASE_MANIFEST = {{ schemaVersion: "1.0", id: "...", title: "...", emoji: "...", grade: "{clean_grade}", subject: "...", engine: "canvas2d", author: "AI + 教师", version: "1.0.0", offlineReady: true, tags: [...], summary: "...", gestures: {{ navigate: "...", adjust: "...", zoom: "...", toggle_play: "...", toggle_info: "...", confirm: "...", reset: "..." }} }};`

请直接输出完整的单文件 HTML 代码，我保存为 `.html` 后将直接上传到平台运行。"""


class TeachingCaseStore:
    """Disk-backed registry for built-in flagship cases + teacher-uploaded HTML cases."""

    def __init__(self, cases_dir: Path) -> None:
        self.cases_dir = Path(cases_dir)
        self.index_path = self.cases_dir / "index.json"
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self._uploaded: list[dict[str, Any]] = self._load_index()

    def _load_index(self) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict) and item.get("id")]
        except Exception:
            pass
        return []

    def _save_index(self) -> None:
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(self._uploaded, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_cases(
        self,
        query: str = "",
        engine: str = "",
        source: str = "",
    ) -> list[dict[str, Any]]:
        combined = [*BUILTIN_CASES, *reversed(self._uploaded)]
        q = query.strip().lower()
        eng = engine.strip().lower()
        src = source.strip().lower()

        result: list[dict[str, Any]] = []
        for item in combined:
            if eng and item.get("engine", "").lower() != eng:
                continue
            if src == "builtin" and not item.get("builtin"):
                continue
            if src == "uploaded" and item.get("builtin"):
                continue
            if q:
                haystack = " ".join(
                    [
                        str(item.get("title", "")),
                        str(item.get("grade", "")),
                        str(item.get("subject", "")),
                        str(item.get("summary", "")),
                        str(item.get("author", "")),
                        " ".join(item.get("tags", [])),
                    ]
                ).lower()
                if q not in haystack:
                    continue
            result.append(item)
        return result

    def save_uploaded_case(
        self,
        html: str,
        filename: str = "custom_case.html",
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_bytes = html.encode("utf-8")
        if len(raw_bytes) == 0:
            raise ValueError("上传的 HTML 内容不能为空。")
        if len(raw_bytes) > MAX_CASE_HTML_BYTES:
            raise ValueError("文件体积超过 2 MB 限制。")
        if "<html" not in html.lower() and "<canvas" not in html.lower() and "<script" not in html.lower():
            raise ValueError("上传文件不像有效的 HTML 教学案例页面。")

        ov = overrides or {}
        manifest = extract_manifest_from_html(html)
        checks = validate_case_html(html)

        title_match = _TITLE_RE.search(html)
        fallback_title = (
            title_match.group(1).strip() if title_match else Path(filename).stem
        ) or "未命名教学案例"

        title = str(ov.get("title") or manifest.get("title") or fallback_title).strip()[:64]
        emoji = str(ov.get("emoji") or manifest.get("emoji") or "🔬").strip()[:8]
        grade = str(ov.get("grade") or manifest.get("grade") or "小学科学").strip()[:32]
        subject = str(ov.get("subject") or manifest.get("subject") or "综合科学").strip()[:40]
        author = str(ov.get("author") or manifest.get("author") or "科学教师").strip()[:32]
        summary = str(
            ov.get("summary")
            or manifest.get("summary")
            or "教师通过 AI 生成并上传的手势互动科学教学案例。"
        ).strip()[:240]
        engine = str(ov.get("engine") or manifest.get("engine") or checks["detected_engine"]).lower()
        if engine not in ("canvas2d", "threejs"):
            engine = checks["detected_engine"]

        raw_tags = ov.get("tags") if ov.get("tags") is not None else manifest.get("tags", [])
        if isinstance(raw_tags, str):
            tags = [t.strip() for t in re.split(r"[,，、\s]+", raw_tags) if t.strip()][:8]
        elif isinstance(raw_tags, list):
            tags = [str(t).strip() for t in raw_tags if str(t).strip()][:8]
        else:
            tags = []

        gestures = manifest.get("gestures")
        if not isinstance(gestures, dict):
            gestures = {}

        base_slug = _slugify(str(manifest.get("id") or Path(filename).stem or "case"))
        if not base_slug or base_slug.startswith("builtin-"):
            base_slug = f"case-{int(time.time())}"

        existing_ids = {c["id"] for c in BUILTIN_CASES} | {c["id"] for c in self._uploaded}
        case_id = base_slug
        suffix = 2
        while case_id in existing_ids:
            case_id = f"{base_slug}-{suffix}"
            suffix += 1

        html_path = self.cases_dir / f"{case_id}.html"
        html_path.write_text(html, encoding="utf-8")

        record: dict[str, Any] = {
            "id": case_id,
            "title": title,
            "emoji": emoji,
            "grade": grade,
            "subject": subject,
            "engine": engine,
            "author": author,
            "version": str(manifest.get("version") or "1.0.0")[:16],
            "summary": summary,
            "tags": tags,
            "url": f"/cases/{case_id}",
            "builtin": False,
            "offline_ready": checks["offline_ready"],
            "gesture_ready": checks["gesture_ready"],
            "warnings": checks["warnings"],
            "gestures": gestures,
            "has_manifest": bool(manifest),
            "size_kb": round(len(raw_bytes) / 1024, 1),
            "created_at": int(time.time()),
        }
        self._uploaded.append(record)
        self._save_index()
        return record

    def get_uploaded_html_path(self, case_id: str) -> Path | None:
        safe_id = _slugify(case_id)
        if not safe_id or safe_id != case_id:
            return None
        path = (self.cases_dir / f"{safe_id}.html").resolve()
        if path.parent != self.cases_dir.resolve() or not path.exists():
            return None
        return path

    def delete_case(self, case_id: str) -> bool:
        for i, item in enumerate(self._uploaded):
            if item.get("id") == case_id:
                self._uploaded.pop(i)
                self._save_index()
                html_path = self.cases_dir / f"{case_id}.html"
                if html_path.exists():
                    html_path.unlink()
                return True
        return False
