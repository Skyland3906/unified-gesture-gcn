"""Storage, manifest extraction, and validation for teacher-uploaded science teaching cases."""

from __future__ import annotations

import base64
import io
import json
import re
import time
import zipfile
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
        "version": "2.1.0",
        "summary": "离线 Three.js 真 3D 太阳系与八大行星、小行星带、23.5° 地轴倾角、操场立竿见影与实时月相联动。",
        "tags": ["太阳系", "四季", "昼夜交替", "月相", "3D"],
        "url": "/science?scene=solar",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划切换 3D 行星",
            "adjust": "上下划调节公转流速（聚焦地球时 ±15° 精调节气）",
            "zoom": "双手拉开/合拢缩放特写",
            "fine_tune": "大拇指上/下（👍/👎）环绕观察视角（±18°）",
            "toggle_play": "握拳/张掌定格与继续",
            "toggle_info": "剪刀手开关科学标注",
            "confirm": "OK 捏合在地球轨道标记节气观察点",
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
        "version": "2.1.0",
        "summary": "宏观烧杯结冰膨胀与沸腾气泡变化 + 36 个微观 H₂O 分子六角晶格、弹性碰撞物理模拟及实时温度—时间曲线。",
        "tags": ["三态变化", "水分子", "沸腾", "结冰膨胀", "物态"],
        "url": "/science?scene=water",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划切换宏观 / 微观 / 温度曲线三视图",
            "adjust": "上下划 ±5℃ 升温/降温（0℃/100℃ 相变软停）",
            "zoom": "双手拉开/合拢缩放微观水分子",
            "fine_tune": "大拇指上/下（👍/👎）切换时间流速（0.25x / 1x / 4x）",
            "toggle_play": "握拳/张掌定格分子运动",
            "toggle_info": "剪刀手开关原理卡片",
            "confirm": "OK 捏合在温度曲线记录实验点",
            "reset": "双手握拳→张掌复位默认状态",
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
        "version": "2.0.0",
        "summary": (
            "全 3D 机械联动光学显微镜实体模型 + 实时目镜活体成像：旋转粗/细准焦螺旋驱动载物台升降、"
            "转动转换器切换 4×/10×/40×/100× DIN 色环物镜，观察洋葱表皮细胞、叶片气孔、池塘草履虫与人体血细胞。"
        ),
        "tags": ["显微镜", "洋葱细胞", "气孔", "草履虫", "血细胞", "光学调焦", "3D"],
        "url": "/science?scene=microscope",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划切换 4 种生物玻片",
            "adjust": "上下划旋转粗准焦螺旋升降载物台",
            "zoom": "双手拉开/合拢转动转换器换物镜",
            "fine_tune": "大拇指上/下（👍/👎）微调细准焦螺旋，精确对焦",
            "toggle_play": "握拳/张掌定格活体微观运动",
            "toggle_info": "剪刀手开关构造标注与原理卡",
            "confirm": "OK 捏合切换明场/荧光照明",
            "reset": "双手握拳→张掌复位默认状态",
        },
        "created_at": 0,
    },
    {
        "id": "builtin-light-optics",
        "title": "光的反射与折射光学实验室",
        "emoji": "🔭",
        "grade": "小学六年级 / 初中物理",
        "subject": "物质科学 · 光现象",
        "engine": "canvas2d",
        "author": "官方标杆案例",
        "version": "1.0.0",
        "summary": (
            "两种透明介质的水平分界面 + 实时入射/反射/折射三条光线：左右划调入射角、上下划切换水/玻璃/钻石、"
            "大拇指上/下反转光路验证可逆性、临界角自动软停、越过临界角自然发生全反射。"
        ),
        "tags": ["反射", "折射", "斯涅耳定律", "临界角", "全反射", "光路可逆"],
        "url": "/optics",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划调整入射角（每次 5°，0°～89°）",
            "adjust": "上下划切换下方介质（水 / 玻璃 / 钻石）",
            "fine_tune": "大拇指上/下（👍/👎）反转光路方向（空气→介质 / 介质→空气）",
            "zoom": "双手拉开/合拢缩放分界面观察视野",
            "toggle_play": "握拳/张掌定格与继续光线传播",
            "toggle_info": "剪刀手显示/隐藏科学标注",
            "confirm": "OK 捏合记录当前实验结果",
            "reset": "双手握拳→张掌恢复默认状态（记录保留）",
        },
        "created_at": 0,
    },
    {
        "id": "builtin-pendulum",
        "title": "单摆的秘密",
        "emoji": "🕰️",
        "grade": "小学五年级",
        "subject": "物质科学 · 运动与力",
        "engine": "canvas2d",
        "author": "官方标杆案例",
        "version": "1.0.0",
        "summary": (
            "侧视实验台 + 真实单摆数值积分：左右划调摆长、上下划换摆球质量、大拇指上/下调释放摆幅，"
            "自动测量 10 次全振动求平均周期，用控制变量法验证“周期只跟摆长有关、与质量无关”。"
        ),
        "tags": ["单摆", "周期", "摆长", "控制变量", "运动与力"],
        "url": "/pendulum",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划缩短 / 增大摆长（每次 10 cm，20～100 cm）",
            "adjust": "上下划增大 / 减小摆球质量（50 / 100 / 200 g）",
            "fine_tune": "大拇指上/下（👍/👎）增大 / 减小释放摆幅（每次 5°，5°～30°）",
            "zoom": "双手拉开 / 合拢缩放实验台观察视野",
            "toggle_play": "握拳 / 张掌定格与继续摆动",
            "toggle_info": "剪刀手显示 / 隐藏角度盘、周期公式与标注",
            "confirm": "OK 捏合记录当前实验数据",
            "reset": "双手握拳→张掌恢复默认状态（记录保留）",
        },
        "created_at": 0,
    },
    {
        "id": "builtin-convex-lens",
        "title": "凸透镜成像",
        "emoji": "🔍",
        "grade": "小学六年级 / 初中物理",
        "subject": "物质科学 · 光现象",
        "engine": "canvas2d",
        "author": "官方标杆案例",
        "version": "1.0.0",
        "summary": (
            "水平光具座 + 薄透镜成像：左右划移动蜡烛调物距、上下划切换焦距、大拇指上/下移动光屏对焦，"
            "三条典型光线严格交于公式像点，F/2F 与清晰像距自动软停，观察实像、虚像与五种成像区间。"
        ),
        "tags": ["凸透镜", "焦距", "物距", "像距", "放大率", "实像", "虚像"],
        "url": "/lens",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划移动蜡烛（物距 ∓5 cm，5～60 cm，F/2F 自动软停）",
            "adjust": "上下划切换焦距（5 / 10 / 15 cm）",
            "fine_tune": "大拇指上/下（👍/👎）移动光屏（跨过清晰像距时自动软停）",
            "zoom": "双手拉开 / 合拢缩放光具座观察视野",
            "toggle_play": "握拳 / 张掌定格与继续烛光与光路动画",
            "toggle_info": "剪刀手显示 / 隐藏主光轴刻度、F/2F 与光线名称",
            "confirm": "OK 捏合记录当前成像结果",
            "reset": "双手握拳→张掌恢复默认状态（记录保留）",
        },
        "created_at": 0,
    },
    {
        "id": "builtin-simple-circuit",
        "title": "简单电路与串并联实验室",
        "emoji": "⚡",
        "grade": "小学四年级 / 初中物理",
        "subject": "物质科学 · 电路与欧姆定律",
        "engine": "canvas2d",
        "author": "官方标杆案例",
        "version": "1.1.0",
        "summary": (
            "基于基尔霍夫与欧姆定律实时解算串联双灯、并联独立支路、5 种导体/绝缘体测试及短路保险丝熔断保护，"
            "联动指针式电流/电压表与微观自由电子定向漂移。"
        ),
        "tags": ["简单电路", "串联", "并联", "导体与绝缘体", "短路保护", "欧姆定律"],
        "url": "/circuit",
        "builtin": True,
        "offline_ready": True,
        "gesture_ready": True,
        "warnings": [],
        "gestures": {
            "navigate": "左右划切换 4 大教学电路（串联 / 并联 / 导体测试 / 短路保护）",
            "adjust": "上下划增减干电池节数（1.5V / 3.0V / 4.5V / 6.0V）",
            "fine_tune": "大拇指上/下（👍/👎）调节滑动变阻器、并联支路开关或待测材料",
            "zoom": "双手拉开/合拢缩放实验台观察灯丝与电子漂移",
            "toggle_play": "握拳/张掌断开或闭合主闸刀开关 S",
            "toggle_info": "剪刀手显示/隐藏电表、电路符号图与知识面板",
            "confirm": "OK 捏合记录当前电压/电流/灯泡功率数据（支持 CSV 导出）",
            "reset": "双手握拳→张掌一键复位默认电路并更换熔断保险丝",
        },
        "created_at": 0,
    },
]

_EXTERNAL_ASSET_RE = re.compile(
    r"""<(?:script|link|img|audio|video|source|iframe)[^>]+\b(?:src|href)\s*=\s*["']https?://[^"']+["']""",
    re.IGNORECASE,
)
_EXTERNAL_CSS_OR_JS_URL_RE = re.compile(
    r"""(?:@import\s+(?:url\()?|\burl\(|\bfetch\(|\bnew\s+WebSocket\(|\bXMLHttpRequest\b[^;]*\.open\(\s*["'][A-Z]+["']\s*,)\s*["']?(?:https?|wss?)://[^"')\s]+""",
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

    external_matches = [
        *_EXTERNAL_ASSET_RE.findall(html),
        *_EXTERNAL_CSS_OR_JS_URL_RE.findall(html),
    ]
    offline_ready = len(external_matches) == 0
    if not offline_ready:
        warnings.append(f"检测到 {len(external_matches)} 处外部网络资源引用，离线教室可能无法加载。")

    uses_three = ("three.min.js" in html) or ("THREE." in html)
    detected_engine = "threejs" if uses_three else "canvas2d"
    pointer_ready = "PointerStreamClient" in html

    return {
        "gesture_ready": gesture_ready,
        "pointer_ready": pointer_ready,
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

请严格遵守以下规范（ScienceCase v1.1）：
1. **100% 离线单文件 HTML**：禁止引入任何外部 CDN、网络图片或外部音频文件。
   - 若为 2D 物理/实验模型，直接使用高分屏 HTML5 Canvas 2D；
   - 若为 3D 空间模型，引入本地 `/static/vendor/three.min.js` 并用 Canvas 程序化生成材质。
2. **接入统一手势交互 SDK**：引入 `<script src="/static/gesture-sdk.js"></script>`，实例化 `new GestureControlClient({{ enableKeyboardFallback: true }})`，完整映射 8 类语义动作：
   - `navigate`（左右划）：切换 3~4 个核心教学预设状态或观察视图
   - `adjust`（上下划）：调节最核心的物理参数（推荐离散步进 + 关键点软停）
   - `zoom`（双手拉开/合拢）：放大观察局部细节或缩小回到全局视图
   - `fine_tune`（大拇指上/下 👍/👎，支持按住连续微调）：独立精细调节（观察视角、时间流速或微调焦距，与缩放解绑）
   - `toggle_play`（握拳/张掌）：定格或继续动态模拟
   - `toggle_info`（剪刀手）：开关科学标注与右侧知识卡片
   - `confirm`（OK 捏合）：案例内确认/记录实验观察点（不跳转其他实验）
   - `reset`（双手握拳→张掌）：一键复位初始状态
   - 连续隔空捏合直拖与数据导出：实例化 `new PointerStreamClient()`（订阅 `/ws/pointer`）响应 `pinchstart` / `drag` / `pinchend`（优先读取速度前瞻坐标 `xa, ya`），并提供 UTF-8 BOM `text/csv;charset=utf-8` 实验记录导出按钮。
   - 推荐复用的本地公共库：可引入 `<script src="/static/science-kit.js"></script>` 直接调用 `ScienceKit.createSoundFX`（程序化音效）、`ScienceKit.createToast`（动作提示）、`ScienceKit.downloadCsv`（UTF-8 BOM CSV 导出）、`ScienceKit.buildDock` / `pulseDock`（八手势坞）、`ScienceKit.createProjectionController`（`F` 键投影纯净模式）与 `ScienceKit.createGestureClient`（离线键盘兜底）。
3. **教学精致度要求**：
   - 深空玻璃拟态 UI（支持 `F` 键投影纯净模式），提供至少 1 个实时科学数据联动小窗（如曲线图、仪表盘或对比示意图）。
   - 提供 2 个以上「🎯 课堂互动闯关」手势任务（横幅堆叠在左上角预设栏下方，不遮挡画布），并内建 Web Audio API 轻量拟真音效（可静音）。
4. **必须声明平台清单元数据** `window.SCIENCE_CASE_MANIFEST = {{ schemaVersion: "1.1", id: "...", title: "...", emoji: "...", grade: "{clean_grade}", subject: "...", engine: "canvas2d", author: "AI + 教师", version: "1.0.0", offlineReady: true, tags: [...], summary: "...", gestures: {{ navigate: "...", adjust: "...", zoom: "...", fine_tune: "...", toggle_play: "...", toggle_info: "...", confirm: "...", reset: "..." }} }};`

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
        except (OSError, ValueError, TypeError):
            return []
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

    def update_case(self, case_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        """Update metadata and/or HTML content of an existing teacher-uploaded case in-place."""
        for item in self._uploaded:
            if item.get("id") != case_id:
                continue
            html_path = self.get_uploaded_html_path(case_id)
            if "html" in updates and updates["html"] is not None:
                new_html = str(updates["html"])
                raw_bytes = new_html.encode("utf-8")
                if len(raw_bytes) == 0:
                    raise ValueError("更新的 HTML 内容不能为空。")
                if len(raw_bytes) > MAX_CASE_HTML_BYTES:
                    raise ValueError("文件体积超过 2 MB 限制。")
                target_path = html_path or (self.cases_dir / f"{case_id}.html")
                target_path.write_text(new_html, encoding="utf-8")
                checks = validate_case_html(new_html)
                manifest = extract_manifest_from_html(new_html)
                item["offline_ready"] = checks["offline_ready"]
                item["gesture_ready"] = checks["gesture_ready"]
                item["warnings"] = checks["warnings"]
                item["size_kb"] = round(len(raw_bytes) / 1024, 1)
                if isinstance(manifest.get("gestures"), dict):
                    item["gestures"] = manifest["gestures"]
            for fld, max_len in (
                ("title", 64),
                ("emoji", 8),
                ("grade", 32),
                ("subject", 40),
                ("author", 32),
                ("summary", 240),
            ):
                if updates.get(fld):
                    item[fld] = str(updates[fld]).strip()[:max_len]
            if updates.get("engine") in ("canvas2d", "threejs"):
                item["engine"] = updates["engine"]
            if updates.get("tags") is not None:
                raw_tags = updates["tags"]
                if isinstance(raw_tags, str):
                    item["tags"] = [
                        t.strip() for t in re.split(r"[,，、\s]+", raw_tags) if t.strip()
                    ][:8]
                elif isinstance(raw_tags, list):
                    item["tags"] = [str(t).strip() for t in raw_tags if str(t).strip()][:8]
            self._save_index()
            return dict(item)
        return None

    def export_bundle_zip(self) -> bytes:
        """Package all teacher-uploaded cases and metadata index into a portable .zip archive."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "index.json",
                json.dumps(self._uploaded, ensure_ascii=False, indent=2),
            )
            for item in self._uploaded:
                cid = str(item.get("id", ""))
                p = self.get_uploaded_html_path(cid)
                if p is not None and p.is_file():
                    zf.writestr(f"{cid}.html", p.read_text(encoding="utf-8"))
        return buf.getvalue()

    def import_bundle_zip(self, zip_bytes_or_b64: bytes | str) -> list[dict[str, Any]]:
        """Import a portable .zip course bundle of `.html` teaching cases safely."""
        raw = (
            base64.b64decode(zip_bytes_or_b64)
            if isinstance(zip_bytes_or_b64, str)
            else zip_bytes_or_b64
        )
        if len(raw) > MAX_CASE_HTML_BYTES * 8:
            raise ValueError("课程包体积过大（超过 16 MB 限制）。")
        meta_by_id: dict[str, dict[str, Any]] = {}
        imported: list[dict[str, Any]] = []
        try:
            with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
                if "index.json" in zf.namelist():
                    idx_data = json.loads(zf.read("index.json").decode("utf-8"))
                    if isinstance(idx_data, list):
                        for entry in idx_data:
                            if isinstance(entry, dict) and entry.get("id"):
                                meta_by_id[str(entry["id"])] = entry
                for name in sorted(zf.namelist()):
                    if not name.lower().endswith(".html") or "/" in name or "\\" in name:
                        continue
                    stem = Path(name).stem
                    html_str = zf.read(name).decode("utf-8")
                    ov = meta_by_id.get(stem, {})
                    rec = self.save_uploaded_case(
                        html=html_str,
                        filename=name,
                        overrides={
                            k: ov.get(k)
                            for k in (
                                "title",
                                "emoji",
                                "grade",
                                "subject",
                                "author",
                                "summary",
                                "engine",
                                "tags",
                            )
                            if ov.get(k) is not None
                        },
                    )
                    imported.append(rec)
        except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"无效的课程包 ZIP 文件: {exc}") from exc
        return imported
