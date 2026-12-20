"""Static directory constants, sandbox CSP policy, and WebSocket Origin (CSWSH) guard."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from fastapi import WebSocket

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Upper bound for a single `/ws/pointer` fan-out send.
POINTER_FANOUT_SEND_TIMEOUT_S = 0.5

# 教师上传案例的同源隔离策略：不给 allow-same-origin，浏览器会把案例页放进「不透明源」
# （origin = null），因此它无法读取本站 API 响应（/api/cases 等因 CORS 失败）、无法访问
# localStorage / cookie / IndexedDB，也无法调用摄像头等需要源权限的能力。
# 保留的沙箱能力都是 ScienceCase v1.1 单文件案例实际用到的：
#   allow-scripts（canvas 绘制、/static/gesture-sdk.js、/static/vendor/three.min.js）
#   allow-forms / allow-modals / allow-popups / allow-downloads（CSV 导出）
#   allow-top-navigation-by-user-activation（「← 返回案例广场」这类用户点击链接）
UPLOADED_CASE_CSP = (
    "sandbox allow-scripts allow-forms allow-modals allow-popups allow-downloads "
    "allow-top-navigation-by-user-activation"
)


def _ws_origin_allowed(websocket: WebSocket) -> bool:
    """Reject cross-site browser WebSocket handshakes (CSWSH guard).

    Accepted:
      * no ``Origin`` header — native clients (``pc_controller.py``, ``gesture_overlay.py``,
        ``laser_pointer.py``, probe scripts) and the FastAPI ``TestClient``.
      * ``Origin: null`` — uploaded cases, deliberately served from an opaque origin by
        :data:`UPLOADED_CASE_CSP`.
      * same-origin — the Studio pages served by this app.
    """
    origin = websocket.headers.get("origin")
    if origin is None or origin == "null":
        return True
    host = websocket.headers.get("host")
    if not host:
        return False
    parsed = urlsplit(origin)
    return parsed.netloc == host
