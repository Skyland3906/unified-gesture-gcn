"""Static directory constants, sandbox CSP policy, and WebSocket Origin (CSWSH) guard."""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, WebSocket

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Upper bound for a single `/ws/pointer` fan-out send.
POINTER_FANOUT_SEND_TIMEOUT_S = 0.5

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})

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


def resolve_api_token() -> str:
    """Return optional configured access token (`GESTURE_API_TOKEN`) for non-local deployments."""
    return os.environ.get("GESTURE_API_TOKEN", "").strip()


def is_loopback_client(host: str | None) -> bool:
    return bool(host and host.lower() in LOOPBACK_HOSTS)


def _extract_bearer_or_header_token(headers: Any, query_params: Any) -> str:
    hdr = str(headers.get("x-gesture-token") or "").strip()
    if hdr:
        return hdr
    auth = str(headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return str(query_params.get("token") or "").strip()


def verify_http_request_access(request: Request) -> None:
    """Enforce optional `GESTURE_API_TOKEN` on mutating endpoints and loopback on host-overlay."""
    token = resolve_api_token()
    path = request.url.path
    is_mutating = request.method.upper() in ("POST", "PUT", "PATCH", "DELETE")
    is_host_process_ctl = path in ("/api/overlay/toggle", "/api/overlay/stop")

    if token and is_mutating:
        supplied = _extract_bearer_or_header_token(request.headers, request.query_params)
        if not supplied or not hmac.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail="缺少或无效的访问令牌 (GESTURE_API_TOKEN)")
        return

    if is_host_process_ctl and not token:
        client_host = request.client.host if request.client else None
        if not is_loopback_client(client_host):
            raise HTTPException(
                status_code=403,
                detail="非本机请求禁止拉起或停止宿主机悬浮窗进程（请配置 GESTURE_API_TOKEN）。",
            )


def _ws_origin_allowed(websocket: WebSocket) -> bool:
    """Reject cross-site browser WebSocket handshakes (CSWSH guard) + optional token auth.

    Accepted origins:
      * no ``Origin`` header — native clients (``pc_controller.py``, ``gesture_overlay.py``,
        ``laser_pointer.py``, probe scripts) and the FastAPI ``TestClient``.
      * ``Origin: null`` — uploaded cases, deliberately served from an opaque origin by
        :data:`UPLOADED_CASE_CSP` (privileged mutations on `/ws/overlay` & `/ws/pointer`
        remain blocked for opaque origins).
      * same-origin — the Studio pages served by this app.
    """
    token = resolve_api_token()
    if token:
        supplied = _extract_bearer_or_header_token(websocket.headers, websocket.query_params)
        if not supplied or not hmac.compare_digest(supplied, token):
            return False

    origin = websocket.headers.get("origin")
    if origin is None or origin == "null":
        return True
    host = websocket.headers.get("host")
    if not host:
        return False
    parsed = urlsplit(origin)
    return parsed.netloc == host
