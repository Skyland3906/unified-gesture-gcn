"""Launch the live UnifiedGestureGCN Web Studio (FastAPI + WebSocket + MediaPipe Hands JS)."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from gesture_gcn.web.app import create_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live webcam hand gesture recognition Web Studio."
    )
    # 默认只监听本机回环：摄像头画面、语义动作 WebSocket 与案例上传/删除接口均无鉴权，
    # 绑定 0.0.0.0 会把整套能力暴露给局域网内任意设备。需要局域网/容器访问时显式传 --host 0.0.0.0。
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "default.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(config_path=args.config)
    print(f"Starting Unified Gesture GCN Web Studio at http://localhost:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
