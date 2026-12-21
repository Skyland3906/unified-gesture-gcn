# 课堂手势 P1.2

本版基于 Skyland3906/unified-gesture-gcn 的 08e5285，保留原版训练、事件防护、视频回放和教学案例。完整说明见 [课堂操作及实测](docs/CLASSROOM.md)。

## Windows 启动

在解压后的项目根目录打开 PowerShell。建议使用 64 位 Python 3.12。首次安装需要联网，已包含模型权重和 MediaPipe 静态资源。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe scripts/run_web.py --host 127.0.0.1 --port 8017
```

访问 [课堂模式](http://127.0.0.1:8017/?classroom=1) 或 [回放评测](http://127.0.0.1:8017/replay)。按 Ctrl+C 停止服务。再次启动只需运行上面最后两行。若端口已占用，确认是否已有服务在运行。

开启摄像头后，在中央单手比 V，等进度完成后原地张掌约 0.1 秒，再做划动或双手缩放。页面仅负责识别。需要实际控制 PPT 时，再按 README 配置本机控机端。
