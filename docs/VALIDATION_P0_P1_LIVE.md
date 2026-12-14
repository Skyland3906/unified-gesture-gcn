# 2026-12-14 功能分支验收记录

在 macOS arm64、Python 3.11.18、PyTorch 2.15.0 环境执行，使用仓库默认权重。比较基线取自 `3c71329` 的量化报告。

| 项目 | 主分支历史记录 | 本次结果 |
| --- | ---: | ---: |
| 60 秒合成干扰流误触次数 | 6 | 4 |
| 单手推理均值 / P95，ms | 5.86 / 6.40 | 5.01 / 5.69 |
| 双手推理均值 / P95，ms | 11.44 / 12.22 | 10.29 / 11.29 |
| 挥手起始至成功触发均值，ms | 671 | 543 |
| 挥手触发成功数 | 7/12 | 7/12 |
| 0.5 / 1.5 / 2.5 m 合成分类准确率 | 100% / 99.22% / 99.22% | 100% / 99.22% / 99.22% |

同一标准干扰流中，压缩包原始响应预设触发 9 次。修复后 4 次中有 2 次剪刀手、1 次抓握、1 次前推。另跑连续 300 秒共 19 次，平均 3.8 次/分钟，低于本次 6 次/分钟的上限，仍高于[长期目标](benchmarks/BENCHMARK_GUIDE.md)的 0.2 次/分钟。合成分类正确不保证触发。推理耗时受机器负载影响。

## 功能覆盖

- 69 项 pytest 通过。单手和批量预测均验证了科学模式保留网页导航并阻止系统翻页，暂停和恢复保留响应配置。
- 本地独立服务检查通过 26/26 项。使用合成坐标验证指针滤波、捏合、丢手、场景切换和推理，使用模拟前台窗口信息。
- 挥手方向回归 576/576 通过，单指及非握拳探针通过。上述方向测试与 12 次连续起手试验的判定条件不同。
- Node 测试覆盖来源隔离、双手交替、丢手释放和断开连接。无头 Chrome 通过模拟摄像头检查启动与停止。太阳系和显微镜页面各接收 28 个合成手部位置，各产生 1 次抓取和 9 次拖拽，断开后均释放。
- 强制 SwiftShader 的初次无头摄像头测试卡住，改用 CPU 路径和禁用 WebGL 的独立测试后通过。未验证真实摄像头、硬件 GPU、Windows 桌面及实际演示软件。macOS 自检提示当前终端缺少辅助功能权限。未注入真实按键，尚无实机帧到按键的 P95 结论。

## 复测

在项目环境运行以下命令。服务检查会重置计时样本并暂时切换场景，应使用独立测试服务。

```bash
python -m pytest -q
node tests/pointer_sdk.cjs
python scripts/preflight_check.py --quiet
python scripts/eval_benchmark.py --out-dir docs/benchmarks
python scripts/eval_benchmark.py --interference-sec 300 --out-dir /tmp/gesture-benchmark-300s
python scripts/probes/swipe_regression_probe.py
python scripts/probes/single_point_acceptance_probe.py
python scripts/run_web.py --host 127.0.0.1 --port 8000
# 服务运行时在另一个终端执行
python scripts/probes/p0_p1_live_acceptance.py --base http://127.0.0.1:8000
```
