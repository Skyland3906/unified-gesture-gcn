# Unified Gesture GCN 量化评测与测试流程指南

> 本文档说明本项目的**标准化测试流程**、**核心指标定义**、**实录样本评测方法**以及**优化前后对比规范**，供算法组、交互组与测试交付组在调优和答辩数据沉淀时统一执行。

---

## 一、核心评测指标说明

| 评测维度 | 指标名称 | 单位 / 形式 | 测试目的 |
| :--- | :--- | :---: | :--- |
| **防误触能力** | 误触发率（False Trigger Rate） | `次/分钟` | 衡量日常演讲自然比划时意外触发翻页/缩放的频率 |
| **防误触能力** | 非空闲帧占比 & 改善幅度 | `%` | 衡量运动学先验、OOD/非握拳门控与防抖状态机的综合拦截效果 |
| **操控跟手度** | 单手 / 双手推理延迟（均值、P50、P95、P99） | `ms` | 排查模型推理与批处理瓶颈 |
| **操控跟手度** | 事件引擎延迟 & WebSocket 往返延迟 | `ms` | 排查状态机与前后端通信链路延迟 |
| **操控跟手度** | 动态挥手起手至触发延迟 | `帧数 / ms @ 30 FPS` | 衡量用户挥手到实际发出触发事件的直观跟手度 |
| **距离适应性** | `0.5m / 1.5m / 2.5m` 综合准确率与分手势准确率 | `%` | 验证近距桌面、标准讲台、远距教室三种距离下的识别稳定性 |
| **真实场景验证** | 实录样本集准确率 | `%` | 使用团队在真实摄像头下录制的样本集验证泛化能力 |

---

## 二、标准测试流程（4 步走）

所有命令均在 `unified-gesture-gcn/` 目录下执行（建议使用项目虚拟环境 `.venv/bin/python` 或 Windows 下的 `.venv\Scripts\python.exe`）。

### 步骤 1：启动前环境自检

确保 Python 版本、PyTorch 推理设备、预训练权重、离线静态资源、端口与系统权限均正常：

```bash
python scripts/preflight_check.py
```

- 看到 `自检通过` 或 `自检基本通过` 即可进入下一步。
- 如需机器可读输出，可加 `--json` 参数；如需检查其他端口，可加 `--port 8001`。

### 步骤 2：运行标准化量化基准评测

运行一键评测脚本，自动执行 **防误触对照 + 全链路延迟拆解 + 多距离准确率测试**，并生成报告与原始数据：

```bash
python scripts/eval_benchmark.py --out-dir docs/benchmarks
```

运行完成后将输出两个文件：
- **答辩报告**：`docs/benchmarks/BENCHMARK_REPORT.md`（包含可直接贴入项目报告 / 答辩 PPT 的 Markdown 对比表）
- **结构化数据**：`docs/benchmarks/benchmark_results.json`（包含完整明细与混淆统计，方便画图或做版本对比）

#### 常用自定义参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--checkpoint` | `checkpoints/unified_gesture_gcn.pt` | 指定待测模型权重路径 |
| `--interference-sec` | `60.0` | 自然演讲干扰流模拟时长（秒 @ 30 FPS），正式答辩建议设为 `180` 或 `300` |
| `--latency-iters` | `80` | 延迟测算迭代次数 |
| `--samples-per-class` | `16` | 每个距离档位下，每类核心手势的测试样本数 |
| `--no-ws` | 关闭 | 跳过 FastAPI `TestClient` WebSocket 往返耗时测量（可加速快速自测） |
| `--real-clips` | 无 | 指定实录样本 JSON 路径（格式兼容 Web Studio 录制数据） |
| `--out-dir` | `docs/benchmarks` | 报告与 JSON 输出目录 |

### 步骤 3：录制并接入真实教室/演讲样本集（推荐）

合成基准集保证跨机器 100% 可复现；为了进一步佐证真实课堂表现，建议同步录制真实样本集并纳入评测：

1. 启动 Web Studio（`bash launchers/macos/start_web.sh` 或双击 `launchers/windows/start_web.bat`）。
2. 在网页端依次于 **0.5m（桌面）/ 1.5m（讲台）/ 2.5m（远距）** 录制核心手势样本，保存到 JSON 文件（结构为 `{"手势标签": [[[x, y, z], ...], ...]}`，与 `data/custom_gestures.json` 一致）。
3. 附加 `--real-clips` 重新运行评测，报告中会自动追加「四、实录样本集验证」章节：

```bash
python scripts/eval_benchmark.py \
  --interference-sec 180 \
  --samples-per-class 20 \
  --real-clips data/custom_gestures.json \
  --out-dir docs/benchmarks
```

### 步骤 4：优化前后对比与自动化回归验收

算法组或交互组完成防误触、跟手度或远距离优化后，按以下流程留存对比证据并防回归：

1. **留存优化前基线**：改动前先将当前结果备份，例如：
   ```bash
   cp docs/benchmarks/benchmark_results.json docs/benchmarks/baseline_before_opt.json
   ```
2. **重跑量化评测**：改动完成后执行 `python scripts/eval_benchmark.py --out-dir docs/benchmarks`，对比前后两次的 `false_triggers_per_min`、延迟 `mean_ms / p95_ms` 与各距离 `accuracy_pct`。
3. **运行自动化测试套件**（验证模型、推理、Web/WebSocket、控机端与评测套件无回归）：
   ```bash
   pytest -v
   ```
4. **（可选）运行专项回归探针**：
   ```bash
   python scripts/probes/swipe_regression_probe.py
   python scripts/probes/single_point_acceptance_probe.py
   ```

---

## 三、评测模块内部机制说明

### 1. 防误触对照设计（`evaluate_false_triggers`）
- **干扰流构造**：采用固定随机种子生成连续 30 FPS 骨架流，随机切换 5 类高频非目标手势（单指指点、点赞、单伸无名指、食指+小指、三指伸展），并在姿态间做平滑连续漂移（避免不真实的人造瞬移）。
- **对照设置**：
  - **Baseline**：复用同一份权重，但关闭运动学先验、OOD 拒识与单指/非握拳门控，`ema_alpha=1.0`，事件引擎设为 `hold_frames=1`、`confidence_threshold=0.50`、`cooldown_sec=0.15`。
  - **Optimized**：使用与 Web 服务相同的 `DEFAULT_RESPONSIVE_CONFIG`。报告 JSON 的 `control` 字段记录全部参数。挥手触发计时同样使用该预设。

### 2. 多距离档位参数（`DISTANCE_TIERS`）

| 距离档位 | 适用场景 | 归一化手掌尺度范围 | 关键点高斯噪声 `σ` | 挥手幅度范围 |
| :--- | :--- | :---: | :---: | :---: |
| **`0.5m`** | 近距桌面演示 | `0.210 ~ 0.270` | `0.0015` | `0.20 ~ 0.30` |
| **`1.5m`** | 标准讲台站立 | `0.105 ~ 0.145` | `0.0032` | `0.13 ~ 0.22` |
| **`2.5m`** | 远距教室后排 | `0.058 ~ 0.085` | `0.0055` | `0.085 ~ 0.15` |

测试覆盖 8 个核心演讲与教学手势：`static_open_palm`、`static_fist`、`static_ok_pinch`、`static_peace`、`dynamic_swipe_right`、`dynamic_swipe_left`、`dynamic_swipe_up`、`dynamic_swipe_down`。

---

## 四、团队验收参考门槛

- **防误触（P0 目标）**：自然演讲比划连续 5 分钟内误触发 `≤ 1 次`（`≤ 0.20 次/分钟`），且不降低正常手势召回率。
- **低延迟（P0 目标）**：单手推理均值 `< 15 ms`、本地 WebSocket 往返 `< 20 ms`，动态挥手响应干脆跟手。
- **远距离稳定性（P1 目标）**：`0.5m / 1.5m` 核心手势综合准确率 `≥ 95%`，`2.5m` 远距场景 `≥ 90%`。
- **跨平台交付（P2 目标）**：`preflight_check.py` 无阻塞项（`fail_count == 0`），`pytest -v` 全部通过，macOS 与 Windows 均可通过 `start_all.sh` / `start_all.bat` 3 步内完成启动演示。
