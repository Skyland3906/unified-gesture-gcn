# AGENTS.md — 项目协作与改动后自动验收规范

> 本文件位于 Git 仓库根目录，所有协作成员拉取仓库后，AI 编程助手（Antigravity / Cursor / Codex / Copilot 等）会自动加载并遵守以下规范。完整部署运维手册见 `docs/AGENT.md`，完整量化评测流程见 `docs/benchmarks/BENCHMARK_GUIDE.md`。

---

## 改动完成后必须执行的自动测试流程

每当你完成代码或配置修改、准备向用户汇报结果之前，**必须**按以下分层规范在仓库根目录（`unified-gesture-gcn/`）执行验收测试（优先使用 `.venv/bin/python` 或 Windows `.venv\Scripts\python.exe`）：

### 1. 所有代码/配置改动（必跑）
1. **自动化单元测试**：
   ```bash
   python -m pytest -q
   ```
   若仅修改局部模块，可先跑对应测试文件，最终交付前确保相关测试全部通过。
2. **跨平台环境自检**（修改启动脚本、控机端、悬浮窗或依赖配置时必跑）：
   ```bash
   python scripts/preflight_check.py --quiet
   ```

### 2. 涉及手势识别、防误触、推理延迟或控机交互的改动（必跑量化评测）
当修改涉及以下任一路径时：
- `src/gesture_gcn/models/`（网络结构、形状分支、拓扑）
- `src/gesture_gcn/data/`（骨架预处理、归一化、数据增强）
- `src/gesture_gcn/inference/`（识别器、运动学先验、OOD/防误触门控、EMA、事件引擎、滑窗缓冲）
- `configs/default.yaml` / `checkpoints/`

**必须**严格按照 `docs/benchmarks/BENCHMARK_GUIDE.md` 执行量化基准评测，并在最终回复中汇报关键指标对比：

```bash
# 运行标准化量化评测（防误触对比 + 全链路延迟拆解 + 0.5m/1.5m/2.5m 多距离准确率）
python scripts/eval_benchmark.py --out-dir docs/benchmarks

# 运行专项运动学与单指/非握拳回归探针
python scripts/probes/swipe_regression_probe.py
python scripts/probes/single_point_acceptance_probe.py
```

### 3. 汇报要求
完成上述测试后，在给用户的最终回复中简洁列出：
- `pytest` 通过情况；
- 若触发了量化评测，列出 **防误触率（次/分）**、**单/双手推理延迟均值与 P95（ms）**、**0.5m / 1.5m / 2.5m 准确率**，以及与改动前 `docs/benchmarks/benchmark_results.json` 的变化趋势。
