# 项目功能更新日志（CHANGELOG）

本文件按时间倒序（最新在前）记录 `unified-gesture-gcn` 项目的每次功能迭代、Bug 修复、性能优化与文档变更。

> **维护规范**：每次执行 `git commit` 以及上传（`git push`）到 GitHub 前，必须将本次改动的时间与核心内容写入本文件并一并提交（详见 `AGENT.md` 第 8 节）。

---

## 2026-12-21

### 2026-12-21 21:00 | `feat`: 重构精细微调手势为竖大拇指向上/向下（👍/👎）并默认禁用旧 Z 轴推拉，补齐自动场景守护

- **精细微调（`fine_tune`）改由纯 2D 竖大拇指向上/向下驱动**（[src/gesture_gcn/inference/motion.py](src/gesture_gcn/inference/motion.py)、[src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py)、[src/gesture_gcn/inference/actions.py](src/gesture_gcn/inference/actions.py)、[src/gesture_gcn/web/routes_realtime.py](src/gesture_gcn/web/routes_realtime.py)、[src/gesture_gcn/overlay/manager.py](src/gesture_gcn/overlay/manager.py)、[src/gesture_gcn/web/static/gesture-sdk.js](src/gesture_gcn/web/static/gesture-sdk.js)、[src/gesture_gcn/web/static/studio-labels.js](src/gesture_gcn/web/static/studio-labels.js)）：
  - 在 `motion.py` 新增 `_detect_thumb_pose()` 尺度不变 2D 几何检测，复用四指握拳与拇指伸直/16 关节间隙门控，免重训 GCN 即可在 0.5m～2.5m 稳定识别 `static_thumb_up`（`delta: +1`）与 `static_thumb_down`（`delta: -1`），拒绝握拳、弯拇指、水平拇指及任一伸指干扰。
  - 在 `events.py` 为 👍/👎 新增确认防抖（4 帧 + `0.22s`）与按住连发状态机（首次延迟 `0.55s`，后续每 `0.42s` 步进微调），且 👍↔👎 支持快速反向回调；Web Studio 与悬浮球同步展示 `大拇指向上`/`大拇指向下`（`拇指↑`/`拇指↓` · `微调+`/`微调-`）。
  - **旧 Z 轴前推/后拉保留但默认不启用**：模型类别与底层运动学保留不变；`ControlConfig.enable_depth_push_pull` 在 `DEFAULT_RESPONSIVE_CONFIG` 默认设为 `False` 并从 `fine_tune` 默认映射解绑，后续可随时通过配置启用或复用。
  - 全量更新案例广场（[src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py)、[src/gesture_gcn/web/static/cases_hub.html](src/gesture_gcn/web/static/cases_hub.html)）及全部科学实验室（`science_lab.html`、`microscope_lab.html`、`optics_lab.html`、`pendulum_lab.html`、`lens_lab.html`、`circuit_lab.html`）手势坞图标与文案；新增单元测试 [tests/test_thumb_fine_tune.py](tests/test_thumb_fine_tune.py) 并更新基准报告（防误触 `0.00 次/分`，`0.5m/1.5m/2.5m` 均 `100.0%`，单手延迟均值 `3.62 ms` / P95 `3.74 ms`）。
- **双端启动默认开启自动切场景与科学实验前台守护**（[launchers/macos/start_all.sh](launchers/macos/start_all.sh)、[launchers/windows/start_all.bat](launchers/windows/start_all.bat)、[src/gesture_gcn/web/state.py](src/gesture_gcn/web/state.py)、[tests/gesture_sdk_keys.cjs](tests/gesture_sdk_keys.cjs)、[tests/test_web_p0_p1.py](tests/test_web_p0_p1.py)）：
  - macOS / Windows 一键启动脚本为 `pc_controller.py` 默认追加 `--auto-profile`；后端 `AppState` 新增活跃教学案例标签页追踪（`sync_science_guard()`），切入或分屏停留教学实验页时自动切至 `science` 屏蔽系统快捷键，回到 PPT/Keynote 时自动恢复原场景。
- **合入 `feature/classroom-p1.2` 课堂单手唤醒与远距补检优化**（提交 `026ac52`、`548686a`）：
  - 整合课堂手势 P1.2 单手 V 字唤醒、远距 ROI 补检与视频回放门控，修复多人冷启动与 55ms 补检解锁死锁并统一 16:9 纵横比。

---

## 2026-12-20

### 2026-12-20 13:00 | `feat`: 既有独立实验室隔空捏合/CSV 导出全面拉齐，并新增第 7 套官方标杆案例「简单电路与串并联实验室」

完成互动实验室演示体验拉齐与新标杆案例建设（方向 D）：

- **既有 3 套独立 2D 实验室体验拉齐（D1）**（[src/gesture_gcn/web/static/optics_lab.html](src/gesture_gcn/web/static/optics_lab.html)、[src/gesture_gcn/web/static/pendulum_lab.html](src/gesture_gcn/web/static/pendulum_lab.html)、[src/gesture_gcn/web/static/lens_lab.html](src/gesture_gcn/web/static/lens_lab.html)）：
  - **连续隔空捏合直拖（`PointerStreamClient` + `window.__airGrab`）**：与 `/science`、`/microscope` 对齐订阅 `/ws/pointer`（自动利用 30 ms `xa`/`ya` 速度前瞻与双手缩放防串台保护），新增浮动状态指示胶囊 `#airGrabBadge`。在 `/optics` 横向捏合连续扫掠入射角 `0°–89°`；在 `/pendulum` 横向连续调释放摆幅 `5°–30°`、纵向无级调摆长 `0.20–1.00 m`（松手自动重新计时）；在 `/lens` 横向连续推拉蜡烛物距 `u`、纵向连续推拉光屏位置 `s`。
  - **实验记录一键 CSV 导出（`#btnExportRecords` + `exportRecords()`）**：三套实验室统一补齐带 `\uFEFF` UTF-8 BOM 的离线 `Blob` CSV 下载按钮（Excel 直开中文不乱码，含双引号安全转义与 `ObjectURL` 延迟释放）。
- **新增第 7 套官方标杆教学案例「⚡ 简单电路与串并联实验室」（D2）**（[src/gesture_gcn/web/static/circuit_lab.html](src/gesture_gcn/web/static/circuit_lab.html)）：
  - **真实直流电路物理引擎**：100% 离线高分屏 Canvas 2D，按基尔霍夫与欧姆定律实时解算 4 大课堂预设电路——① **串联双灯**（`I = U / (r + R₁ + R₂ + Rₚ)`，展示分压变暗与单灯断路全灭）、② **并联双灯**（独立支路开关 `S₁`/`S₂` 互不干扰，干路电流 `I = I₁ + I₂`）、③ **导体与绝缘体测试**（铜片、石墨铅笔芯、盐水、塑料尺、干木条 5 种待测物）、④ **短路与保险丝保护**（闭合旁路导线 `S_short` 触发大电流脉冲，0.55 秒热熔断保险丝并发出电火花粒子与警报音效，切断电源防烧毁）。
  - **完整 `ScienceCase v1.1` 八手势 + 连续捏合直拖**：`navigate` 切 4 大电路预设、`adjust` 增减电池节数（`1.5V–6.0V`）、`fine_tune` 调节滑动变阻器 `Rₚ` / 支路开关 / 待测材料、`zoom` 缩放观察灯丝白炽发光与微观自由电子定向漂移、`toggle_play` 开合主闸刀开关 `S`、`toggle_info` 开关指针式电流/电压表 + 国标电路符号原理图小窗、`confirm` 记录实验数据（支持 CSV 导出）、`reset` 复位并更换新保险丝；同时接入 `PointerStreamClient` 隔空捏合无级滑动变阻器滑片与点击画布元件直接交互。
  - **课堂教学增强**：内置 5 关循序渐进「🎯 课堂互动闯关」、零外部资源的 Web Audio 拟真音效（闸刀吸合、变阻器滑擦、熔断火花、过关和弦）及 `F` 键投影纯净模式。
- **平台路由注册、自动场景规则与回归测试**（[src/gesture_gcn/web/routes_pages_cases.py](src/gesture_gcn/web/routes_pages_cases.py)、[src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py)、[configs/profiles.yaml](configs/profiles.yaml)、[tests/test_cases_platform.py](tests/test_cases_platform.py)、[tests/test_web_p0_p1.py](tests/test_web_p0_p1.py)、[tests/pointer_sdk.cjs](tests/pointer_sdk.cjs)）：
  - 新增 `GET /circuit` 路由与 `builtin-simple-circuit` 官方内置案例（平台官方案例扩充至 **7 套**，均受删除保护）；`configs/profiles.yaml` `science` 自动切换规则补齐光学、单摆、凸透镜与简单电路标题关键字；`pointer_sdk.cjs` 扩展为对全部 8 个静态 HTML 页面执行 `vm.Script` 内联脚本编译校验。

### 2026-12-20 11:30 | `feat/perf`: 置信度分档防误触、连续指针前瞻、远距上划 100%、全通道背压隔离、回放 A/B 对比与模块化 CI

集中完成算法与评测闭环（A）、实时链路与评测台加固（B）、工程化模块解耦与全栈 CI（C）三线升级：

- **算法核心指标与报告基准闭环（A）**：
  - **置信度分档确认（`confirm_conf_high=0.88`, `hold_frames_mid=3`）**（[src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py)）：在 `ControlConfig.required_frames()` 统一收口分档策略（`≥0.93` 且高运动量走 1 帧快通道，`≥0.88` 走 2 帧确认，`[0.65, 0.88)` 中置信区间要求 3 帧确认）。在 60s 注入 39 次双帧中置信毛刺的压力测试下，误触发由无分档固定 2 帧的 **39 次降至 0 次**，同时确认延迟 P95 保持 **66.67 ms**（较 Classic 133.33 ms 下降 50%），60s / 300s 自然演讲干扰流误触发率均保持 **0.00 次/分**。
  - **远距 `dynamic_swipe_up` 提至 100.0%**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：修复运动学先验中两处远距惩罚——（1）明确单轴平移（`is_clear_translation`）的远距挥手不再因原始像素动态范围 `< 0.055` 落入静止 `0.30x` 惩罚；（2）首尾掌尺度/掌宽改用双帧均值抗噪，并为强一维方向挥手（`axis_ratio >= 2.5` 且位移 `>= 0.85` 掌长）补充纵轴防推拉误判守卫。`0.5m / 1.5m / 2.5m` 三档综合识别准确率全部达到 **100.00%**（128/128）。
  - **连续指针速度前瞻（`xa` / `ya`）与静止死区**（[src/gesture_gcn/inference/pointer.py](src/gesture_gcn/inference/pointer.py)、[src/gesture_gcn/web/static/gesture-sdk.js](src/gesture_gcn/web/static/gesture-sdk.js)、[scripts/laser_pointer.py](scripts/laser_pointer.py)）：新增 `predict_horizon_ms=30`、`predict_gain=0.70`、`predict_deadzone=0.002`、`predict_max_speed=1.60` 速度外推坐标 `xa`/`ya`，SDK 与桌面激光笔优先消费 `xa`/`ya` 并保留原始滤波坐标 `x`/`y`。加噪实测将亚帧相位滞后由纯 1€ 滤波的 **21.07 ms 压至 1.27 ms（↓ 94.0%）**，扫掠 RMSE 降低 **49.3%**，且静止抖动与纯 1€ 持平（`0.00104` vs `0.00103`）。
  - **非恒真决策/指针加噪基准入库**（[src/gesture_gcn/evaluation/benchmark.py](src/gesture_gcn/evaluation/benchmark.py)、[scripts/probes/benchmark_baseline.py](scripts/probes/benchmark_baseline.py)）：正式纳入 `Classic / Fixed-2F / Responsive` 三组决策对比与 `xa` 加噪静止抖动、亚帧抛物线互相关滞后、急停最大过冲指标，同步输出至 `BENCHMARK_REPORT.md`。
- **实时链路加固、热路径向量化与 `/replay` A/B 升级（B）**：
  - **全 WebSocket 广播背压超时隔离**（[src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py)）：为 `EventBroadcaster`（覆盖 `/ws/events`、`/ws/actions`、`/ws/overlay`）统一加上 `0.5s` 发送超时与 `1013` 慢订阅者自动剔除，消除单慢客户端挂死 `/ws/predict` 推理主循环的隐患。
  - **推理几何特征向量化与单次复用**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：将 4 指骨骼伸直度、外指余弦及拇指对 16 关节间隙计算全部向量化，并在 `predict_batch` 内单次提取复用 `geo`，单帧几何耗时由 `0.247 ms` 降至 `0.110 ms`（提速 **2.25×**），单/双手整体推理耗时下降约 **12%–13%**；`_pick_fastest_device` 扩展支持 Apple MPS 候选测速。
  - **`/replay` 视频评测台多预设 A/B 对比与实录集导出**（[src/gesture_gcn/web/routes_realtime.py](src/gesture_gcn/web/routes_realtime.py)、[src/gesture_gcn/web/static/replay.html](src/gesture_gcn/web/static/replay.html)、[src/gesture_gcn/web/static/replay.mjs](src/gesture_gcn/web/static/replay.mjs)、[src/gesture_gcn/web/static/replay-score.mjs](src/gesture_gcn/web/static/replay-score.mjs)）：支持 `?preset=` 与会话内 `configure` 热切预设、首次提取关键点内存缓存免重复扫帧、一键对比 `Responsive / Classic / Fixed-2F` 命中率与延迟、点击触发行跳转视频帧，以及一键导出 `eval_benchmark.py --real-clips` 兼容的 `.clips.json` 骨架集。
- **前后端模块化拆分与 GitHub Actions 全栈 CI（C）**：
  - **后端拆分**（[src/gesture_gcn/web/](src/gesture_gcn/web/)）：原 1,770+ 行 `app.py` 拆分为 `security.py`、`schemas.py`、`state.py`、`routes_pages_cases.py`、`routes_training.py`、`routes_realtime.py` 及 102 行组合根 `app.py`（完整保留原有导出符号）。
  - **前端抽离与离线视觉单测**（[src/gesture_gcn/web/static/studio.css](src/gesture_gcn/web/static/studio.css)、[src/gesture_gcn/web/static/studio-vision.js](src/gesture_gcn/web/static/studio-vision.js)、[tests/studio_vision.test.cjs](tests/studio_vision.test.cjs)）：抽离 1,457 行样式与远距肤色连通块/贪心 NMS 运动峰纯像素算法，`index.html` 精简 1,652 行。
  - **全栈 CI 与零 Lint 告警**（[.github/workflows/ci.yml](.github/workflows/ci.yml)）：新增 GitHub Actions 自动执行 `ruff check src scripts tests`（全仓 40 项历史告警全部清零）、全量 `pytest`、6 套 Node 单测及全部运动学/基线探针。

---

## 2026-12-14

### 2026-12-14 19:52 | `feat`: 视频回放评测（/replay 页面与 /ws/replay 端点）

用同一段视频反复测试手势，取代「真人比划一次只能测一次」。功能做到一半，先落在 `feat/gesture-intent-early-swipe` 上。

- **后端**（[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)）：新增 `GET /replay` 与 `WS /ws/replay`，把原 `/ws/predict` 的会话抽成 `prediction_session(websocket, replay=...)`。回放模式用 `GestureEventEngine(engine.config.model_copy(update={"enabled": True}))` 起一份**独立**的模拟触发状态 —— 实时操控关闭时也能评测，且**从不向控机端发布事件**。新增 `ReplayFrame`（`ms` 严格整数、`hands` 限定 Left/Right 且每手恰好 21 个 `FiniteFloat` 点）。
- **前端**（replay.html / replay.mjs / replay-score.mjs）：录制或导入视频，标注动作区间，按每秒 30 次定位并跳过重复帧；命中率 = 命中数 / 动作数，精确率 = 命中数 / 全部触发数；触发延迟与单帧处理耗时分开统计，均不含实际控机时间；视频与标注 JSON 分别保存，报告 JSON 可直接当标注导入复测。
- **测试**：`tests/replay-score.test.mjs`（2 组）与 `tests/test_video_replay.py`；当前工作树 `pytest -q` **77 passed**，`replay-score.test.mjs` 2/2，`pointer_sdk.cjs` 通过。
- **Origin 校验**：`/ws/replay` 与 `/ws/predict` 同为「客户端喂关键点」入口，已在合入 main 时一并挂上 `_ws_origin_allowed`（现共 6 个端点），否则会重新打开跨站订阅/注入的攻击面。

### 2026-12-14 19:28 | `fix`: 实验记录跨场景挤出时同步回收画布标记，并加固记录序号

审查 `feat/optics-particles-science-records`（已由 `3c71329` 并入 main）时发现三处问题，均已实测复现后修复。

- **跨场景挤出留下孤儿旗标**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)）：`state.records` 是**跨场景共享**的 24 条上限（`RECORD_LIMIT`），而面板、清空按钮与画布旗标都按场景分。挤出时只 `shift()` 记录、不回收对应 `solar.marks` / `water.marks` —— 实测先记 3 条太阳系、再记 24 条水的三态后，太阳系记录被全部挤出、**画布仍插着 3 面节气旗标**，正是 reset 分支注释里写明要避免的「列表空而画布仍有旗标」。新增 `pruneMark(rec)` 按 `seq === rec.no` 回收标记。
- **挤出提示不准确**：`pushRecord` 此前只回 `evicted: true`，调用方无从知道被挤出的是哪条、属于哪个场景；在当前场景列表毫无变化时仍提示「挤出最早一条」。改为回传被挤出的记录对象，toast 补上 `#序号·场景`。
- **序号可被覆盖**：`{ no, t, ...rec }` 的展开顺序使调用方传入的同名字段覆盖服务端生成的序号与时间戳；改为 `{ ...rec, no, t }`。
- **测试**（[tests/science_records.cjs](tests/science_records.cjs)）：新增 4 组断言 —— 未超限不动标记、跨场景挤出后旗标同步回收、被挤出记录可回报场景、序号/时间戳不可被覆盖。其中 3 组在未修复代码上失败（`3 !== 0`、`undefined !== 1`、`999 !== 1`）。
- **验收**：`pytest -q` **123 passed**；`classroom.test.cjs` 8/8、`science_records.cjs` 4/4；`gesture_sdk_keys.cjs` 与 `pointer_sdk.cjs` 均通过。science_lab.html 内联脚本 `node --check` 语法通过。
- **未覆盖项**：未在真实浏览器与真实手势下验证面板渲染；仅以真实函数体在 vm 沙箱内驱动。

### 2026-12-14 19:19 | `fix`: 非有限时间戳不再污染 1€ 滤波器或泄漏进 JSON 负载

- **滤波器与 JSON 净化**（[src/gesture_gcn/inference/pointer.py](src/gesture_gcn/inference/pointer.py)、[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)）：新增 `PointerTracker._finite_ts()` 与入口 `math.isfinite` 校验；客户端传入 `NaN` / `Infinity` 或非法类型的 `ts` 时回退服务端时钟（避免 1€ 滤波器递归状态永久变 `NaN`），非有限 `capture_ts` 直接丢弃不回显进 JSON（防止浏览器 `JSON.parse` 抛错）。
- **测试**（[tests/test_pointer_nonfinite_ts.py](tests/test_pointer_nonfinite_ts.py)）：新增 13 项单元与 WebSocket 端到端断言，`pytest -q` 123 passed。

### 2026-12-14 19:00 | `fix`: `/ws/pointer` fan-out 发送加超时，慢订阅者不再阻塞帧生产

- **背压超时剔除**（[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)）：`/ws/pointer` 扇出循环对每个订阅者施加 `POINTER_FANOUT_SEND_TIMEOUT_S = 0.5` 超时保护；超时后取消当帧发送、移出 `pointer_subs` 并尽力以 `1013` 关闭重连，避免多屏/后台标签页 TCP 背压卡住生产者接收循环。
- **测试**（[tests/test_pointer_fanout_timeout.py](tests/test_pointer_fanout_timeout.py)）：模拟背压订阅者验证生产者持续吐帧不挂死。

### 2026-12-14 19:00 | `feat`: 合入课堂防误触门控（`classroom.js` / 测试 / 文档）

- **前端主动唤醒门控**（[src/gesture_gcn/web/static/classroom.js](src/gesture_gcn/web/static/classroom.js)、[docs/CLASSROOM.md](docs/CLASSROOM.md)）：支持可选「课堂防误触」开关（画面中央保持 V 手势 0.6 秒唤醒，获得 6 秒操作窗口），补齐 `reset()` 状态清理、残缺关键点守卫及纯函数接线导出 `classroomBatch` / `classroomToggle`。
- **测试**（[tests/classroom.test.cjs](tests/classroom.test.cjs)）：8 项 Node 单测全部通过。

### 2026-12-14 18:13 | `fix`: 双手 OK 补捏合动静分离，移动捏合不再误触发自由跟手

实机验证（真实 `/ws/predict` 注入关键点）发现 `OK_PINCH_STATIC_MAX_MOTION_ENERGY` 只在**单手** `process()` 生效，双手 combo 路径完全没有 motion 检查 —— 双手捏合**移动**（本应判为拖拽旋转）仍会触发 `toggle_hand_direct`。该缺口为 `fef161f` 原有，其提交说明写「补齐…捏合动静分离」但只覆盖了单手。

- **events.py**（`process_two_hand_zoom` 的 `is_both_ok`）：镜像单手守卫 —— 同一配置门 `dual_conflict_static_dwell_sec is not None`、同一阈值 `OK_PINCH_STATIC_MAX_MOTION_ENERGY`、同一 `motion.resting` 信号；**任一只手**移动即抑制。抑制时落到 0c 双姿态守卫（钉住缩放锚点 + 压制单手触发），正是移动捏合应有的行为。
- **测试**（[tests/test_inference_and_web.py](tests/test_inference_and_web.py)）：新增 11 项断言 —— 移动捏合不触发、静止仍触发、`motion_energy` 阈值参数化（0 / 0.03 / 0.055 触发，0.061 / 0.12 / 0.23 抑制）、单手移动即抑制、配置门未启用时守卫保持关闭、移动捏合保留缩放锚点。其中 5 项在未修复代码上失败。
- **验收**：`pytest -q` **109 passed**（98 → 109）；`pointer_sdk.cjs` 与 `gesture_sdk_keys.cjs` 均通过。

### 2026-12-14 17:37 | `fix`: 移植单双手防串台与捏合动静分离，并修正其引入的缩放抢占与测试缺口

将 `fix/cases-align-microscope-gestures` 的 `fef161f`（单双手防串台保护、捏合动静分离、显微镜底栏布局）cherry-pick 到已含修复的 main，并修正移植过程中暴露的两个问题。

- **防串台不再抢占双手缩放**（[src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py)）：`fef161f` 新增的 0c 分支在**任一只手**形成 peace/OK 时就 `_clear_two_hand_zoom_anchor()`，把已修的「瞬时形状打断缩放」缺陷从双手扩大到单手——实测缩放中途单手误成剪刀手 2 帧即清空锚点、恢复后 `delta` 归零。现改为把锚点钉在当前距离（`_two_hand_anchor = raw_dist`），与 peace/OK 分支同一套处理。
- **修正 cherry-pick 引入的 `NameError`**：0c 分支引用的 `is_left_peace` / `is_right_peace` / `is_left_ok` / `is_right_ok` 在 main 上已被 `_combo_hand_evidence()` 重命名为 `left_peace_hit` 等。cherry-pick 零冲突（只新增引用行、未改定义行），但运行到该分支即 `NameError`——已改为引用新变量名。
- **补齐 `pointer_sdk.cjs` 覆盖**（[tests/pointer_sdk.cjs](tests/pointer_sdk.cjs)）：`fef161f` 给 `PointerStreamClient` 加了双手抑制（`suppressOnTwoHands` / `twoHandCooldownMs`），但未更新该测试，而原用例全程双手同框，导致 5 个期望事件全部被抑制、测试失败。已重构为 6 组用例：抓取归属（关闭抑制）、单手不受影响、双手同框抑制、第二只手进入时 `pinchend(two_hand_suppressed)`、离开后 holdoff 仍抑制、`twoHandCooldownMs: 0` 取消 holdoff。
- **移植的新功能**：`ControlConfig.dual_conflict_static_dwell_sec`（服务启动设 0.45）与 `post_two_hand_cooldown_sec`（默认 0.60）、`DUAL_CONFLICT_STATIC_GESTURES`、`OK_PINCH_STATIC_MAX_MOTION_ENERGY = 0.06`（移动捏合判为拖拽旋转而非静态 OK）、`_arm_two_hand_exit_holdoff()` 双手退出冷却、SDK 双手抑制、显微镜底栏布局优化。app.py 的 `reset(name)` 拆分为按手与整体两路。
- **测试**：新增 `test_dual_pose_guard_does_not_break_two_hand_zoom`（在未修正的 0c 上失败）。`pytest -q` **98 passed**；`node tests/pointer_sdk.cjs` 与 `node tests/gesture_sdk_keys.cjs` 均通过（此前 `pointer_sdk.cjs` 在 `fef161f` 上失败）。
- **未覆盖项**：双手抑制与 holdoff 的真实手势时序未实机验证，仅以模拟 WebSocket 帧覆盖。

### 2026-12-14 17:10 | `fix`: 修正双手剪刀手/双手OK的置信度伪造、兜底失效与缩放抢占，并补 WebSocket Origin 校验

- **置信度不再伪造**（[src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py)）：原 `conf = min(0.99, max(0.90, min(left.conf, right.conf)))` 把上报值钳进 `[0.90, 0.99]`，模型仅给 0.05 时仍上报 0.90。新增 `_combo_hand_evidence()` 统一判定单手是否命中，并始终返回**模型对该标签的真实概率**（优先取 `probabilities[label]`）；几何兜底只决定"是否命中"，不再决定"有多确定"。事件新增 `evidence` 字段（`model` / `geometry` / `mixed`）便于排查。
- **混合来源兜底修复**：原 `is_both_peace` / `is_both_ok` 要求两手"同源"（都模型命中，或都几何命中），导致「左手模型 0.95 + 右手仅几何命中」这一最常见混合场景下 OR 兜底形同虚设、两个 `is_*` 均为 True 却不触发。现改为逐手独立判定，两手无需一致。
- **不再抢占双手缩放**：原 peace/OK 分支在 `is_both_fist` 之前 early-return 且**第 1 帧就** `_clear_two_hand_zoom_anchor()`，缩放中途插入几帧剪刀手即清空锚点、恢复张开后 `delta` 归零造成跳变。现改为仅在组合手势**真正触发**时才清理状态；累积确认帧期间改为把锚点钉在当前距离（`_two_hand_anchor = raw_dist`），既不打断缩放也不产生跳变。
- **`is_both_ok` 补 `not is_both_open_palm` 守卫**：与 `is_both_peace` 对齐，避免张开手掌被模型误判为 OK 捏合时误触发。
- **WebSocket Origin 校验**（[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)）：新增 `_ws_origin_allowed()` 并挂到全部 5 个端点（`/ws/overlay`、`/ws/events`、`/ws/actions`、`/ws/predict`、`/ws/pointer`）。浏览器不对 WebSocket 施加 CORS，故任意网站都能连 `ws://127.0.0.1:8000/ws/...` 订阅手势流，`/ws/predict` 更可注入合成关键点驱动真实语义动作；此前仅收紧 host 对浏览器威胁模型无效。放行无 `Origin`（原生客户端 `pc_controller.py` / `gesture_overlay.py` / `laser_pointer.py` 与 `TestClient`）、`Origin: null`（CSP 沙箱下的上传案例）与同源；拒绝其余（含端口不同与 `testserver.evil.com` 后缀欺骗）。
- **CSP 顶层导航收紧**：`allow-top-navigation` 改为 `allow-top-navigation-by-user-activation`。仓库内 lens/optics/pendulum 三页确有「← 返回案例广场」链接，故保留点击跳转能力，但拦掉案例脚本在无用户操作时把顶层窗口导航到任意 URL。
- **细节修正**：`microscope_lab.html` 的 `toggleViewMode` / `toggleHandDirect` 消息分支不再重复调用 `notifyParentState()`（函数内部已上报）；`science_lab.html` 的 `solarAdjustHint()` 由硬编码 `solar.selectedIdx === 3` 改为 `PLANETS.findIndex(p => p.id === "earth")`，避免调整星球顺序后静默失效。
- **测试**（[tests/test_inference_and_web.py](tests/test_inference_and_web.py)、[tests/test_cases_platform.py](tests/test_cases_platform.py)）：新增 4 项引擎回归（混合来源可触发、置信度不虚高、瞬时剪刀手不打断缩放、OK 忽略张开手掌）与 10 项 Origin 校验参数化断言（5 端点 × 拒绝/放行）；沙箱断言同步改为 `allow-top-navigation-by-user-activation`。其中 9 项（4 引擎 + 5 拒绝）在未修复代码上失败、修复后通过；另 5 项放行断言两边均通过，作为「未过度拦截」的护栏。
- **验收**：`pytest -q` **95 passed**（81 → 85 → 95）。未实机验证上传案例在真实浏览器沙箱下的 `/ws/actions` 握手。
### 2026-12-14 16:15 | `perf` 挥手提前触发与误触回放验收

- 记录 `0489c4f` 的 8 帧掌心轨迹、同向防重、静态手形与推拉检查。张掌最早确认从第 4 帧延至第 12 帧。
- 新增两种骨架布局的逐帧评测。调参用的 48 段本地动作均只触发一次且正确，其中 13 段挥手此前均存在额外事件。未提交样本。
- 合成右挥由 7/12 提升至 12/12，命中均值由 543 ms 降至 358 ms。60 秒合成干扰由 4 次降至 0 次。真实无指令场景尚待验证。

### 2026-12-14 15:43 | `feat` 场景切换、连续指针和低延迟手势判定

- 保留六个教学案例、ScienceCase v1.1 和跨平台演示软件适配。场景分别控制系统快捷键与网页动作，手动暂停跨场景生效。
- 新增按掌长归一化的挥手位移门槛、动态确认帧、冷却与触发频率限制。量化脚本与服务共用响应预设。
- 新增摄像头轨道取帧、指针订阅、捏合拖拽和桌面激光笔。每个来源独立跟踪左右手，断开时释放抓取。
- 按触发帧与控机调用完成时刻配对统计延迟。[功能验收](VALIDATION_P0_P1_LIVE.md)覆盖 69 项 pytest 和 26 项服务检查。

## 2026-12-09

### 2026-12-09 17:35 | `fix`: 默认仅监听本机、上传案例 CSP 沙箱同源隔离与手势坞动态文案
- **默认监听收紧**（[scripts/run_web.py](scripts/run_web.py)）：`--host` 默认值由 `0.0.0.0` 改为 `127.0.0.1`。摄像头画面、`/ws/actions` 语义动作流与无鉴权的案例上传/删除接口不再默认暴露给局域网内任意设备；Dockerfile 与 `launchers/windows/start_web.bat` 的 WSL 分支本就显式传 `--host 0.0.0.0`，行为不变。
- **上传案例同源隔离**（[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)）：`/cases/{case_id}` 新增响应头 `Content-Security-Policy: sandbox allow-scripts allow-forms allow-modals allow-popups allow-downloads allow-top-navigation`（**不含 `allow-same-origin`**），并补 `X-Content-Type-Options: nosniff`、`Referrer-Policy: no-referrer`。案例页被浏览器放进不透明源（`Origin: null`），读不到本站 API 响应（`/api/cases` 等因 CORS 失败）、用不了 localStorage / cookie，也拿不到需要源权限的摄像头；内置案例（`/science` 等）不返回该头，仍在主站源下运行。
  - 手势链路不受影响：`gesture-sdk.js` 用 `location.host` 拼 `ws://…/ws/actions`，WebSocket 不受 CORS 限制，且 `/ws/actions` 服务端不校验 Origin；保留的沙箱能力对应 ScienceCase v1.1 单文件案例实际用到的脚本、CSV 导出与返回案例广场导航。
- **手势坞文案按状态生成**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)）：「上下划」卡片由静态的「流速 / 地球节气 (↑/↓)」改为 `solarAdjustHint()`——未聚焦地球显示「调公转流速 ±0.4x (↑/↓)」，聚焦地球显示「拨地球节气 ±15° (↑/↓)」；`syncUI()` 新增 `syncDockHint()` 原地改 `textContent`（不重建 dock，避免吞掉进行中的点击），`selectPlanet()` 走 `syncUI()`，故左右划切换星球时文案即时刷新。
- **测试**（[tests/test_cases_platform.py](tests/test_cases_platform.py)、[tests/test_cross_platform_and_benchmark.py](tests/test_cross_platform_and_benchmark.py)）：新增沙箱响应头（含「无 `allow-same-origin`」与「内置页无 CSP」）、动态文案、`run_web` 默认 host 与显式 `0.0.0.0` 仍可用三项断言。
- **验收**：`pytest -q` **37 passed**；`python scripts/preflight_check.py` 8 项全 OK。未触发量化评测——本次改动不涉及 `models/`、`data/`、`inference/`、`configs/`、`checkpoints/`。
- **未覆盖项**：沙箱下上传案例在真实浏览器中的表现（`/ws/actions` 握手、`three.min.js` 加载、CSV 下载）仅完成服务端与代码层面确认，未实机点开上传案例验证。

### 2026-12-09 16:48 | `fix`: 修正 PR #7 太阳系公转角弧度单位、全反射粒子方向与实验记录编号/CSV 细节
- **`science_lab.html` 太阳系公转角单位修正**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)）：由直接显示未归一化弧度 `solar.angles[3].toFixed(1)` 改为基于 `season.angle` 换算 `0.0°–359.9°` 真实角度（`((season.angle * 180) / Math.PI).toFixed(1)`）。
- **`optics_lab.html` 全反射粒子方向修正**（[src/gesture_gcn/web/static/optics_lab.html](src/gesture_gcn/web/static/optics_lab.html)）：由固定写死 `dir: -Math.PI * 0.25`（误向空气侧上方喷发）改为动态沿真实反射光线方向 `Math.atan2(geo.reflected.y, geo.reflected.x)` 扇形喷发。
- **记录编号、满限提示与 CSV 健壮性**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)）：画布旗标/曲线红点与 toast 统一复用 `pushRecord()` 返回的跨场景序号 `rec.no`，清空按钮同步重置 `markSeq` 并主动 `.blur()` 防止按键误重触发；超限挤出提示并入 `confirm` toast 避免被覆盖；`exportRecords()` 补充 CSV 单元格引号转义并延迟 1s 释放 `ObjectURL`。
- **文档与测试**：清理 [docs/UPDATES.md](docs/UPDATES.md) 夹带的 `\r` 换行符，并在 [tests/test_cases_platform.py](tests/test_cases_platform.py) 补充公转角换算与全反射粒子方向回归断言。

### 2026-12-09 15:29 | `feat`: 光学实验室补齐隔空粒子反馈，太阳系/水三态新增实验记录面板与 CSV 导出
- **`/optics` 粒子与庆祝反馈**（[src/gesture_gcn/web/static/optics_lab.html](src/gesture_gcn/web/static/optics_lab.html)，+98 行，零 CSS 改动）：
  - 新增 `state.particles` / `state.tirFlashed` 与 `spawnBurst(x, y, opts)` / `updateParticles(dt)` / `drawParticles()` 三个函数（照 `lens_lab.html` 同款结构）。
  - **触发点一**：`recordResult(source)` 内 `state.records.push(rec)` 之后，以画布中心为原点喷发 14 粒金色粒子（`#fbbf24` / `#fde68a`，speed 200）。
  - **触发点二**：`drawOpticsScene()` 内 `state.tirBlend` 平滑之后做边沿闩锁——`const wasTir = state.tirFlashed; state.tirFlashed = state.tirBlend > 0.6;` 仅在 `!wasTir && state.tirFlashed` 时沿反射方向迸发 22 粒红色粒子（`#f87171` / `#fca5a5`），进入全反射 / 退回折射 / 再次进入各触发一次，避免每帧连喷。
  - **触发点三**：`checkChallenge()` 单关通过补 3 粒星火；`spawnCelebration()` 由原「仅一句 `showToast`」的占位实现补实为 60 粒四色礼花（金 / 紫 / 蓝 / 红 / 绿，speed 420，size 6）。
  - **绘制纪律**：`drawParticles()` 位于 `ctx.translate(cx, cy); ctx.scale(z, z)` 缩放层之外（`ctx.restore()` 后 `setTransform(dpr, 0, 0, dpr, 0, 0)`），逐粒绘制后重置 transform，粒子不随 `state.zoom` 被放大拉飞；不使用 `shadowBlur`；总数硬上限 90 颗、单粒生命周期 ≤1.2s；粒子不写入 `state.records`、不参与 `getOptics()` 任何光学计算。
- **`/science` 实验记录面板**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)，+169 行含 CSS）：
  - **DOM**：侧栏 `.info-card` 内新增 `.record-box`（`#scienceRecordBox`）——`#recordTitleText` 标题、`#recordCount` 计数胶囊、`#btnExportRecords`（默认 `hidden`）、`#btnClearRecords`、`#recordList` 与空态引导文案；配套 `.record-box` / `.record-list` / `.record-item(.ok/.warn/.info)` / `.record-badge` / `.record-sub` 一组样式。
  - **数据**：`state.records`（`{ no, scene, label, sub, tone, t }`）+ `state.recSeq` 跨场景连续编号，`RECORD_LIMIT = 24`，超出 `shift()` 并 toast 提示；原 `solar.marks`（≤6）/ `water.marks`（≤8）保持不动，仅作画布视觉标记。
  - **写入**：`pushRecord(rec)` 统一入口；`ctrl.on("confirm")` 两分支各补一次——太阳系记节气名 + 公转角（`tone: "info"`），水三态记温度 + 物态（`melting` / `gas` 判为 `warn`，注意 `getWaterPhaseInfo()` 只有 `solid / melting / liquid / gas` 四值，没有 `boiling`）。
  - **渲染**：`renderRecords()` 按 `state.activeScene` 切换标题与数据源、倒序渲染、空态回退；在 `syncUI()` 末尾统一调用，使所有既有 `syncUI()` 触发点（confirm / reset / 切场景 / 其余手势）自动重绘。
  - **导出**：`exportRecords()` 生成带 `\uFEFF` BOM 的 CSV（`序号,时间,场景,观测值,备注`），`Blob` + `URL.createObjectURL` 本地下载，离线可用，Excel 直开不乱码；记录 ≥3 条时按钮解除 `hidden`。
  - **双清一致性**：清空按钮与 `ctrl.on("reset")` 分支均按当前场景 `filter(r => r.scene !== scene)` 清记录列表，同时清对应 `marks` / `markSeq`，杜绝「列表已空、画布旗标还在」与反向穿帮；清空只影响当前场景，另一场景记录保留。
  - **闯关解耦**：两条判定由 `marks.length >= 1` 改读 `state.records.some(r => r.scene === ...)`，画布视觉上限（6 / 8）与课堂记录上限（24）彻底分离。
- **验收**：无头 CDP 实测 1280×720 与 1536×860 两尺寸、39 项全绿——optics 载入无 JS 错误、记录触发 14 粒、全反射进入触发/退回复位/二次进入再触发、粒子峰值 85–86（≤90）、1.5s 后清零、单关星火 3 粒；science 记录卡初始态、太阳系 3 条带节气与公转角、满 3 条出现导出按钮、切场景后标题切换且编号连续（#4 / #5）、24 条上限、清空生效；回归 `/`、`/pendulum`、`/lens`、`/microscope`、`/cases` 均无 JS 报错；`pytest -q` **34 passed**。
- **未覆盖项**：连续划动 30s 的帧率压测只做了粒子峰值与清零量化检查；CSV 只验证了按钮显隐与 BOM 写入代码，未人工在 Excel 中打开核对。

### 2026-12-09 11:40 | `docs`: 同步更新 README、ROADMAP 与 AGENT 的待办进度、6 大案例与新工具速查，并同步 GitHub Issues 状态
- **待解决问题状态对齐**（[README.md](README.md)、[docs/ROADMAP.md](docs/ROADMAP.md)、[docs/AGENT.md](docs/AGENT.md)）：
  - 将已落地闭环的 `#3`（小学基础科学 6 大官方案例 + `/cases` 平台）、`#4`（自定义多角度手势录入与热绑定）与 `#5`（远距离 ROI 增强，1.5m/2.5m 基准 99.22%）更新为已完成；
  - 保留 `#1`（误触发已降 70% 至 6 次/分，待补唤醒/ROI 门控）与 `#2`（定位至动态滑窗起手延迟 ~671ms）为进行中，并补齐量化基线数据链接。
- **文档内容补全**：同步 [docs/ROADMAP.md](docs/ROADMAP.md) 至 v1.1 八手势协议、6 个官方标杆教学案例与跨平台一键启动/量化评测能力；同步 [README.md](README.md) 目录与脚本速查表（补齐 `start_all`、`preflight_check.py`、`eval_benchmark.py`、`docs/benchmarks/`、`AGENTS.md`）。

### 2026-12-09 11:32 | `feat`: 跨平台一键全套启动、演示软件自动适配、量化基准评测体系与 AI 协作验收规范
- **跨平台控机与悬浮窗增强**（[scripts/pc_controller.py](scripts/pc_controller.py)、[configs/pc_control.yaml](configs/pc_control.yaml)、[scripts/gesture_overlay.py](scripts/gesture_overlay.py)）：
  - 新增 `presentation_app: "auto"` 配置（支持 `auto` / `powerpoint` / `wps` / `keynote`），Windows/macOS 控机端自动识别前台演示软件并切换对应快捷键，同步补全 `F1`–`F12` 键位映射。
  - Windows 悬浮窗新增 Per-Monitor DPI 适配（`_enable_win32_dpi_awareness`）与全屏 PPT/WPS 防抢焦置顶强化（`_enforce_win32_topmost`）。
- **一键全套启动与启动前环境自检**（[scripts/preflight_check.py](scripts/preflight_check.py)、[launchers/macos/start_all.sh](launchers/macos/start_all.sh)、[launchers/windows/start_all.bat](launchers/windows/start_all.bat)、[launchers/windows/start_web.bat](launchers/windows/start_web.bat)、[launchers/windows/start_pc_controller.bat](launchers/windows/start_pc_controller.bat)、[launchers/windows/start_overlay.bat](launchers/windows/start_overlay.bat)）：
  - 新增跨平台 `preflight_check.py` 环境自检（校验 Python 版本、PyTorch/算力设备、预训练权重、5 项离线资源、端口占用与系统权限）。
  - 新增 macOS / Windows 一键全套拉起脚本 `start_all.sh` / `start_all.bat`（自动自检、补全离线资源并同步启动 Web Studio + 控机端 + 桌面悬浮球），Windows 单组件启动脚本同步接入自检与自动补资源。
- **量化基准评测体系与基线沉淀**（[src/gesture_gcn/evaluation/benchmark.py](src/gesture_gcn/evaluation/benchmark.py)、[scripts/eval_benchmark.py](scripts/eval_benchmark.py)、[docs/benchmarks/BENCHMARK_GUIDE.md](docs/benchmarks/BENCHMARK_GUIDE.md)、[docs/benchmarks/BENCHMARK_REPORT.md](docs/benchmarks/BENCHMARK_REPORT.md)、[docs/benchmarks/benchmark_results.json](docs/benchmarks/benchmark_results.json)）：
  - 实现标准化防误触对比（60 秒自然演讲干扰流误触发率 ↓ 70%）、端到端全链路延迟拆解（单手 5.86ms / 双手 11.44ms / 本地 WS 6.36ms）与 0.5m/1.5m/2.5m 多距离准确率评测（100% / 99.22% / 99.22%）。
- **AI 协作自动验收规范与回归测试**（[AGENTS.md](AGENTS.md)、[CLAUDE.md](CLAUDE.md)、[tests/test_cross_platform_and_benchmark.py](tests/test_cross_platform_and_benchmark.py)）：
  - 在仓库根目录沉淀分层验收规范，新增 4 项跨平台控制、DPI/置顶辅助函数、自检与量化基准自动化单元测试；全量 `pytest -q` **34 passed**。

### 2026-12-09 11:22 | `fix`: 修复教学案例视觉改版分支缺陷并恢复 `/science` 内嵌 3D 显微镜与 v1.1 八手势闭环
- **恢复 `/science` 统一单按钮切换与内嵌显微镜**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)）：保留新视觉体系的同时恢复 `#btnSwitchScene`（3 场景循环切换：太阳系 / 水的三态 / 3D 显微镜）、`#microscopeFrame` 内嵌视图、`?scene=microscope` 启动参数及 `btnMicroView` / `btnMicroHand` 工具按钮，并将包括 `fine_tune` 与 `confirm` 在内的全部 8 类语义手势透传给内嵌显微镜。
- **补齐 `science_lab.html` v1.1 八手势与教学交互**：
  - 底部手势坞扩充为完整 8 键（新增 `fine_tune` 前推/后拉，≤1380px 自动隐藏副标题确保一屏完整展示）。
  - 太阳系：聚焦地球时上下划 ±15° 精调公转位置并实时刷新节气；`fine_tune` 环绕观察视角 ±18°；`confirm`（OK 捏合）在地球轨道钉金色节气观察点旗标（上限 6，投影模式可见）。
  - 水的三态：`navigate` 左右划平滑切换宏观烧杯 / 微观分子 / 温度—时间曲线三视图；`adjust` 上下划 ±5℃ 并引入 `stepWaterTemp()` 0℃/100℃ 相变软停与温度金色闪烁；`fine_tune` 切换模拟时间流速 `0.25x / 1x / 4x`；`confirm` 在温度曲线上记录红色实验点（上限 8，随曲线滚动并自动切入曲线视图）；课堂闯关同步更新为 6 关。
- **修复 `microscope_lab.html` 圆角路径笔误**（[src/gesture_gcn/web/static/microscope_lab.html](src/gesture_gcn/web/static/microscope_lab.html)）：`drawRoundedRect` 第 2226 行 `g.lineTo(x + cr, y)` 修正为 `g.lineTo(x, y + cr)`，消除 HUD 卡片与 3D 标注胶囊左边线斜切问题。
- **修复案例广场与元数据一致性**（[src/gesture_gcn/web/static/cases_hub.html](src/gesture_gcn/web/static/cases_hub.html)、[src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py)）：`GESTURE_LABELS` 补齐 `fine_tune: "👉👈 前推/后拉"`，`.grid` 增加 `align-items: start` 防止展开单卡手势抽屉时拉伸同排卡片；`builtin-microscope-3d` 入口恢复 `/science?scene=microscope`（`/microscope` 独立路由同步保留），太阳系/水三态升级 `2.1.0` 八手势描述，`build_ai_prompt_template()` 同步升级至 `ScienceCase v1.1`（8 类语义动作与 `schemaVersion: "1.1"`）。
- **回归测试补强**（[tests/test_cases_platform.py](tests/test_cases_platform.py)、[tests/test_inference_and_web.py](tests/test_inference_and_web.py)）：补回 `/science` 单按钮切换/内嵌显微镜/`fine_tune` 断言、`builtin-microscope-3d` 删除保护、`microscope_lab.html` 圆角路径防回退、`cases_hub.html` `fine_tune` 标签、AI 提示词 v1.1 与 `dynamic_push -> fine_tune` 翻译断言。

### 2026-12-09 10:56 | `feat`: 六个教学案例界面统一新视觉体系 + 案例广场改版（合并自 `feat/lab-ui-revamp` / PR #6）
- **案例广场全面改版**（[src/gesture_gcn/web/static/cases_hub.html](src/gesture_gcn/web/static/cases_hub.html)）：顶栏渐变与 SVG 品牌标、hero 与三步流程条、筛选胶囊、玻璃拟态案例卡与顶部高光线、上传弹窗与 toast 统一视觉语言。
- **既有实验室视觉统一**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)、[src/gesture_gcn/web/static/microscope_lab.html](src/gesture_gcn/web/static/microscope_lab.html)）：太阳系与水的三态改用胶囊标注（`hudPill`）与玻璃卡片（`hudCard`）、去 `shadowBlur` 等价柔和发光与离屏网格缓存、1280×720 矮窗口防遮挡；显微镜自定义 range 滑块与每帧进度同步、3D 结构圆角胶囊标注及 ≤1380px 自动隐藏手势坞副标题。
- **透镜实验室矮屏适配**（[src/gesture_gcn/web/static/lens_lab.html](src/gesture_gcn/web/static/lens_lab.html)）：矮窗口下状态提示条与透镜标注重叠时自动切换短文案并微调位置。

---

## 2026-12-08

### 2026-12-08 16:42 | `feat`: 新增第六个官方案例「凸透镜成像」八手势光学实验台
- **新增页面**：[src/gesture_gcn/web/static/lens_lab.html](src/gesture_gcn/web/static/lens_lab.html)（2,671 行 / 108KB，Canvas2D 自绘，零外部依赖，仅引 `/static/gesture-sdk.js`）。可移动的发光蜡烛 + 凸透镜 + 可移动光屏，三条特殊光线实时追踪、光屏上出现倒立/正立实像或虚像。
- **物理引擎**：`getLensPhysics()` 单一入口——薄透镜成像公式 `1/f = 1/u + 1/v`、像距 `v = uf/(u-f)`、放大率 `m = -v/u`；`u > f` 成倒立实像（v>0），`u < f` 成正立虚像（v<0，光屏上无实像、右侧用虚线画出虚像位置），`u = f` 时 `v = ∞` 判定不成像；物距范围 5～70cm、焦距范围 5～30cm。像高与像距随物距连续变化，光屏清晰度 `Q` 由离焦弥散斑模型实时计算（光屏正好在像距 v 处时 Q=100%）。
- **三条特殊光线**：① 平行主光轴射入 → 折射后过焦点 F′；② 过光心 → 方向不变；③ 过焦点 F 射入 → 折射后平行主光轴。三条光线在像点精确交汇，实像/虚像两条光路自动切换；画布上标注 F/F′/2F/2F′ 与物距/像距/焦距刻度。
- **软停设计**：左右划调物距时在 **u=2f（等大成像点）** 与 **u=f（不成像点）** 处软停并 toast 提示"再划一次将越过"；前推/后拉微调光屏时，若光屏靠近清晰像距 v 会软停在 v 附近并提示"已停在清晰像距"，同向再推才越过。
- **8 类手势全接入**：`navigate` 左右划调物距 u ±5cm（软停 2F/F）；`adjust` 上下划调焦距 f ±5cm（切换镜头，软停 F/2F）；`fine_tune` 前推/后拉微调光屏位置 s ±2cm（对焦操作，与物距/焦距调节彻底分离）；`zoom` 双手拉合缩放观察视野 0.8×～2.5×（只改视图）；`toggle_play` 握拳/张掌定格光线传播；`toggle_info` 剪刀手开关三条特殊光线与焦点标注；`confirm` OK 捏合记录当前实验数据；`reset` 双拳→张掌复位到 f=10 / u=30 / s=15（记录保留）。
- **教学 UI**：左侧物距/焦距/光屏位置/放大率/像的性质实时参数卡，光屏清晰度百分比与"已对焦"绿色提示，右侧成像情境卡（照相机 / 投影仪 / 放大镜）、实验记录区（按情境着色）、底部 8 键手势坞、投影纯净模式（F 键概念）、5 关课堂闯关（看清倒立缩小实像 → u=2f 等大 → f<u<2f 放大 → u=f 不成像 → u<f 虚像放大镜）。
- **路由**：[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 新增 `GET /lens` → `FileResponse(lens_lab.html, Cache-Control: no-store)`。
- **案例注册**：[src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py) 新增 `builtin-convex-lens`（engine canvas2d，url `/lens`，version 1.0.0，8 类手势文案齐全）。
- **测试**：[tests/test_cases_platform.py](tests/test_cases_platform.py) 内置案例数断言 4→6、id 顺序断言补 `builtin-pendulum` 与 `builtin-convex-lens`、`/api/cases` total 6，新增 `/pendulum` 与 `/lens` 路由 200 及页面标题断言。
- **验收**：`pytest tests/test_cases_platform.py` 5 passed；全量 `pytest -q` **30 passed**；真机浏览器实测——默认 f=10 / u=30 → v=15.0cm、m=-0.50×、光屏 Q=100%（倒立缩小实像·照相机）；navigate 后 u=35 → v=14.0cm；adjust 换 f=15 → v=26.3cm、Q 降至 14%；fine_tune 推光屏 20→25→**26.3 软停**→31.3；键盘 u 35→30（2F 等大提示）→20（v=37.5）→15 触发 F 软停（v=∞ 不成像、光屏 Q=0%）；越过 F 后 u=10 → v=-30.0cm、m=+3.00×、正立放大虚像（放大镜）；confirm 记录、reset 复位（记录保留）、投影模式与课堂闯关均正常。

### 2026-12-08 16:41 | `feat`: 新增第五个官方案例「单摆的秘密」八手势钟摆实验室
- **新增页面**：[src/gesture_gcn/web/static/pendulum_lab.html](src/gesture_gcn/web/static/pendulum_lab.html)（2,000 行 / 85.7KB，Canvas2D 自绘，零外部依赖，仅引 `/static/gesture-sdk.js`）。可调摆长、摆球质量与释放角的单摆装置，10 个全振动自动计时并与理论周期同屏对比。
- **物理引擎**：`getPendulum()` 单一入口——小角度简谐近似 `T = 2π√(L/g)`、角频率 `ω = √(g/L)`、摆动 `θ(t) = θmax·cos(ωt)`；摆长 0.2～1.0m、摆球质量 10～500g、释放角 5～30°。实测周期由逐次过零自动计时得出（连续 10 个全振动，稳定段取平均），与理论值实时对比并显示误差百分比——学生亲手验证"周期与摆长有关、与质量无关"。
- **8 类手势全接入**：`navigate` 左右划调摆长 ±5cm（软停 0.2/1.0m）；`adjust` 上下划调摆球质量（10g 步进，软停 10/500g）；`fine_tune` 前推/后拉调释放角 ±1°（软停 5/30°）；`zoom` 双手拉合缩放观察视野 0.8×～2.5×（只改视图）；`toggle_play` 握拳/张掌定格摆动；`toggle_info` 剪刀手开关角度盘与物理标注；`confirm` OK 捏合记录一组实验数据；`reset` 双拳→张掌复位到 50cm/100g/10°（记录保留）。
- **教学 UI**：左侧理论周期 vs 实测周期对比与全振动进度点，右侧实时参数卡（摆长/质量/周期/实测），底部角度盘与摆球质量标签，实验记录区（记录摆长、质量、释放角与实测周期，可与理论值对比），底部 8 键手势坞，投影纯净模式（F 键概念），5 关课堂闯关（验证摆长影响周期 → 验证质量无关 → 实测 vs 理论 → 调释放角观察影响 → 记录完整数据）。
- **路由**：[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 新增 `GET /pendulum` → `FileResponse(pendulum_lab.html, Cache-Control: no-store)`。
- **案例注册**：[src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py) 新增 `builtin-pendulum`（engine canvas2d，url `/pendulum`，version 1.0.0，8 类手势文案齐全）。
- **验收**：真机浏览器实测——默认 L=50cm 理论 T₀=1.419s，10 次全振动实测 1.422s（误差 0.21%）；navigate 后 L=60cm 理论 1.555s、实测 1.561s、计数自动清零；同一摆长下质量 100g 与 200g 实测周期均为 1.422s（验证周期与质量无关）；adjust/fine_tune/confirm/reset 均生效且记录在复位后保留；投影模式与课堂闯关正常。

### 2026-12-08 14:48 | `feat`: 新增第四个官方案例「光的反射与折射」光学实验室
- **新增页面**：[src/gesture_gcn/web/static/optics_lab.html](src/gesture_gcn/web/static/optics_lab.html)（约 1,150 行，Canvas2D 自绘，零外部依赖，仅引 `/static/gesture-sdk.js`）。两种透明介质的水平分界面 + 实时入射/反射/折射三条光线，全部光学现象由物理规则自动产生。
- **物理引擎**：`getOptics(angleDegOverride)` 单一入口——反射角恒等于入射角；斯涅耳定律 `n1·sinθ1 = n2·sinθ2`；仅当 `n1 > n2` 时计算临界角 `θc = arcsin(n2/n1)`；`sinθ2 > 1` 时判定全反射（**无任何手动"全反射开关"**）。介质常量 air 1.00 / water 1.33 / glass 1.50 / diamond 2.42。
- **临界角软停**：跨过临界角时先停在 `θc`（折射角 90°）并 toast 提示"再划一次将进入全反射"，同向再划才越过；用 `state.stopHits.crit` 做一次性标记。介质切换、光路反转后若当前角已超新临界角，立即进入全反射并提示。
- **光路可逆**：`flipDirection()` 反转后把入射角设为反转前的折射角（`state.lastFlipFromAngle` 记录来源角），几何上严格沿原路径反向传播；toast 显示"新折射角 X° 与原入射角 Y° 对应"。
- **8 类手势全接入**：`navigate` 左右划调入射角 ±5°（0°～89°，软停不跨越临界）；`adjust` 上下划切换下方介质（水→玻璃→钻石）；**`fine_tune` 前推/后拉反转光路方向**（不是 zoom 别名）；`zoom` 双手拉合缩放观察视野 0.8×～2.5×（只改视图不改角度）；`toggle_play` 握拳/张掌定格光线传播；`toggle_info` 剪刀手开关法线/角度弧/临界角辅助线；`confirm` OK 捏合记录实验数据；`reset` 双拳→张掌复位（记录保留）。
- **渲染**：`rayGeometry()` 以入射点为原点做镜像与斯涅耳偏折、`drawArc()` 角度弧与数值标注、`drawPhotons()` 流动光子、全反射时 `tirBlend` 平滑淡出折射光并给反射光加强光晕。界面上方恒为空气、下方为待测介质（贴近课本标准光路图），反转光路时是光线上下翻转而非介质对调。
- **教学 UI**：右侧实时参数卡（入射角/反射角/折射角/临界角，全反射时折射角显示"— 全反射"）、实验记录区（按现象着色：普通/临界/全反射）、底部 8 键手势坞、投影纯净模式（F 键概念）、5 关课堂闯关（30° 验证反射定律 → 换玻璃比较偏折 → 反转验证可逆 → 停在临界角 → 越过观察全反射）。
- **路由**：[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 新增 `GET /optics` → `FileResponse(optics_lab.html, Cache-Control: no-store)`。
- **案例注册**：[src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py) 新增 `builtin-light-optics`（engine canvas2d，url `/optics`，version 1.0.0，8 类手势文案齐全）。
- **测试**：[tests/test_cases_platform.py](tests/test_cases_platform.py) 内置案例数断言 3→4，id 顺序断言补 `builtin-light-optics`，新增 `/optics` 路由 200 与页面标题断言。
- **验收**：`pytest tests/test_inference_and_web.py tests/test_custom_enrollment.py tests/test_cases_platform.py` **18 passed**；真机浏览器实测——空气→水 45° 折射角 32.12°（理论值一致）、玻璃 30°→19.47°、钻石 30°→11.92°、水→空气临界角 48.75°、60° 全反射、反转后新折射角回到 45.00°；软停实测 45°→48.75°→53.75°、反向回落到 48.75°。

### 2026-12-08 14:15 | `feat`: 接入官方 3D 生物光学显微镜案例，补齐 fine_tune 细准焦
- **新增页面**：[src/gesture_gcn/web/static/microscope_lab.html](src/gesture_gcn/web/static/microscope_lab.html)（143,916B / 3,342 行，从上游主干同步）。Three.js 全 3D 机械联动光学显微镜：4×/10×/40×/100× DIN 色环物镜转换器、粗准焦螺旋驱动载物台升降、明场/荧光双光源、四张生物玻片实时目镜成像；离线自包含，仅依赖 `/static/vendor/three.min.js` 与 `/static/gesture-sdk.js`。
- **路由**：[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 新增 `GET /microscope` → `FileResponse(microscope_lab.html, Cache-Control: no-store)`。
- **8 类手势对齐（新增 `fine_tune`）**：`ctrl.on("fine_tune")` 处理器插在 `zoom` 与 `toggle_play` 之间，`step = mag >= 350 ? 0.4 : 0.7`（粗调焦为 2.5/4.0，约为其 1/6），调用 `computeSharpness(focus, sp.optimalFocus, state.mag)` 在 toast 中回显"载物台位置 + 实时清晰度百分比"。`buildDock()` 在 `zoom` 后新增 `fine_tune` 条目（`👉👈 前推 / 后拉 · 细准焦螺旋微调 ( [ / ] )`）。
- **案例 manifest**：`SCIENCE_CASE_MANIFEST` 升 `schemaVersion "1.1"` / `version "2.0.0"`，gestures 补 `fine_tune`，summary 改为"支持 8 类语义手势"。
- **案例注册**：[src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py) 新增 `builtin-microscope-3d`（engine threejs，url `/microscope`），并为两个既有案例补 `fine_tune` 手势文案，使 3 个内置案例手势类别整齐对齐。
- **测试**：[tests/test_cases_platform.py](tests/test_cases_platform.py) 内置案例数断言 2→3，新增案例 id 顺序断言、每案例 8 类手势集合断言、`/microscope` 路由与页面标题断言，`engine="threejs"` 过滤断言改为按 id 集合比较。
- **验收**：`pytest tests/test_inference_and_web.py tests/test_custom_enrollment.py tests/test_cases_platform.py` **18 passed**；真机浏览器验证 `/microscope` 渲染正常（THREE.js 可用、3D 画布 1 个、dock 8 个动作键），点击 `fine_tune` 实测载物台 54.7→55.4、清晰度 87%→89%。

### 2026-12-08 11:00 | `feat`: 教学手势语义升级——fine_tune 解绑缩放、confirm 改案例内记录、相变软停与三视图（参考 Kimi 教学案例方案）
- **设计原则**（参考《三个教学案例手势交互方案》）：一个手势只控一个物理量；离散步进优先；每次手势至少 2 种即时反馈（toast + 音效 + 视觉高亮）。
- **动作协议 7→8 类（v1.1）**（[src/gesture_gcn/inference/actions.py](src/gesture_gcn/inference/actions.py)）：
  - 新增 `fine_tune`（精细调节）语义动作，`default_gestures = ["dynamic_push", "dynamic_pull"]`，`params = {"delta": "+1 (前推) | -1 (后拉)"}`；`zoom` 的 default_gestures 移除 dynamic_push/dynamic_pull（前推/后拉与缩放彻底解绑）；`DEFAULT_GESTURE_ACTION_MAP` 同步改映射。
  - `confirm` 语义改为案例内确认/记录（`zh: "确认 / 记录"`），不再切换实验；`protocol_version` 升至 `"1.1"`。
- **前端 SDK**（[src/gesture_gcn/web/static/gesture-sdk.js](src/gesture_gcn/web/static/gesture-sdk.js)）：`DEFAULT_GESTURE_MAP` push/pull → `fine_tune`；`emitAction` 连续动作节流集合加入 `fine_tune`；键盘兜底新增 `[` / `]` 触发 `fine_tune` delta ∓1。
- **互动实验室**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)）：
  - **太阳系**：聚焦地球时 `adjust`（上下划）改为公转位置 ±15°（`solar.angles[3] ± π/12`，HUD 实时显示节气名），未聚焦时仍调流速；`fine_tune` 环绕观察视角（`targetCamYaw ± 0.31` ≈ ±18°）；`confirm` 在地球公转轨道钉金色节气观察点旗标（`solar.marks`，上限 6，投影纯净模式可见，`drawSolar` 用 `project3DToScreen` 绘制）；`reset` 清空旗标。
  - **水的三态**：`navigate`（左右划）切换三种观察视图（宏观烧杯/微观分子/温度—时间曲线，`viewMode` + `viewBlend` 平滑插值，烧杯/微观圆/曲线窗三权重交叉过渡，曲线窗从小窗 268×108 生长为居中主视图）；`adjust`（上下划）改为 ±5℃ 并新增 `stepWaterTemp()` 相变软停（0℃/100℃ 首次停在观察点 + toast 提示 + 温度数字金色闪烁，同向再划才越过；预设按钮同规则）；`fine_tune` 调时间流速档位 `WATER_SPEED_STEPS = [0.25, 1, 4]`（`updateWater` 全部动力学乘 `speedScale`）；`confirm` 在曲线上记录实验点（`water.marks` 上限 8，含温度/物态/编号，红点+红圈绘制并随曲线窗口滚动，自动切到曲线视图）；`reset` 清空记录/软停状态/视图/流速。
  - HUD 文本抽出 `syncHudText()` 供主循环 ~4Hz 轻量刷新（节气、相态、视图、流速实时变化）；手势坞两场景均加入 `fine_tune` 条目并更新 hint；课堂闯关更新为 6 个任务（新增"OK 标记节气观察点"与"曲线视图记录实验点"）。
- **自定义录入与案例平台**：
  - [src/gesture_gcn/inference/custom_registry.py](src/gesture_gcn/inference/custom_registry.py)：`SEMANTIC_ACTION_PRESETS` 新增 `fine_tune_push` / `fine_tune_pull` 预设（录入下拉自动出现），`_SEMANTIC_SHORT_ZH` 加 `"fine_tune": "微调"`，confirm 预设文案同步更新。
  - [src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py)：两个内置案例（v2.1.0）的 gestures 元数据与 AI 提示词模板改为 8 类动作语义；manifest 模板 schemaVersion 升 `1.1` 并加 `fine_tune` 字段。
- **验收**：`pytest tests/test_inference_and_web.py tests/test_custom_enrollment.py` **13 passed**（含语义动作 API、science_lab 动作断言与自定义映射行为回归，`issubset` 断言天然兼容新增动作）。

---

## 2026-12-07

### 2026-12-07 16:01 | `fix`: 优化剪刀手识别判据，消除倾斜/微弯/窄 V 场景下误判为握拳
- **问题现象**：比出剪刀手（`static_peace`）时，若手指略微朝镜头倾斜产生 2D 透视缩短、指尖略微自然弯曲或双指张角偏窄，有概率被误判为握拳（`static_fist`）。
- **根因定位**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：
  1. 倾斜/微弯剪刀手（`r_idx/r_mid ≈ 1.15–1.35`、`s ≈ 0.72–0.84`）同时落空距离轨（`≥ 1.45`）与骨骼轨（`≥ 0.85`），导致 `_is_nonfist_pose` 为 `False`、进而命中 `is_fist_pose` 并被 ×1.35 放大；
  2. `peace_min_tip_gap = 0.40` 过严（实录 7 条 `static_peace` 中 4 条未命中），且 `is_peace_pose` 前两指未接入骨骼外伸判据、2D 夹角上限 `75°` 易被透视缩短突破；
  3. 未命中 `is_peace_pose` 但命中 `is_nonfist_pose` 时，`static_peace` 被叠乘 `0.06 × 0.04 = 0.0024` 而 `static_fist` 仅乘 `0.04`，导致 `static_fist` 权重反超 `static_peace` **16.7 倍**。
- **核心改动**：
  - 新增 `_is_asymmetric_front2_pose()` 并接入 `_is_nonfist_pose()` 与 `is_peace_pose`：当食指与中指均朝掌外伸展（`out ≥ 0.35`、`min(r_idx, r_mid) ≥ 1.15`、`s ≥ 0.70`）且显著长于收拢的无名指/小指（`r_front2 - r_back2 ≥ 0.38`）时，直接阻断 `static_fist`（含 OOD 兜底）并允许识别为 `static_peace`。
  - 校准 `is_peace_pose` 门控：`peace_min_tip_gap` 从 `0.40` 调整至 `0.30`（仍稳定拦截并拢双指 `~0.21`），`peace_angle_deg` 上限放宽至 `85.0°`，前两指伸直与后两指弯曲接入统一伸直判据。
  - 修正权重倒挂：在 `is_peace_pose` 或 `is_asymmetric_front2` 条件下对 `static_fist` 同步叠加 `0.08` 压制因子，消除边界帧 `static_fist` 反超。
  - 在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 补充倾斜微弯剪刀手（含高握拳先验对抗）与窄 V 权重回归测试。
- **验收**：实录 11 类样本 **48/48（100%）**，7 条 `static_peace` 置信度提升至 `0.998–1.000`（`static_fist` 泄漏概率降至 `0.0000`）；倾斜微弯剪刀手压力测试 **12/12** 全部命中 `static_peace`；`single_point_acceptance_probe.py` 全项 100%、`swipe_regression_probe.py` 576/576、`pytest -q` **30 passed**。

---

## 2026-12-04

### 2026-12-04 23:50 | `fix`: 复核并加固 v0.3.0 远距离 ROI 链路与非握拳/点赞识别
- **前端 ROI 级联与精度修复**（[src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html)）：
  - 移除无节流重复调用的 `detectCoarseAtHighRes()` 及死代码，按成本递增重排级联：**整帧检测 → 仅对整帧小手 ROI 精修 → 追踪 ROI 搜索（单尺度 1 次推理）→ 节流/退避候选扫描（按需拷贝 `candSourceCanvas`）→ 节流/退避滑窗扫描（`180ms–800ms`）**，消除无人/无手时每帧触发数十次推理的 CPU/GPU 过载。
  - 修复 `detectInRoi()` 双手筛选混用 ROI 局部坐标与整帧参考坐标的 Bug，改为反变换回整帧坐标后匹配；修复 `remapLandmarksToFullFrame()` 深度反变换为 `full_z = roi_z * roiW`；裁剪框改先算宽高再钳位，避免边缘丢弃。
  - 透传 `roiRes.handednesses` 替代硬编码 `"Right"`，修复双手 `roiLastBox` 槽位覆盖；追踪保持收敛为 `ROI_TRACK_HOLD_FRAMES=1`（减少远距动态划动冻结跳变）；收敛精修门槛 `ROI_MAX_PALM_RATIO=0.15`、`ROI_PAD_FACTOR=1.65`、`ROI_TARGET_PX=480`、`ROI_MAX_PX=640`；新增 `resetRoiState()` 在关闭开关与停止会话时统一清理状态。
- **后端非握拳与点赞真机回归修复**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：
  - 见下方 #8 条目：补充骨骼轨朝向外伸门控、改为全 16 关节净空的旋转无关点赞判据、加固 `is_ok_pinch_pose` 后三指下限、恢复 `in_place_finger_flex` 张掌兜底地板，并在无 `static_idle` 的 11 类生产权重下阻断静止幽灵划动溢出；本地真实录制 11 类样本 **48/48（100%）** 零退化。

### 2026-12-04 16:30 | `fix`: 非握拳多指组合与点赞不再被误判为握拳（issue #8）
- **问题现象**：#7 落地后"仅伸食指"已能正确降级为无动作，但伸出食指以外的任意组合（单伸无名指 / 小拇指 / 中指、食+小拇指、食+中+无名指、中+无名指）仍被判为 `static_fist` 并触发误控；点赞（竖拇指、四指收拢）同样被判握拳。
- **根因**：`_is_single_point_pose` 是白名单式判据，只认"仅食指伸出"；`is_fist_pose` 名义上是四指上限、实际只有 `r_idx` 一条被检查；命中后还会被 ×1.35 / ×3.0 放大，并叠加 0.18 兜底地板，压制形同虚设；fist 被压下后 `dynamic_grab_close` 会在静止窗口顶替（幻影抓握换标重演）。整套姿态判据里没有"这根手指到底伸直没有"的单一事实来源。
- **统一伸直判据（两轨取高者）**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：
  - 距离轨：`r_f = 指尖到腕距离 ÷ 掌长 ≥ 1.45`；
  - 骨骼轨：`s_f = dist(MCP, TIP) ÷ (|MCP-PIP| + |PIP-DIP| + |DIP-TIP|) ≥ 0.85` **且指尖朝掌外伸展**（`out_f = cos(MCP→TIP, wrist→MCP) ≥ 0.25` 且 `r_f ≥ 1.05`），防止正对镜头握拳在 2D XY 投影下形成共线折返而被误判为伸直；链退化（`path < 0.25×掌长` 或 PIP 全零）返回 None 按"不伸直"处理。
  - 新增 `FINGER_CHAINS` 与 `_is_finger_extended()`，新增 `_is_nonfist_pose()`：**任意一根**手指伸直即判非握拳组合——这是从"特定手指"升级为"任意手指"的核心。
  - `_is_single_point_pose` 改写：食指走统一判据（保留 `single_point_min_index_ratio=1.45` 独立标定），其余三指须"距离 ≤ 1.30 且统一判据不伸直"，去掉 `tip_gap ≥ 1.00` 硬门槛；同步加固 `is_ok_pinch_pose`，要求后三指最短距离 `min(r_mid, r_ring, r_pinky) ≥ 1.25`，避免单伸中指/无名指在拇指靠食指时误触 OK。
- **拇指三重门（点赞/倒赞修复，旋转无关解剖学判据）**：`_is_nonfist_pose` 追加 `_is_thumb_extended()`——伸直度门 `s_thumb ≥ 0.85`（拦拇指搭在指背的握拳）、外伸长度门 `thumb_len_ratio ≥ 0.75` 且 `r_thumb ≥ 1.10`（拦缩在掌内的短拇指）、**全 16 关节净空门** `thumb_finger_clearance ≥ 0.42`（拇指尖到四指全部 16 个关节 `5..20` 的最近距离 ÷ 掌长；真握拳中拇指靠在食指 MCP/PIP 仅 `0.04~0.17`，真实侧面/斜向点赞与倒赞均 `≥ 0.65`，无需硬性假设拇指与掌轴平行）。新增 `THUMB_CHAIN=(1,2,3,4)` 与 `_thumb_geometry()`。
- **六处拦截**：`is_fist_pose` 追加 `and not is_nonfist_pose`；`static_fist` 分支命中非握拳组合压 ×0.04 且不进入 ×1.35/×3.0 加权；`dynamic_grab_close` 改为 `is_peace_pose or (max_close_drop < 0.14 and (motion_energy < 0.030 or is_nonfist_pose))` → ×0.04；内置静态类（peace / open_palm / ok_pinch）在自身几何判据未命中时同样 ×0.04（不影响自定义静态类与 `static_idle`），静止无位移时的 `dynamic_swipe_*` 同步压低，防止无 `static_idle` 的 11 类生产权重在轻微手抖下溢出为幽灵划动；`in_place_finger_flex` 仅对 `static_fist` 保持 `is_fist_pose` 门控、完整保留 `static_open_palm` 0.18 兜底地板；OOD 安全网：静态 top-1 为 `static_fist` 且命中非握拳组合 → 直接输出 `static_idle`。
- **参数化**：`__init__` 新增 `nonfist_min_ratio=1.45`、`nonfist_min_straightness=0.85`、`nonfist_min_outward_cos=0.25`、`nonfist_min_bone_ratio=1.05`、`nonfist_fist_weight=0.04`、`thumb_min_finger_clearance=0.42`、`thumb_min_length_ratio=0.75`、`thumb_min_wrist_ratio=1.10`，`from_checkpoint` 保持兼容；两个探针的 `make_stub()` 同步补齐字段。
- **验收**：本地真实录制 11 类样本（`data/custom_gestures.json` 48 条）**48/48（100%，含 7/7 真实握拳零退化）**；6 类多指组合各 40 组 → 6×40/40 全部 `static_idle`；侧面/斜向点赞与倒赞 → 全部 `static_idle`；正面紧握拳与贴指握拳对抗样本 → 全部 `static_fist`；真握拳 30/30、剪刀手 30/30、OK 捏合 30/30、单指 50/50 零退化；滑动回归矩阵 576/576 全过；`pytest tests -q` 30 passed。
- **实施中的两个坑**：`static_idle` 若一并 ×0.04 会让四静态标签塌到同权（归一化后 0.25/0.25/0.25/0.25），必须保持全权；探针 curl 模板若把 PIP 也折向掌心会造出 `chord/path ≈ 0.96` 的假弯曲，导致真握拳被骨骼轨误判为伸直（4/30 被降级），修正为"PIP 保持原位、只折 DIP/TIP"后恢复 30/30。
- **未做**：真人摄像头手测（本环境无摄像头）、第 12 类组合手势的真实训练数据（P1）、开放集识别与逐指伸展度显式特征（P2）。

### 2026-12-04 12:30 | `fix`: 远距离手势识别彻底修复（候选定位链路从未生效 + ROI 推理图永久失效）
- **问题现象**：用户反馈"一旦距离过远就识别不到手势了，甚至连手都识别不到了"。上一轮引入的"肤色/运动候选定位 + 紧裁放大"方案**在代码层面从未真正运行过**，因此远距离识别没有任何改善。

- **根因 1（致命）**：`findSkinBlobs()` 与 `findMotionPeaks()` 中 `const workH = Math.max(1, Math.round(workH * srcH / srcW));` —— `workH` 在**自身初始化器**中被引用，触发 JavaScript 暂时性死区（TDZ）`ReferenceError`。该异常被上层 `catch (_) {}` **静默吞掉**，导致整套候选定位链路每次调用都直接失败。
  - 修复：改用 `srcW` 计算 `workH`。
  - 验证：修复后肤色块定位中心误差 < 1%（真值 cx=0.497 / 实测 cx=0.497），手占画面 3% 时仍能定位到 32px 宽的连通块。

- **根因 2（致命）**：ROI 实例使用 `runningMode: "VIDEO"`，而 MediaPipe VIDEO 模式有两个致命约束：
  1. **时间戳必须严格递增**——同一候选要多尺度试探（`probeCandidate` 试 3 尺度 × 最多 5 候选）极易复用同一 `ts`，触发 `Packet timestamp mismatch`，**使整个推理图永久失效**；
  2. **按图像相似度做帧去重**——相邻 ROI 裁剪图高度相似，被判为"同一帧"直接跳过，精修静默失效。
  - 修复：ROI 实例改为**无状态 `runningMode: "IMAGE"`**。ROI 探测本质是"对已知位置的裁剪图做一次独立分类"，不需要时序跟踪，从根上消除这两类问题；同时 `detectInRoi()` 改用 `detect()` 调用，检出阈值放宽到 `0.35/0.30/0.30`。主检测实例仍保留 `VIDEO` 模式以利用时序跟踪稳定关键点。

- **根因 3**：运动检测**从未把当前帧写回"上一帧"缓存**（`motionPrevCanvas` 只在初始化时写过一次），导致 `prev` 永远是第一帧，运动峰值完全失去意义。
  - 修复：在 `findMotionPeaks()` 末尾回写 `motionPrevCanvas`。

- **根因 4**：运动检测阈值 `thr = mean * 2.5` **没有绝对下限**。静止画面时 `mean = 0` → `thr = 0` → 每个像素都是"局部极大"，一次性吐出 **13904** 个假峰，把后续所有探测预算耗在噪声上。
  - 修复：`thr = Math.max(mean * 2.5, 12)`，并增加贪心 NMS（半径 8）把连续变化区域压成单个峰。

- **根因 5**：NMS 的贪心循环**在达到 `peaksLimit` 时提前退出**。手移动时"旧手位置"与"新手位置"两块区域差值强度**完全相等**，排序时旧位置（像素索引小）排在前面，一旦达到上限就提前退出，真正的新手位置永远拿不到候选（表现为"手一动就跟丢"）。
  - 修复：先做完整 NMS，最后再按强度截断。

- **根因 6**：`isPlausibleHand()` 的 `relaxed` 分支 `minPalmLen = 0.020` / `minSpan = 0.014`。实测远距离手掌长可低至 **0.0154**、包围盒宽 **0.0161**，被**二次丢弃**——表现为"定位器明明命中了，但界面上就是没有手"。
  - 修复：`relaxed` 下限放宽至 `0.004`（ROI 候选的手掌几何已被 MediaPipe 在放大图上验证过，尺寸下限只用于剔除完全坍缩的噪声）。

- **根因 7**：新入场的手需**连续 3 帧**（`HAND_CONFIRM_FRAMES`）才确认。远距离手的检出天然是间断性的，永远凑不满 3 帧 → 识别不到。
  - 修复：`roiFlag`（ROI 独立验证过的候选）随候选传入 `resolveHandAssignments`，`onHandResults` 中 ROI 确认的候选**跳过 3 帧门槛**，1 帧即生效。

- **根因 8**：候选合并缺失——肤色块与运动峰经常指向同一个手，未去重导致同一只手占用 2~3 个候选名额，把有限探测预算浪费在一处。
  - 修复：`scanGridForHand()` 增加空间重叠合并（肤色候选优先，因其带尺寸信息）。

- **新能力 · 第 5 级滑动窗口扫描**（`slideWindowScan()`）：
  - **实测数据**（1280×720 合成帧，手宽占画面宽度比例）：

    | 手占比 | 手像素宽 | 整帧检测 | 192px 滑窗 | 肤色定位+紧裁 |
    |---|---|---|---|---|
    | 40% | 512px | HIT | MISS | HIT |
    | 8% | 102px | HIT | HIT | HIT |
    | 5% | 64px | MISS | HIT | HIT |
    | 3% | 38px | MISS | HIT | HIT |
    | 2% | 26px | MISS | HIT | HIT |

  - **原理**：MediaPipe 手掌检测器把输入缩放到 ~192px 宽，检出条件是"手宽 / 输入画布宽 ≥ 5%~6%"。整帧 1280 宽需 173px 宽的手；而切成 **192px 小窗**送进去，同样的手只需 **26px** 即可检出——**检出下限压低 6.6 倍**。
  - **与旧 3×3 网格的本质区别**：旧网格把画面切成 9 个 426px 大块，手在块内相对比例几乎不变，且手在格线上会被切成两半（命中率 1/25）；本实现用 **192px 小窗 + 96px 步长（50% 重叠）**，既提升相对比例又避免边界截断，实测 5 档全部 HIT。
  - **性能**：1280×720 下 `192px` 窗 / `96px` 步长为 13 列 × 7 行（91 窗）；通过 `ROI_SLIDE_INTERVAL_MS=180`（连续空扫退避至 `800ms`）按行分帧摊销，有手在场时优先由追踪级单次推理命中，不拖垮帧率。

- **摄像头采集分辨率**：`requestCameraStream()` 从固定 640×480 改为**优先请求 1280×720**（依次降级 960×540 → 640×480 → 默认）。手越远其绝对像素数越少，采集分辨率越高，同距离下紧裁放大能恢复的细节越多，检出下限越低。

- **肤色块过滤**：新增尺寸上限（宽/高 ≤ 0.55），剔除"脸部/裸露手臂"形成的巨大肤色块，避免其占满候选预算导致真正的小手排不上队。

- **端到端实测**（真实手部照片，完整走 `findSkinBlobs → 紧裁放大 → HandLandmarker → isPlausibleHand`）：

  | 手占画面宽度 | 手像素宽 | 整帧检测 | 候选定位 | 紧裁检出 | 手掌长 | `isPlausibleHand(relaxed)` |
  |---|---|---|---|---|---|---|
  | 40% | 512px | HIT | 1 块 | HIT | 0.2823 | PASS |
  | 8% | 102px | HIT | 1 块 | HIT | 0.0519 | PASS |
  | 5% | 64px | MISS | 1 块 | HIT | 0.0353 | PASS |
  | 3% | 38px | MISS | 1 块 | HIT | 0.0215 | PASS |
  | 2% | 26px | MISS | 1 块 | HIT | 0.0154 | PASS |

  **结论**：手占画面宽度低至 **2%（26px）** 仍可被完整检出并通过几何过滤，而整帧检测在 5% 以下即失效。

- **文件**：[src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html)

### 2026-12-04 10:05 | `feat`: 手部 ROI 二次放大（远距离手势识别增强）
- **问题定位**：前端视频循环把摄像头画面统一缩放到 `MAX_PROC_WIDTH_FAST=320` / `MAX_PROC_WIDTH_HQ=480` 再送入 MediaPipe。手在画面中占比过小（远距离）时，缩放后仅剩十几像素，导致 `HandLandmarker` 直接漏检或关键点剧烈抖动，表现为"远处完全识别不到"。同时前端 `isPlausibleHand()` 的手掌尺寸下限（`palmLen < 0.048`）会把远处小手直接过滤掉。
- **ROI 二次放大机制**（[src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html)）：
  - 新增 `handBoundingBox()` / `palmAspectRatio()` / `remapLandmarksToFullFrame()` / `detectInRoi()` / `refineHandWithRoi()` / `applyRoiRefinement()` / `searchHandInTrackedRoi()` 共 7 个辅助函数，以及可复用的 `roiCanvas` 离屏画布。
  - **精修模式**：整帧检测到手后，若手掌长度/画面对角线 ≤ `ROI_MAX_PALM_RATIO`（0.15），围绕手框裁剪 `ROI_PAD_FACTOR`（1.65）倍的 ROI，放大到 `ROI_TARGET_PX`（480px，上限 `ROI_MAX_PX=640`）后再跑一次 `HandLandmarker`，在整帧坐标系下取与原手位置最接近的那只（避免双手同框时张冠李戴），最后把 ROI 内归一化坐标反变换回整帧坐标系。
  - **追踪式 ROI 搜索**：整帧完全漏检时，沿用上一帧手位框在 ROI 内继续搜索（`ROI_TRACK_MAX_AGE_MS=60000`、`ROI_TRACK_HOLD_FRAMES=1`、连续无命中 `2500ms` 放弃），打破"检不到 → 无 ROI → 永远检不到"的死锁，让极远处的手也能持续被跟住。
  - **坐标契约不变**：ROI 内关键点经 `remapLandmarksToFullFrame()` 反变换回整帧归一化坐标（`full_x = roi_x0 + roi_x * roiW`，`full_y = roi_y0 + roi_y * roiH`，`full_z = roi_z * roiW`），后端 WebSocket 协议与模型输入格式完全无需改动。
- **配套修复与健壮性**：
  - **MediaPipe 时间戳冲突修复**（关键 Bug）：`detectForVideo` 要求所有输入帧时间戳严格递增，原实现中 ROI 复检使用 `ts+1`/`ts+2` 但未同步 `lastVideoTs`，导致下一帧整帧检测时间戳与 ROI 复检重复，抛出 `Packet timestamp mismatch` 并使整个推理图永久失效。新增 `nextMpegTs()` 统一分配全局单调递增时间戳，同时将 ROI 实例独立为无状态 `IMAGE` 模式。
  - **推理图自愈**：ROI 精修或整帧检测抛错时标记 `handLandmarkerNeedsRebuild`，下一帧自动重建 `HandLandmarker` 实例（新增可复用的 `createHandLandmarker()`），避免一次异常导致手部识别永久失效。
  - **阈值放宽**：`isPlausibleHand()` 新增 `relaxed` 参数，仅对来自 ROI 精修/追踪搜索的候选放宽手掌尺寸下限（0.048→0.004）、掌宽比与指节弧长约束；新入场的手仍保持严格阈值，防人脸/背景误检能力不变。
  - **质量校验**：ROI 精修结果需通过位置漂移校验（≤ROI 尺寸 35%）与手掌尺度一致性校验（相对偏差 ≤85%），否则丢弃并沿用整帧结果。
- **UI**：高级设置新增「手部 ROI 二次放大（远距离识别）」开关（默认开启，持久化至 `localStorage`），关闭时自动清空 ROI 追踪状态。
- **实测效果**（真实手部图像，320×240 处理画布）：手掌占比 0.048 / 0.038 时 ROI 精修成功，反变换后位置漂移仅 0.0007~0.0028、尺度一致；极远场景（整帧漏检）经追踪式 ROI 成功找回 21 个关键点。模型层面置信度对比：极远距离下 0.796 → **0.833**（+4.7%），中远距离 0.870 → **0.884**（+1.6%），分类结果保持一致。

---

## 2026-12-03

### 2026-12-03 23:32 | `chore`: 整理项目目录结构，归档文档、跨平台启动脚本与回归探针
- **文档归档至 `docs/`**：将根目录的 `AGENT.md`、`AGENT_DEPLOY.md`、`CHANGELOG.md`、`ROADMAP.md`、`UPDATES.md` 统一收归到 `docs/`，根目录仅保留 `README.md`。
- **启动脚本按系统分目录存放**：新建 `launchers/macos/`（存放 `start_web.sh`、`start_pc_controller.sh`、`start_overlay.sh`）与 `launchers/windows/`（存放 `start_web.bat`、`start_pc_controller.bat`、`start_overlay.bat`），并同步修正脚本内部定位项目根目录的相对路径（`../..` / `..\..`）。
- **探针、备份与单测同步**：将 `scripts/single_point_acceptance_probe.py`、`scripts/swipe_regression_probe.py` 移至 `scripts/probes/` 并修正模块导入路径；将旧版备份 `data/custom_gestures.bak_12cls.json` 归档至 `data/backups/`；同步更新 `README.md`、`docs/AGENT.md`、`docs/ROADMAP.md`、前端连接失败提示中的路径引用，并更新 `tests/test_inference_and_web.py` 中首页入口断言至 `/cases`。

### 2026-12-03 23:20 | `feat`: 统一「🔬 互动实验室」入口至案例共享平台（`/cases`）并同步全量文档
- 将 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 顶栏入口按钮更名为 `🔬 互动实验室 ↗` 并直接指向案例平台 `/cases`。
- 调整 [src/gesture_gcn/web/static/cases_hub.html](src/gesture_gcn/web/static/cases_hub.html) 顶栏标题为 `🔬 互动实验室 · 案例平台`，移除冗余直跳按钮，统一从平台卡片点击 `▶ 进入教学案例` 打开官方标杆或教师上传案例；在 [src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html) 顶栏提供 `← 返回互动实验室` 返回入口。

### 2026-12-03 23:19 | `feat`: 升级多角度手势录制、3D 视角数据增强、左右手镜像与录制方法指南 (`f73feab`)
- **3D 视角数据增强与可选左右手镜像**（[src/gesture_gcn/inference/recorder.py](src/gesture_gcn/inference/recorder.py)、[src/gesture_gcn/inference/custom_registry.py](src/gesture_gcn/inference/custom_registry.py)）：
  - 升级 `_augment_raw_sequence`：绕手部局部质心执行 **3D 偏航（Yaw ±22°）+ 俯仰（Pitch ±16°）+ 滚转（Roll ±10°）** 视角旋转，保留划动方向性的同时显著提升偏角与站位鲁棒性。
  - 新增 `mirror_raw_sequence` 与自定义手势 `mirror_hands` 配置（静态手势默认开启，动态手势默认关闭可手动切换），单手录制后自动水平镜像覆盖左右手。
  - 新增 `CustomGestureStore.add_multi_angle_clips()`，支持将 1 次连续慢转手腕录制自动切分为 4 个重叠视角片段（`num_slices=4`）。
- **多视角原型匹配升级**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：
  - `CustomPrototype` 将静态几何特征从单一均值升级为多视角集合 `sample_finger_profiles`（取最佳匹配视角得分），并在 `build_prototype` 中按需自动注入镜像样本，避免正/侧/背面视角互相平均糊掉。
- **Web Studio 多角度引导录制与自动方法提示**（[src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html)、[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)）：
  - **静态手势（6 秒慢转 · 自动切 4 视角）**：1 次录制 6 秒（每角度 1.5 秒），画面顶部正中显示醒目悬浮引导横幅 `.rec-guide-banner`（`正面 → 向左转 → 向右转 → 微倾/翻背`）；补录模式为 4 秒 2 视角。
  - **动态手势（3 条独立连录 · 防回手污染）**：自定义与内置 11 类校准页签均按动/静态自动切换录制模式，动态手势采用 3 次独立 1 秒录制 + 停顿回手 + 方向校验，避免回手动作污染方向样本。
  - **录制方法指南弹窗**：点击「✨ 自定义手势录入」或「🧪 内置 11 类校准」页签时自动弹出指南卡片，并在弹窗底部与「⚙️ 高级设置」提供双向同步的「不再自动弹出 / 立即查看指南」开关（持久化至 `localStorage`）。
  - 同步优化 [src/gesture_gcn/web/static/cases_hub.html](src/gesture_gcn/web/static/cases_hub.html) 与 [src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html) 导航入口文案，并在 [tests/test_custom_enrollment.py](tests/test_custom_enrollment.py) 新增 3D 视角增强、64 帧自动切 4 视角与左右手镜像原型识别端到端测试。

### 2026-12-03 20:59 | `feat`: 新增面向用户的自定义手势录入、双模式高精度识别与双端动作热绑定 (`06fae33`)
- **双模式识别架构（完整保留内置 11 类手势）**（[src/gesture_gcn/models/network.py](src/gesture_gcn/models/network.py)、[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)、[src/gesture_gcn/inference/recorder.py](src/gesture_gcn/inference/recorder.py)）：
  - **秒级原型匹配**：模型新增 `extract_embedding` / `forward_with_embedding`，识别器新增 `CustomPrototype` 融合推理（GCN 嵌入余弦相似度 + 6 维尺度无关手指几何特征 + 动静态运动能量门控），录完 0 秒激活且不覆盖原有 11 类手势。
  - **热启动增量融合训练**：新增 `CustomGestureStore.train_incremental()`，迁移预训练骨干与相对形状分支权重、直拷旧类分类头行、对新类执行原型权重印刻（Weight Imprinting），并与内置 11 类真实样本联合回放微调。
- **自定义手势注册表与双端热绑定**（[src/gesture_gcn/inference/custom_registry.py](src/gesture_gcn/inference/custom_registry.py)、[src/gesture_gcn/inference/actions.py](src/gesture_gcn/inference/actions.py)、[src/gesture_gcn/overlay/manager.py](src/gesture_gcn/overlay/manager.py)、[scripts/pc_controller.py](scripts/pc_controller.py)）：
  - 持久化至 `data/custom_gesture_registry.json`，保护内置 11 类 ID 不可覆盖；支持同时绑定 **电脑/PPT 动作（含自定义组合热键）** 与 **科学实验语义动作（`/ws/actions`）**，通过 `/ws/events` 内联 `pc_action` 实现免重启热生效，并在桌面圆形悬浮窗自动显示自定义中文名与功能简称。
  - 新增 `/api/custom-gestures` 全套 CRUD、样本采集与 `/api/custom-gestures/finetune` 接口，并在 Web Studio 右侧面板上线浅色主题适配的「✨ 自定义手势录入」与「🧪 内置 11 类校准」双页签界面及 [tests/test_custom_enrollment.py](tests/test_custom_enrollment.py) 单元测试。

### 2026-12-03 16:39 | `docs`: 沉淀 `science-teaching-case` AI 教学案例生成 Skill（`5fa6d29`）
- 新增 [.agents/skills/science-teaching-case/SKILL.md](.agents/skills/science-teaching-case/SKILL.md)、标准化插件协议 [references/case-plugin-spec.md](.agents/skills/science-teaching-case/references/case-plugin-spec.md)（`ScienceCase v1.0`）与开箱即用单文件模板 [examples/case-template.html](.agents/skills/science-teaching-case/examples/case-template.html)，沉淀离线 3D/2D 渲染、7 类语义手势映射、物理防卡死与零遮挡 UI 规范。

### 2026-12-03 16:36 | `feat`: 精修 3D 太阳系与水分子物理实验室并搭建教师案例共享上传平台（`45cd6b6`）
- **离线 3D 太阳系升级**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)、[src/gesture_gcn/web/static/vendor/three.min.js](src/gesture_gcn/web/static/vendor/three.min.js)）：本地离线打包 Three.js r149，构建真 3D 太阳系（程序化星球贴图、地球云层与菲涅尔大气光晕、土星卡西尼环缝、火星-木星小行星带、1800 颗 3D 星空及鼠标拖拽 3D 旋转视角）；地球特写新增恒定 23.5° 地轴倾斜、太阳平行光束及左下角联动 **☀️ 操场立竿见影** 与 **🌙 实时月相** 小窗。
- **水的三态物理与视觉精修**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)）：宏观烧杯补齐硼硅玻璃高光、50–200 mL 刻度、结冰体积膨胀约 9%、沸腾前气泡上升变小 vs 沸腾时由小变大涟漪与冷玻璃片液化滴落；微观水分子升级为固态六边形中空晶格与液/气态恒温器驱动弹性碰撞、热对流及逐步蒸发；新增 **📈 实时温度—时间曲线**、**🎯 课堂互动闯关**、**🔊 Web Audio 拟真音效** 与 **📺 投影纯净模式**（快捷键 `F`）。
- **教师科学案例共享与上传平台原型**（[src/gesture_gcn/web/case_store.py](src/gesture_gcn/web/case_store.py)、[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)、[src/gesture_gcn/web/static/cases_hub.html](src/gesture_gcn/web/static/cases_hub.html)）：新增 `GET /cases`（`/hub`）、`GET /cases/{case_id}`、`GET /api/cases`、`POST /api/cases/upload`、`DELETE /api/cases/{case_id}` 与 `GET /api/cases/prompt-template`，自动安全解析 `window.SCIENCE_CASE_MANIFEST` 并校验离线与手势 SDK 合规性；补充 [tests/test_cases_platform.py](tests/test_cases_platform.py) 5 项单测全绿。

## 2026-12-02

### 2026-12-02 16:53 | `fix`: 美化 Web Studio「小学科学互动实验室」入口按钮样式
- 修复 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 中 `<a>` 入口链接未命中 `button.orb-btn` 选择器导致渲染为默认紫色超链接文字的问题，新增专属 `a.science-btn` 星云紫粉渐变胶囊按钮样式（覆盖 `:link`/`:visited`，带柔和发光阴影、悬停微浮动画与外链箭头 `↗`）。
- 同步加固 [src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html) 顶部返回链接 `.studio-link` 的 `:visited` 与悬停高亮样式。

### 2026-12-02 16:45 | `feat`: 抽象手势语义交互 API（`/ws/actions` + `gesture-sdk.js`）并新增小学科学互动实验室（`/science`）
- **语义手势交互抽象层**（[src/gesture_gcn/inference/actions.py](src/gesture_gcn/inference/actions.py)、[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)、[src/gesture_gcn/web/static/gesture-sdk.js](src/gesture_gcn/web/static/gesture-sdk.js)）：
  - 将底层原始手势事件解耦翻译为 7 类跨场景通用语义动作：`navigate`、`adjust`、`zoom`、`toggle_play`、`toggle_info`、`confirm`、`reset`。
  - 后端新增 `GET /api/actions`（语义动作 Schema 发现）、`POST /api/actions/trigger`（调试/远程触发动作广播）与 `WS /ws/actions`（标准化语义动作事件流），与原有 `/ws/events` 100% 兼容并行运行。
  - 前端新增零依赖 `GestureControlClient` SDK（`static/gesture-sdk.js`），自动处理 WebSocket 连接、断线指数退避重连、心跳保活、场景自定义手势覆盖及键盘/鼠标兜底演示。
- **小学基础科学手势互动实验室**（[src/gesture_gcn/web/static/science_lab.html](src/gesture_gcn/web/static/science_lab.html)，路由 `GET /science`）：
  - **实验 1 · 太阳系与四季昼夜**：八大行星与月球公转动画、双手缩放聚焦行星（地球特写展示 23.5° 倾斜地轴、昼夜晨昏线、太阳平行光线与北半球四季）、左右划切换聚焦星球、上下划调节公转流速、握拳/张掌定格与恢复、剪刀手切换科学原理卡片。
  - **实验 2 · 水的三态与水分子**：宏观烧杯热力学动画（-20℃ ~ 120℃ 冰块融化、水波沸腾气泡、水蒸气与冷玻璃片液化水珠）+ 微观 36 个 H₂O 水分子实时物理仿真（固态六角晶格振动 → 液态自由流动 → 气态高速飞散）；上下划隔空升降温，双手拉开放大进入微观水分子显微镜视野。
  - 在 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 控制栏新增「🔬 小学科学互动实验室」一键入口，并在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 补充语义动作 API 与 `/science` 自动化单元测试。

## 2026-11-30

### 2026-11-30 17:04 | `feat`: 新增网页端醒目手势操控总开关与单圆左右分屏半透明液体悬浮窗
- **网页端醒目手势操控总开关**（[src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html)）：在摄像头画面正上方新增高对比度拨动开关横幅（支持点击整条横幅或按快捷键 `G` 切换），暂停操控时保留实时骨架追踪与识别但阻断 `/ws/events` 操控指令推送，并在视频右上角显示 `⏸ 手势操控已暂停` 徽章，与右侧控制面板及后端 `/api/control/config` 双向同步。
- **半透明单圆左右半球液体状态悬浮窗**（[src/gesture_gcn/overlay/](src/gesture_gcn/overlay/)、[scripts/gesture_overlay.py](scripts/gesture_overlay.py)、[start_overlay.sh](start_overlay.sh)、[start_overlay.bat](start_overlay.bat)）：
  - **跨平台全屏置顶不抢焦点**：macOS 端通过 `swiftc` 自动编译缓存原生 AppKit `NSPanel`（`.nonactivatingPanel` + `.canJoinAllSpaces` + `.fullScreenAuxiliary`），支持常驻悬浮在 WPS / Keynote / PowerPoint 全屏放映空间之上且拖动不抢焦点；Windows / Linux 端提供 Tkinter + Win32 `WS_EX_LAYERED | WS_EX_NOACTIVATE` 半圆裁剪波浪多边形回退实现。
  - **单圆左右半球布局与功能名映射**：左半圆（青蓝波浪液体）展示左手，右半圆（橙色波浪液体）展示右手，液位高度实时对应识别精度；自动读取并热监听 [configs/pc_control.yaml](configs/pc_control.yaml) 映射，居中大字展示精炼功能名（`下一页`、`上一页`、`放映`、`放大`、`缩小`、`重置`、`缩放`、`离合`、`待命`、`待机`），手势类别以小字置于下方；支持鼠标拖动、滚轮无级调透明度及右键快捷菜单。
  - **自定义显示内容与实时流接口**（[src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py)）：新增 `WS /ws/overlay` 连续状态流、`GET /api/overlay/status`、`POST /api/overlay/toggle`、`POST /api/overlay/stop` 与 `GET/POST /api/overlay/display` 接口；网页端控制栏新增「🫧 圆形状态悬浮窗」一键开关（快捷键 `O`）及 5 项显示内容勾选栏（功能名称、手势类别、液体填充精度、精度数值、左右手标签），与悬浮窗右键菜单及 `localStorage` 双向实时同步，并在手部离开画面 8 帧后主动通知排空液位。
- **测试与忽略规则**：在 [.gitignore](.gitignore) 中忽略本地编译产物 `src/gesture_gcn/overlay/.bin/`，并在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 新增悬浮窗状态流、功能名解析、显示项热更新与半圆波浪几何边界单元测试（全量 20 项单测通过）。

## 2026-11-29

### 2026-11-29 18:27 | `docs`: 新增面向用户的简明更新日志 UPDATES.md 并在 README 中嵌入普通日志入口与速览
- 新增根目录 [UPDATES.md](UPDATES.md) 作为可读性更强、面向普通用户的简明更新日志，按日期汇总重要功能与体验改进，原有开发者详细日志 [CHANGELOG.md](CHANGELOG.md) 完整保留。
- 更新 [README.md](README.md)：在顶部增加「更新日志（简明版）`UPDATES.md`」与「开发详细日志 `CHANGELOG.md`」双入口徽章与提示条，新增「最近更新（普通日志速览）」小节，并将文件速查表同步更新（含默认权重类别数 `11 类` 校准与 `UPDATES.md` 说明）。
- 同步更新 [AGENT.md](AGENT.md) 第 6.1 节与第 8 节，明确后续用户可感知改动同步维护 `UPDATES.md` 与 `README.md` 速览。

### 2026-11-29 18:23 | `feat`: 将重置页面大小改为双手原地「握拳→张掌」1 次触发，并兼容握拳移动换位离合 (`4dfa6e4`)
- 在 [src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py) 中升级双手交互状态机，新增 `combo_two_hand_fist_palm`：双手同时握拳（`open4 <= 1.05`）并在原地（位移/间距变化 `< 0.085`）同时张开手掌（`open4 >= 1.45` 且最短指 `>= 1.22`）即可触发重置页面大小，兼容左右手 1–2 帧自然张开不同步，并在触发后提供 `0.35s` 缩放静默保护期防止手部回弹误放大。
- 握拳期间若双手发生明显移动换位（`>= 0.085`），仍严格按离合器处理（仅重置缩放锚点，不触发重置）；同步移除单手 `combo_fist_palm_x2` 触发逻辑，避免单手动作误报重置。
- 在 [configs/pc_control.yaml](configs/pc_control.yaml) 中将 `zoom_reset` 默认绑定切换至 `combo_two_hand_fist_palm`，在 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 补充中文名与双手握拳时的画布琥珀色提示，并更新 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 单元测试。

### 2026-11-29 18:15 | `feat`: 实现 Plan A「双手拉开/合拢连续步进缩放」及握拳离合重置手位机制 (`c5fccda`)
- 在 [src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py) 中新增 `GestureEventEngine.process_two_hand_zoom` 与 `reset_two_hand_zoom`：双手同时入镜且均未握拳（`open4 >= 1.20`）时，基于双掌心 2D 欧氏距离的 EMA 平滑值按固定步长（`0.065` 归一化间距、最小步进间隔 `0.16s`）连续触发 `combo_two_hand_zoom_in`（拉开）与 `combo_two_hand_zoom_out`（合拢）。
- **防误翻页与握拳离合**：双手缩放激活期间自动屏蔽单手左右滑动事件，退出双手模式瞬间自动截断单手滑动窗口尾部残影；任意一只手握拳即作为离合器暂停并重置锚点，方便双手合回原点继续连续放大而不反向缩小；当开启「左手张掌安全锁」时自动让位不冲突。
- 在 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 中接入 `/ws/predict` 双手批量推断链路，向 `/ws/events` 广播双手缩放事件并返回 `two_hand_zoom` 状态；在 [configs/pc_control.yaml](configs/pc_control.yaml) 中默认绑定 `combo_two_hand_zoom_in` / `combo_two_hand_zoom_out` 到 `zoom_in` / `zoom_out`（`zoom_steps: 1`，单手前推/后拉注释保留可随时按需恢复）。
- 在前端 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 中补充中文名称、顶层双手触发事件展示及画布双掌心虚线缩放指示器，并在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 补充双手连续缩放、防滑动串扰、握拳离合与安全锁让位单元测试。

### 2026-11-29 18:04 | `fix`: 引入手腕 2D 位移与刚性掌宽双判据彻底隔离原地握拳↔张掌与前推/后拉 (`976a18e`)
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中基于真实样本标定为 `dynamic_push` / `dynamic_pull` 新增联合约束：必须同时满足手腕 2D 移动范围 `wrist_range >= 0.040`、掌长 `d(0,9)` 缩放 `>= 28%` 且刚性掌宽 `d(5,17)` 同步缩放（前推 `>= +32%`、后拉 `<= -28%`）。
- 当检测到手腕基本静止（`wrist_range < 0.045`）且手指大幅开合（`open_span >= 0.38`）的原地握拳↔张掌切换时，将误触发的推拉权重压至 `×0.01`，并为当前物理姿态（`static_fist` / `static_open_palm`）提供可靠置信度下限，防止小样本 Softmax 饱和抢占。

### 2026-11-29 17:57 | `fix`: 消除原地握拳↔张掌连续切换时因掌骨投影伸缩导致的误判前推/后拉 (`e2f82ff`)
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中计算窗口手指开合跨度 `open_span`，当检测到原地手指大幅开合（`open_span >= 0.40` 且手腕平移 `< 0.10`）时，将 `dynamic_push` / `dynamic_pull` 缩放门槛自动收紧至 `0.42`（普通场景提升至 `0.24`，真实推拉实测为 `0.53–0.76`），同时不再错误触发 `is_strong_translation_or_zoom` 压制静态握拳/张掌，彻底避免握拳↔张掌连做时误触发放大/缩小。
- 在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 中补充含 ±25% 掌骨尺度抖动的原地握拳↔张掌抗推拉误判回归测试。

### 2026-11-29 17:53 | `fix`: 全面优化全手势动静解耦、双尺度滑动位移、推拉隔离与四静态手势双向互斥约束 (`70e5127`)
- **双尺度滑动位移**（[src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py)）：同时检查近 12 帧与全窗 24 帧位移（方向一致时取更强有效位移），修复快速滑动后末尾短暂停顿导致被误降权的问题（如 `dynamic_swipe_up`）。
- **动静解耦**：明显平移或推拉（`motion_energy >= 0.095` 且有明显位移/缩放）时停止增益并适度压制静态类（`×0.35`），防止滑动/推拉期间 `static_open_palm` 抢占权重，同时保留原地快速握拳↔张掌切换的静态增益。
- **收紧推拉与滑动隔离**：将 `dynamic_push` / `dynamic_pull` 掌骨缩放门槛从 `0.06` 提高至 `0.15` 且要求不被大幅 XY 滑动主导，避免挥手倾掌误触推拉。
- **补齐 4 静态手势双向互斥**：真 `static_ok_pinch` 时反向压制 `static_open_palm`（`×0.08`），真 `static_peace` 时反向压制 `static_fist`（`×0.08`），并补充对应单元测试。

### 2026-11-29 17:51 | `fix`: 为剪刀手补充食/中指与无名/小指伸直差几何先验，消除张开手掌误判剪刀手 (`4d95dc8`)
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中基于真实样本标定补充 `static_peace` 几何判定：必须满足食/中指伸直（`>= 1.45`）、无名/小指卷曲（`<= 1.25`）且两者差值 `>= 0.45`，否则将 `static_peace` 权重乘以 `0.06` 强抑制，彻底解决张开手掌被误识别为剪刀手的问题。
- 在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 中补充张开手掌压制剪刀手与真剪刀手放行的回归测试。

### 2026-11-29 17:45 | `feat`: 增强握拳/张掌/捏合静态几何先验并新增「握拳↔张掌×2」重置页面大小组合手势 (`091aeb3`)
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中基于真实录手数据标定的最新 2 帧指尖/掌骨比例，新增 `static_ok_pinch`、`static_fist`、`static_open_palm` 静态几何先验：真捏合必须同时满足拇食指间距 `<= 0.38`、其余三指伸直 `>= 1.38` 且三指显著高于食指（`>= 0.18`），彻底消除握拳↔张掌快速切换时误判为「拇指食指捏合」的问题。
- 在 [src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py) 中新增 `combo_fist_palm_x2` 组合手势状态机：3.2 秒内同一只手连续完成 2 次「握拳 ↔ 张开手掌」（兼容 `static_fist` 与 `dynamic_grab_close` 握合过渡态）即可触发 `combo_fist_palm_x2` 事件（带 1.5s 防连发冷却，且触发后自动截断旧窗口）。
- 在 [configs/pc_control.yaml](configs/pc_control.yaml) 中默认将 `combo_fist_palm_x2` 绑定至 `zoom_reset`（macOS `Cmd+0` / Windows `Ctrl+0`），并在前端 [index.html](src/gesture_gcn/web/static/index.html) 补充中文名显示与 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 单元测试。

### 2026-11-29 17:27 | `perf`: 移除画圈手势、优化连续操作窗口截断并加速相对形状分支推理 (`39d0b6f`)
- **移除画圈干扰类**：从 [src/gesture_gcn/inference/events.py](src/gesture_gcn/inference/events.py) 与 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 预设中移除 `dynamic_circle_wave`，清理 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中的画圈先验计算，并基于 11 类真实样本重训更新 [checkpoints/unified_gesture_gcn.pt](checkpoints/unified_gesture_gcn.pt)（24 帧短窗、含相对形状分支、22 轮准确率 `100.0%`）。
- **连续操作专项提速与防污染**：
  - 在 [src/gesture_gcn/inference/buffer.py](src/gesture_gcn/inference/buffer.py) 新增 `SlidingWindowBuffer.truncate(keep_last=3)`，并在 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 动态手势触发瞬间自动截断历史窗口并重置 EMA（同时保留回手抑制守卫），消除上一动作残影对连续操作的影响；
  - 将 [configs/default.yaml](configs/default.yaml) 滑动窗口由 32 帧缩减至 24 帧（~0.92s），[src/gesture_gcn/inference/recorder.py](src/gesture_gcn/inference/recorder.py) 自动重采样兼容旧录制数据；前端录制时长同步调整为 1.0 秒，默认防抖/冷却参数调整为 `hold_frames=3`、`cooldown_sec=0.55s`、`opposite_cooldown_sec=1.25s`。
- **相对形状分支与 Apple Silicon 推理加速**：
  - 在 [src/gesture_gcn/models/shape.py](src/gesture_gcn/models/shape.py) 中对逐帧轮廓/指尖软光栅化采用步长 4 时间下采样（计算量降低约 75%，扫掠轨迹仍保持全帧率）；
  - 在 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 中当 `device: "auto"` 检测到 Apple Silicon MPS 时，自动采用「训练走 MPS、实时推理走 CPU + TorchScript」分离策略，避免与浏览器 WebGL 争抢统一 GPU（实测单手推理 `3.06 ms`、双手 `5.79 ms`）。

### 2026-11-29 17:04 | `feat`: 新增浏览器后台防降频 Web Worker 定时器与一键画中画保活 (`2a5bd0e`)
- 在 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 中引入内联 `Blob` Web Worker 定时器驱动 `loopFrame`，绕开浏览器切后台或被 Keynote / PPT 窗口遮挡时将主线程 `setTimeout` 降频至 1 FPS 的限制，并在页面不可见时自动跳过可见骨架重绘以降低开销。
- 新增「画中画后台保活」按钮（兼容 Chrome/Edge 标准 `requestPictureInPicture` 与 Safari `webkitSetPresentationMode`），全屏放映 Keynote / PPT 时可通过悬浮小窗防止浏览器休眠摄像头解码器并实时确认手部入镜状态。
- 在 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 中补充前端后台保活控件与 Worker 定时器断言。

### 2026-11-29 16:58 | `fix`: 修复在线训练 500 报错吞异常、MPS 并发冲突及原子保存权重 (`0618f9c`)
- 在 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 中将编译与保存权重纳入 `/api/train` 统一 `try/except`，确保异常时必定释放 `running` 状态（避免后续 409 死锁）并返回标准 JSON 错误详情，同时在训练期间暂停 Apple Silicon MPS 实时推理以避免 Metal 多线程并发崩溃。
- 在 [src/gesture_gcn/inference/recognizer.py](src/gesture_gcn/inference/recognizer.py) 中将 `save_checkpoint` 改为先转移权重至 CPU 再通过临时文件原子替换写入，提升 MPS/跨平台保存稳定性。
- 在 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 中增强 `/api/train` 响应解析以兼容非 JSON 错误文本（不再出现 `Unexpected token 'I', "Internal S"... is not valid JSON`），并兼容训练期 `status: "training"` 暂停回包。

---

## 2026-11-27

### 2026-11-27 20:30 | `docs`: 将 README 目录说明升级为可点击的文件与目录功能速查表
- 将 [README.md](README.md) 原纯文本目录树替换为「核心目录」与「一键启动与项目文件」两张带直达链接的功能速查表，完整覆盖 `checkpoints/`、`configs/`、`src/gesture_gcn/`、`scripts/`、`tests/` 及跨平台启动脚本与文档说明。

### 2026-11-27 20:13 | `docs`: 在 README 顶部新增显眼的更新日志跳转按钮与提示入口
- 在 [README.md](README.md) 顶部标题下方新增醒目的 `CHANGELOG.md` 徽章按钮与 GitHub `[!TIP]` 高亮跳转入口，并在目录结构中补充 `CHANGELOG.md` 说明。

### 2026-11-27 20:11 | `feat`: 默认启用相对形状分支并更新 12 类真实手势预训练权重
- 将 [configs/default.yaml](configs/default.yaml) 中的 `use_shape_branch` 调整为默认 `true`（保留 `ModelConfig` 默认回退 `false` 以确保历史旧权重向后兼容），同步更新 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 对应默认状态断言。
- 基于 12 类真实录制手势样本启用 `RelativeShapeBranch` 重新训练（22 轮，训练集准确率 `100.00%`，参数量 `0.332M`）并更新默认权重 [checkpoints/unified_gesture_gcn.pt](checkpoints/unified_gesture_gcn.pt)（约 `1.34 MB`），启动 Web Studio 后默认即开启「启用相对形状分支检测」。

### 2026-11-27 20:01 | `feat`: 新增手势区域相对形状分支、网页端开关与实时训练可视进度条
- 新增 [src/gesture_gcn/models/shape.py](src/gesture_gcn/models/shape.py) 实现 `RelativeShapeBranch`：基于窗口归一化骨架提取 4 通道局部 `8×8` 高斯软光栅网格（手部轮廓占据、指尖轮廓、扫掠轨迹密度、带时间先后的 MHI 运动历史网格）与 21 维相对几何描述子（兼顾轴对齐宽高比/有向位移与旋转不变 2D PCA 细长度、刚性掌骨尺度归一化指尖展开度与分散度、环形空心度及有向绕转角），通过样本自适应残差门控融合进 `UnifiedGestureGCN`，完整支持 TorchScript 动态 Batch 编译与旧权重向后兼容。
- 在 [src/gesture_gcn/config.py](src/gesture_gcn/config.py) 与 [configs/default.yaml](configs/default.yaml) 中新增 `use_shape_branch`（默认 `false`）和 `shape_grid_size` 配置开关，并在 [src/gesture_gcn/models/network.py](src/gesture_gcn/models/network.py) 接入分支装配。
- 在 [src/gesture_gcn/engine/trainer.py](src/gesture_gcn/engine/trainer.py)、[src/gesture_gcn/inference/recorder.py](src/gesture_gcn/inference/recorder.py) 与 [src/gesture_gcn/web/app.py](src/gesture_gcn/web/app.py) 中新增 Epoch 级进度回调、`GET /api/train/progress` 实时训练进度接口，以及 `POST /api/train` 的 `use_shape_branch` 动态训练参数与 `/api/status` 状态透出。
- 在 Web Studio 前端 [src/gesture_gcn/web/static/index.html](src/gesture_gcn/web/static/index.html) 新增「启用相对形状分支检测」开关、状态提示与实时可视训练进度条（展示阶段、当前轮次、准确率、Loss、耗时与流光动画）。
- 在 [tests/test_modules.py](tests/test_modules.py) 与 [tests/test_inference_and_web.py](tests/test_inference_and_web.py) 补充时间方向性、45° 旋转不变性、SHREC-22、TorchScript 编译与 Web 训练开关/进度接口端到端测试（全量 17 项通过）。

### 2026-11-27 18:54 | `chore`: 更新 12 类真实手势预训练权重 checkpoints/unified_gesture_gcn.pt
- 更新默认模型权重 [checkpoints/unified_gesture_gcn.pt](checkpoints/unified_gesture_gcn.pt)（约 1.2 MB，9 通道 Joint+Bone+Velocity、32 帧窗口），包含在 macOS 环境下新训练的 12 类完整静态+动态手势（`static_open_palm`、`static_fist`、`static_ok_pinch`、`static_peace`、`dynamic_swipe_left/right/up/down`、`dynamic_push`、`dynamic_pull`、`dynamic_grab_close`、`dynamic_circle_wave`）。

### 2026-11-27 18:43 | `docs`: 新增项目功能更新日志并在 AGENT.md 中补充日志维护规范 (`6bcf443`)
- 新增根目录 [CHANGELOG.md](CHANGELOG.md)，完整回溯并记录项目自首个版本以来的全部功能演进与修复历史。
- 更新 [AGENT.md](AGENT.md) 第 6.1 节与第 8 节，明确要求每次 `git commit` 以及上传（`git push`）到 GitHub 时，必须同步将改动时间与具体内容写入 `CHANGELOG.md` 并一并提交。

### 2026-11-27 18:38 | `fix`: 为画圈挥动增加 2D 轨迹绕转几何先验以消除过渡动作误判 (`16c04ab`)
- 在 `GestureRecognizer._apply_kinematic_prior` 中基于掌心 2D 轨迹计算 X/Y 双向跨度、纵横比、路径曲折度（路程/净位移）以及绕轨迹质心的累计有向转角与绕转一致性。
- 仅当满足真实画圈几何特征（双向跨度 `>= 0.065`、纵横比 `>= 0.32`、总路程 `>= 0.24`、曲折度 `>= 1.65`、累计净转角 `>= 200°` 且绕转一致性 `>= 0.55`）时才放行 `dynamic_circle_wave`，否则乘以 `0.08` 抑制，并在挥手回手保护期内额外收紧。
- 检测到真实完整画圈时反向抑制四向直线滑动（`×0.20`），防止画圈过程误触发翻页。
- 补充斜向抬手抑制与完整 360° 画圈放行的单元测试。

### 2026-11-27 18:18 | `fix`: 接入 BlazeFace 人脸区域过滤并加固几何/轨迹防人脸误检机制 (`4bcfbb3`)
- 集成轻量级 MediaPipe `FaceDetector`（`blaze_face_short_range.tflite`，约 230 KB，每 8 帧 CPU 节流检测），前端新增默认开启的「防人脸误检」开关，拦截凭空生成在人脸/下巴/颈部区域的误检，同时允许脸外已确认的真手平滑经过脸部前方。
- 提高 `HandLandmarker` 初始检测与存在置信度阈值（`0.78/0.74`，高精度档 `0.82/0.78`），抑制肤色区域误触发。
- 修复单手离开后大半径轨迹（`0.58`）导致人脸误检劫持放宽阈值的问题，引入紧邻半径（`0.22`）与画幅宽高比校正的掌骨/指节弧几何校验。
- 同步更新 `scripts/download_assets.py`、`start_web.sh`、`AGENT.md` 与单元测试。

### 2026-11-27 18:04 | `fix`: 统一新旧 MediaPipe 左右手输出语义并修复默认左右手颠倒问题 (`38bc408`)
- 新版 `@mediapipe/tasks-vision` `HandLandmarker` 内部已将标签映射反转为 `0=Right / 1=Left`，在未镜像原始帧上直接输出真实解剖学左右手，取消前端 `swapHands` 默认勾选。
- 在旧版 `@mediapipe/hands` 回退回调中统一翻转 `multiHandedness` 标签，确保新旧引擎在 macOS 与 Windows 上左右手语义完全一致。
- 迁移 `localStorage` 键名至 `swapHandsV2` 并清理旧键，避免旧缓存残留导致左右依旧颠倒。
- 补充前端左右手默认配置与回退归一化单元测试。

### 2026-11-27 17:36 | `feat`: 将默认训练权重 unified_gesture_gcn.pt 纳入仓库以便跨平台开箱即用 (`5cf546f`)
- 更新 `.gitignore` 放行 `checkpoints/unified_gesture_gcn.pt`（约 1.15 MB），其余临时权重与 `data/` 仍保持忽略。
- 提交已训练好的 12 类真实手势模型权重，解决迁移到 macOS / 新设备时因缺少权重回退合成模型导致识别异常的问题。
- 同步更新 `AGENT.md` 说明默认权重跟踪规则。

### 2026-11-27 00:15 | `feat`: 升级 HandLandmarker 并增加暗光自适应提亮增强与中文提交规范 (`eb557ce`)
- 升级 `scripts/download_assets.py`，支持下载新版 `@mediapipe/tasks-vision` 运行时与 `hand_landmarker.task` 至本地离线目录。
- 前端检测引擎优先启用新版 `HandLandmarker`（WebGL GPU 加速，支持 CPU 与旧版 `@mediapipe/hands` 自动回退），提升手背/侧手/遮挡精度。
- 在离屏推理画布加入自适应手部区域测光与暗部/逆光提亮对比度增强开关，不改变可见预览画面。
- 后端 `app.py` 显式注册 `.mjs` 与 `.wasm` 的 MIME 类型以兼容 ES 模块加载。
- 在 `AGENT.md` 中补充每次改动验收通过后用中文 `git commit` 的协作规范。

### 2026-11-27 00:06 | `feat`: 新增跨平台手势控电脑扩展、macOS 适配与 AGENT 部署指南 (`943eb03`)
- 新增解耦手势事件引擎（`/ws/events`）、连续帧防抖、冷却、左手张掌安全锁与挥手回手抑制。
- 适配 Windows（Win32 `SendInput`）与 macOS（CoreGraphics `CGEventPost` + `osascript`）双平台电脑操控客户端（`scripts/pc_controller.py` + `configs/pc_control.yaml`）。
- 新增 Apple Silicon MPS 设备支持及 macOS/Linux 一键启动脚本（`start_web.sh`、`start_pc_controller.sh`）。
- 新增 `AGENT.md` 自动化部署验收指南并补充单元测试。

---

## 2026-11-25

### 2026-11-25 23:42 | `perf`: 双手识别加速（TorchScript、Batch=2 合并推理与自适应 26 FPS 循环） (`0c874f5`)
- 将模型中的 `einsum` 替换为直接矩阵乘法并优化静态拓扑广播（零精度损失）。
- 推理器启用 TorchScript `trace + optimize_for_inference`、`inference_mode`、CPU 4 线程限制、双手合并 `predict_batch (B=2)` 与自适应 EMA 平滑（双手推理延迟由 `19.93ms` 降至 `8.44ms`，提速 `2.36x`）。
- 后端 `/ws/predict` 新增双手打包协议并保持单手协议向后兼容；前端合并双手单帧请求，目标帧率提升至 ~26 FPS。

### 2026-11-25 23:19 | `feat`: 新增双手独立识别面板与全中文界面 (`38d8d93`)
- 后端 `/ws/predict` 为左右手分别维护独立的滑动窗口缓冲与 EMA 平滑状态，共享同一模型权重。
- 前端新增左右手并排实时识别窗口、中文化手势名称映射（`LABEL_ZH`）、分色骨架渲染与镜像文字修正、高精度/交换左右开关，以及 Windows 一键启动脚本 `start_web.bat`。

---

## 2026-11-23

### 2026-11-23 20:59 | `feat`: 首个版本发布——统一静+动态手势识别 GCN 框架与实时 Web Studio (`ab1ed60`)
- 实现融合 DA-GCN（ARU/DRU/CTF）、DSTSA-GCN（分组静态拓扑 + MS-TCN）与 DRE（动态范围嵌入）的 `UnifiedGestureGCN` 核心网络与训练/评估引擎。
- 提供 FastAPI + WebSocket 实时摄像头识别与在线录制训练 Web Studio、本地 MediaPipe 静态资源下载脚本、合成基准 Demo、Docker 一键部署及全套自动化测试。
