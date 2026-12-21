# Unified Static & Dynamic Hand Gesture GCN (Plan A)

[![查看简明更新日志](https://img.shields.io/badge/%E6%9B%B4%E6%96%B0%E6%97%A5%E5%BF%97(%E7%AE%80%E6%98%8E%E7%89%88)-UPDATES.md-10b981?style=for-the-badge&logo=bookstack&logoColor=white)](docs/UPDATES.md)
[![查看开发者详细日志](https://img.shields.io/badge/%E5%BC%80%E5%8F%91%E8%AF%A6%E7%BB%86%E6%97%A5%E5%BF%97-CHANGELOG.md-0ea5e9?style=for-the-badge&logo=readthedocs&logoColor=white)](docs/CHANGELOG.md)
[![查看待解决问题与功能层级](https://img.shields.io/badge/%E5%BE%85%E8%A7%A3%E5%86%B3%E9%97%AE%E9%A2%98%E4%B8%8E%E5%8A%9F%E8%83%BD%E5%B1%82%E7%BA%A7-ROADMAP.md-f59e0b?style=for-the-badge&logo=github&logoColor=white)](docs/ROADMAP.md)

> [!TIP]
> **想快速看懂最新功能与体验变化？** 👉 **[查看普通更新日志（docs/UPDATES.md）](docs/UPDATES.md)** ｜ 如需逐条提交的技术细节，请参阅 **[开发者详细日志（docs/CHANGELOG.md）](docs/CHANGELOG.md)**

面向**静态 + 动态统一骨架手势识别**的轻量级 PyTorch 工程框架与实时摄像头 Web Studio，融合三篇前沿论文的核心设计：

1. **DA-GCN (2025)**：4 层轻量骨干 + **ARU（注意力拓扑）** + **DRU（差分拓扑）** + 通道/时间双流融合（CTF）。
2. **DSTSA-GCN (2025)**：**分组可学习静态拓扑**（消除局部偏置，强化静态指尖远距离交互）+ **MS-TCN**（多尺度膨胀卷积 + Shortcut，兼容静/动态不同速度）。
3. **Doodle to Detect / SKETCH (NeurIPS)**：安全窗口归一化 + **DRE（Dynamic Range Embedding，动态范围嵌入）**，显式保留窗口运动幅度以区分静态与动态手势，并结合 **Joint + Bone Early Fusion**。

---

## 待解决问题与后续优化

> 完整项目功能层级（手势识别 / 人机交互 / 场景应用）及详细规划请见 👉 **[docs/ROADMAP.md（功能层级与待解决问题）](docs/ROADMAP.md)** ｜ 最新量化基线请见 👉 **[docs/benchmarks/BENCHMARK_REPORT.md](docs/benchmarks/BENCHMARK_REPORT.md)**

- [ ] **防误触（#1 持续实录验证中）**。已上线置信度分档确认、短窗轨迹过滤与可选课堂 V 手势唤醒门控；60 秒/300 秒合成干扰流及 39 次双帧毛刺压力集误触发均降至 **0 次**，下一步继续积累真实大课堂长时录像验证。
- [ ] **PPT 与隔空指针跟手度（#2 持续实录验证中）**。合成右挥触发 12/12（起手均值 358 ms、决策确认 P95 66.7 ms）；连续指针新增 30 ms 速度前瞻（`xa`/`ya`）与静止死区，扫掠亚帧滞后由 21.1 ms 降至 **1.3 ms**；`/replay` 视频评测台已支持多预设同片 A/B 对比与 `.clips.json` 实录基准集导出。
- [x] **具体课程教学场景深度定制（小学基础科学场景，#3 已完成）**：已上线「🔬 互动实验室」案例共享与上传平台（`/cases`，支持 `ScienceCase v1.1` 八手势协议、AI 提示词生成与拖拽上传 HTML），并建成 **7 个官方标杆案例**（3D 太阳系、水的三态、3D 生物光学显微镜、光的反射与折射、单摆的秘密、凸透镜成像、简单电路与串并联），全案例统一拉齐连续捏合直拖与 CSV 实验记录导出。
- [x] **面向用户的自定义手势录入与动作绑定（#4 已完成）**：Web Studio 已上线多角度引导式录制（静态 6 秒慢转 4 视角 / 动态 3 条防回手连录）、3D 视角增强与左右手镜像、秒级原型试测 + 热启动增量融合微调，支持免重启热绑定 PPT 快捷键与科学实验语义动作。
- [x] **远距离识别精度问题（#5 核心已解决）**：已上线远距离小手候选定位与 192px 滑窗 ROI 扫描（手占画面低至 2% 仍可检出）；多距离基准测试达 **0.5m 100.00% / 1.5m 100.00% / 2.5m 100.00%**，后续可按需结合真实大教室逆光样本继续微调。

---

## 最近更新（普通日志速览）

- **2026-12-21 · 精细微调升级为 👍/👎 竖大拇指（按住连调）+ 自动切场景与课堂 P1.2 合入主分支**。将 `fine_tune`（显微镜细准焦、光屏对焦、滑动变阻器、单摆摆幅、光路反转等）由单目深度前推/后拉升级为尺度不变的 2D **大拇指向上（`+1`）/ 向下（`-1`）**，支持按住连续步进微调与快速反向，旧 Z 轴推拉保留能力但默认禁用；macOS/Windows 启动器默认开启 `--auto-profile` 并新增教学案例前台自动切场景守护；同步合入 `feature/classroom-p1.2` 单手唤醒与远距补检优化。[量化报告](docs/benchmarks/BENCHMARK_REPORT.md)

- **2026-12-20 · 7 大标杆实验室体验拉齐与「简单电路与串并联」上线**。新增第 7 套官方标杆案例「⚡ 简单电路与串并联实验室」（`/circuit`，基尔霍夫/欧姆定律实时解算串联、并联、导体/绝缘体测试及短路熔断保护，联动指针电表、标准电路符号图与微观电子流）；同步为光学（`/optics`）、单摆（`/pendulum`）与凸透镜（`/lens`）补齐 `PointerStreamClient` 连续隔空捏合直拖与带 BOM 的 CSV 实验记录导出，全套 7 大官方案例交互完全对齐。

- **2026-12-20 · 分档防误触、连续指针前瞻与视频评测 A/B 对比**。新增置信度分档确认（双帧毛刺误触 39→0）与远距上划先验校准（0.5m/1.5m/2.5m 全项 100%）；连续指针新增 30 ms 速度前瞻（亚帧滞后 21.1→1.3 ms）；全 WebSocket 广播补齐 0.5s 背压超时隔离，推理几何热路径向量化提速 2.25×；`/replay` 支持多预设同片 A/B 对比与 `.clips.json` 导出，并上线前后端模块化架构与 GitHub Actions 全栈 CI。[量化报告](docs/benchmarks/BENCHMARK_REPORT.md)

- **2026-12-14 · 挥手提前触发**。根据掌心轨迹判断方向，抑制一次挥手重复翻页。张掌需要稳定保持约 0.4 秒。[判定和回放说明](docs/OPTIMIZATION_P0_P1.md)

- **2026-12-14 · 场景切换与隔空拖拽**。首页可切换 PPT 演讲、科学实验和纯演示。在太阳系和显微镜中可捏合旋转模型。新增桌面激光笔、低延迟响应预设和帧到按键 P95。[使用说明](docs/OPTIMIZATION_P0_P1.md) · [验收结果](docs/VALIDATION_P0_P1_LIVE.md)
- **2026-12-09 · 默认监听收紧、上传案例沙箱隔离与手势坞动态文案**：`scripts/run_web.py` 的 `--host` 默认由 `0.0.0.0` 改为 `127.0.0.1`，摄像头画面与无鉴权 API 不再默认暴露到局域网（显式传参与 Docker / 启动器行为不变）；`/cases/{id}` 增加 `Content-Security-Policy: sandbox`（不含 `allow-same-origin`）及 `nosniff` / `no-referrer`，教师上传的案例页运行在不透明源，无法读取本站 API、本地存储与摄像头权限，内置 6 案例不受影响；手势坞「上下划」文案由静态的「流速 / 地球节气」改为按状态生成（未聚焦地球 = 调公转流速，聚焦地球 = 拨节气 ±15°）。`pytest -q` **37 passed**、`preflight_check.py` 8 项全 OK。
- **2026-12-09 · 光学实验室补上隔空即时反馈（粒子 / 庆祝）**：`/optics` 的光学实验室此前只有 toast + 音效，画面上没有任何爆点。本次补齐三类即时反馈：**捏合记录一组数据**时交点金色粒子扇形喷发；**越过临界角进入全反射**时沿反射方向迸发红色粒子（用 `tirBlend > 0.6` 做边沿闩锁，进入 / 退回折射 / 再次进入各触发一次，不会每帧连喷）；**单关通过** 3 粒星火、**五关全通**满屏四色礼花（`spawnCelebration()` 原为只弹一句提示的占位实现，本次补实）。粒子为纯 Canvas 绘制、只在缩放层外绘制，不参与任何光学计算、不使用 `shadowBlur`，总数硬上限 90 颗、单粒生命周期 ≤1.2s。
- **2026-12-09 · 太阳系 / 水的三态新增「实验记录」面板与 CSV 导出**：`/science` 右侧栏新增记录卡（`.record-box`），把原先只画在画布上的地球公转节气旗标与温度—时间采样点升格为可读列表——跨场景连续编号，单条含序号 / 观测值 / 物态或角度 / 记录时刻，按熔点、沸点等关键点着色（`melting` / `gas` 高亮），上限 24 条、超出自动挤出最早一条并提示。记录满 3 条出现「导出」按钮，一键生成带 BOM 的 CSV（Excel 直开中文不乱码），纯前端 `Blob` 下载、离线可用。**清空按钮与 `reset` 手势都按当前场景「双清」**记录列表与画布标记，避免「列表已空、画布旗标还在」；两条闯关判定由 `marks.length` 改读 `state.records`，画布视觉上限（6 / 8）与课堂记录上限（24）彻底解耦。
- **2026-12-09 · 跨平台一键全套启动、演示软件自动适配与量化基准评测**：新增 macOS/Windows 一键全套启动脚本（`start_all.sh` / `start_all.bat`）与启动前环境自检（`preflight_check.py`）；控机端支持自动识别前台 PowerPoint / WPS / Keynote 并补齐 Windows 悬浮球高分屏 DPI 与全屏置顶；上线标准化量化评测引擎（`eval_benchmark.py`）沉淀防误触、延迟与 0.5m/1.5m/2.5m 多距离准确率基线报告，并在根目录补充 `AGENTS.md` 协作自动验收规范。
- **2026-12-08 · 新增「单摆的秘密」与「凸透镜成像」案例（案例平台共 6 个）**：「单摆的秘密」（`/pendulum`）以真实简谐近似 `T = 2π√(L/g)` 驱动摆长/质量/释放角三变量，自动计时 10 个全振动并与理论周期同屏对比，亲手验证「周期只与摆长有关」；「凸透镜成像」（`/lens`）以薄透镜公式 `1/f = 1/u + 1/v` 实时计算像距与放大率，三条特殊光线精确交汇、光屏离焦清晰度可视，2F/F/清晰像距三处软停，5 关课堂闯关覆盖照相机/投影仪/放大镜。两案例均接入 8 类语义手势，同步更新案例注册、路由、测试与 CHANGELOG/UPDATES。
- **2026-12-08 · 教学手势语义升级（参考 Kimi 教学案例方案）**：语义动作协议 7→8 类，新增 `fine_tune` 前推/后拉独立微调（与双手缩放彻底解绑，协议升级 v1.1）；「OK 捏合」统一改为**案例内记录**——太阳系在地球公转轨道标记节气观察点旗标、水三态在温度曲线上记录实验点，不再跳转案例；聚焦地球时上下划 ±15° 精调公转位置（节气）；水三态上下划改为 ±5℃ 并在 0℃/100℃ 相变点软停提示，左右划切换宏观/微观/曲线三种观察视图，前推/后拉调时间流速档位 0.25x/1x/4x。
- **2026-12-07 · 剪刀手防误判握拳优化**：新增前两指外伸不对称判据、校准剪刀手间距/夹角与骨骼外伸门控，并消除边界帧握拳权重倒挂；倾斜/微弯/窄 V 剪刀手不再偶发误判为握拳，实录 48/48 样本 100% 稳定识别。
- **2026-12-04 · 远距离 ROI 增强与非握拳/点赞防误触**：修复远距离小手候选定位与 192px 滑窗扫描（手占画面低至 2% 仍可检出）；新增统一手指伸直判据与拇指三重门，单伸任意手指、多指组合与点赞不再误判为握拳。
- **2026-12-03 · 3D 互动实验室与教师案例上传平台**：太阳系升级为离线 Three.js 真 3D 模型（联动操场影长与月相小窗），水的三态升级六角中空冰晶、弹性碰撞与温度—时间曲线，新增课堂闯关、拟真音效与投影模式；上线 **「🔬 互动实验室」案例共享平台**（`/cases`，主界面一键进入，支持 AI 提示词生成与拖拽上传自定义 HTML 案例）并沉淀 `science-teaching-case` Skill。
- **2026-12-03 · 自定义手势录入与多角度 3D 增强**：上线面向用户的**自定义手势录入与双端动作热绑定**（完整保留内置 11 类手势，支持秒级多视角原型试测 + 热启动增量融合训练，同时绑定 PPT/自定义热键与科学实验语义动作）；新增**静态 6 秒慢转自动切 4 视角 / 动态 3 条防回手连录**、**3D 偏航/俯仰视角增强**、**左右手自动镜像**及可关闭的录制方法引导弹窗。
- **2026-12-02 · 语义手势 API 与小学科学互动实验室**：新增手势交互抽象层（`/ws/actions` + `/api/actions` + 前端零依赖 `gesture-sdk.js`）及**小学基础科学手势互动实验室**（`/science`，内置「太阳系与四季昼夜」与「水的三态与微观 H₂O 水分子」两大隔空互动实验）。
- **2026-11-30 · 圆形液体悬浮窗与操控总开关**：新增**半透明单圆左右半球液体悬浮窗**（全屏 PPT/WPS 置顶不抢焦点，液位展示识别精度、居中大字显示功能名、下方小字显示手势类别，支持自由勾选显示项与滚轮调透明度）及网页顶部**醒目手势操控总开关**（快捷键 `G`）。
- **2026-11-29 · 双手缩放与重置升级**：支持**双手拉开/合拢**连续缩放（自带防误翻页）、**握拳移动换位离合**、**双手原地「握拳 → 张掌」**一键重置页面大小；新增浏览器后台防降频与画中画保活；全面提速并消除原地握拳/张掌与捏合、剪刀手、推拉的误判。
- **2026-11-27 · 形状识别与跨平台操控**：上线相对形状分支与训练进度条、BlazeFace 防人脸误检、暗光自适应提亮、默认权重随仓开箱即用，以及 Windows / macOS 跨平台手势控电脑客户端。
- **2026-11-25 · 双手界面与提速**：上线全中文双手独立识别界面，双手合并推理速度提升 2 倍以上。
- **2026-11-23 · 首个版本发布**：发布统一静/动态手势识别 GCN 框架、实时摄像头 Web Studio 与 Docker 部署支持。

> 完整易读版请见 [**docs/UPDATES.md（普通更新日志）**](docs/UPDATES.md) ｜ 完整技术明细请见 [**docs/CHANGELOG.md（开发详细日志）**](docs/CHANGELOG.md)

---

## 文件与目录功能速查

### 核心目录

| 目录 | 功能说明 |
| :--- | :--- |
| [`checkpoints/`](checkpoints/) | 默认 11 类静态+动态手势预训练权重（`unified_gesture_gcn.pt`，默认启用相对形状分支） |
| [`configs/`](configs/) | 模型/训练配置（[`default.yaml`](configs/default.yaml)）与手势控电脑按键映射（[`pc_control.yaml`](configs/pc_control.yaml)） |
| [`docs/`](docs/) | 项目文档集合：普通更新日志（[`UPDATES.md`](docs/UPDATES.md)）、开发日志（[`CHANGELOG.md`](docs/CHANGELOG.md)）、功能规划（[`ROADMAP.md`](docs/ROADMAP.md)）、量化评测报告（[`benchmarks/`](docs/benchmarks/)）与部署运维指南（[`AGENT.md`](docs/AGENT.md)、[`AGENT_DEPLOY.md`](docs/AGENT_DEPLOY.md)） |
| [`launchers/`](launchers/) | 跨平台一键启动脚本：macOS·Linux（[`launchers/macos/`](launchers/macos/)）与 Windows（[`launchers/windows/`](launchers/windows/)），含一键全套拉起 `start_all` |
| [`src/gesture_gcn/`](src/gesture_gcn/) | 核心源码：骨架预处理（`data/`）、GCN + 相对形状分支网络（`models/`）、训练引擎（`engine/`）、实时推理与语义动作（`inference/`）、量化评测（`evaluation/`）、桌面圆形悬浮窗（`overlay/`）、Web Studio 与 7 大教学案例（`web/`） |
| [`scripts/`](scripts/) | 命令行脚本：环境自检（`preflight_check.py`）、量化评测（`eval_benchmark.py`）、下载本地 MediaPipe 资源（`download_assets.py`）、启动网页端（`run_web.py`）、手势控电脑客户端（`pc_controller.py`）、圆形状态悬浮窗（`gesture_overlay.py`）、基准演示（`run_demo.py`）与回归探针（[`probes/`](scripts/probes/)） |
| [`tests/`](tests/) | 自动化测试套件（模型消融、相对形状分支、自定义录入、案例平台、跨平台控制与量化基准等单测） |

### 一键启动与项目文件

| 文件 | 功能说明 |
| :--- | :--- |
| [`launchers/macos/start_all.sh`](launchers/macos/start_all.sh) / [`launchers/windows/start_all.bat`](launchers/windows/start_all.bat) | macOS·Linux / Windows 一键全套拉起（环境自检 + 离线资源补全 + Web Studio + 控机端 + 桌面悬浮球） |
| [`launchers/macos/start_web.sh`](launchers/macos/start_web.sh) / [`launchers/windows/start_web.bat`](launchers/windows/start_web.bat) | macOS·Linux / Windows 一键启动实时摄像头手势识别 Web Studio（含 `/cases` 互动实验室案例平台） |
| [`launchers/macos/start_pc_controller.sh`](launchers/macos/start_pc_controller.sh) / [`launchers/windows/start_pc_controller.bat`](launchers/windows/start_pc_controller.bat) | macOS·Linux / Windows 一键启动手势操控电脑客户端（自动适配 PowerPoint / WPS / Keynote） |
| [`launchers/macos/start_overlay.sh`](launchers/macos/start_overlay.sh) / [`launchers/windows/start_overlay.bat`](launchers/windows/start_overlay.bat) | macOS·Linux / Windows 一键启动桌面半透明圆形液体状态悬浮窗（也可在网页端一键开启） |
| [`AGENTS.md`](AGENTS.md) / [`CLAUDE.md`](CLAUDE.md) | AI 编程助手协作与改动后自动验收规范（`pytest` + `preflight_check.py` + `eval_benchmark.py`） |
| [`README.md`](README.md) | 项目首页说明、功能速查与本地/云端快速上手指南 |
| [`pyproject.toml`](pyproject.toml) | Python 项目元数据、依赖清单以及 `pytest` / `ruff` 工具配置 |
| [`Dockerfile`](Dockerfile) / [`.dockerignore`](.dockerignore) | Docker 容器化构建配置（支持 Hugging Face Spaces / Render 一键云端部署） |
| [`LICENSE`](LICENSE) | 项目开源许可证（MIT License） |

---

## 快速开始（本地运行：Windows / macOS / Linux）

推荐使用 Python 3.10–3.12：

```bash
# 1. 创建虚拟环境并安装 PyTorch
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# macOS（Intel & Apple Silicon M1–M4，自动支持 MPS 加速）：
pip install torch
# Windows / Linux（CPU 版示例；如有 NVIDIA GPU 可装对应 CUDA 版）：
# pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. 安装本项目及 Web/测试依赖
pip install -e ".[web,dev]"

# 3. 下载本地 MediaPipe Hands 静态资源（约 24MB，避免国内访问 CDN 超时）
python scripts/download_assets.py

# 4. 运行全部自动化测试
pytest -v

# 5. 启动实时摄像头手势识别 Web Studio
python scripts/run_web.py --host 127.0.0.1 --port 8000
# 或一键启动：
#   macOS / Linux: bash launchers/macos/start_web.sh
#   Windows:       双击 launchers/windows/start_web.bat
```

### 手势操控电脑客户端（Windows / macOS 跨平台）

### 用同一段视频反复测试手势

用 Chrome 或 Edge 打开 Web Studio 的「视频评测」（默认地址 [localhost:8000/replay](http://localhost:8000/replay)）。选「开始录制」或导入本地视频。录制不采集声音，原视频留在浏览器中，关键点与时间发送到本项目的识别服务。评测使用独立的模拟触发状态，即使实时操控关闭也可测试，不发送电脑按键或实验操作。

1. 每个动作之间留约 1 秒，手离开画面。也可录一段自然比划，检查误触。
2. 暂停在起手和动作结束处，各取一次当前时间，选择手势，点「添加动作」。每段只期待一次触发，连续缩放的多次触发也会计为重复。未标注时只展示触发记录和处理耗时。
3. 点「开始评测」。按每秒 30 次定位并跳过重复帧。每个区间含起点、不含终点，首次正确触发计为命中。命中数除以动作数为命中率，除以全部触发数为精确率。视频时间轴上的触发延迟与单帧处理耗时分开统计，均不包含实际控机时间。
4. 离开前分别保存视频和标注 JSON。下次导入相同的原视频和标注即可复测，导出的报告 JSON 也能作为标注导入。对比模型时保持追踪设置一致，避免同时训练。

在 Web Studio 运行后，可在新终端启动独立的手势控电脑客户端（默认支持 PPT/Keynote 翻页、缩放、放映开关等，规则见 `configs/pc_control.yaml`）：

```bash
# macOS / Linux:
bash launchers/macos/start_pc_controller.sh
# Windows:
# 双击 launchers/windows/start_pc_controller.bat 或运行 python scripts/pc_controller.py
```

> **macOS 权限提示**：首次运行手势控电脑客户端时，需要前往 **系统设置 -> 隐私与安全性 -> 辅助功能**，为当前使用的终端（如 Terminal / iTerm2 / VS Code）开启权限后重启终端，CoreGraphics 模拟按键才会生效。可先用 `python scripts/pc_controller.py --dry-run` 验证事件连通性。

浏览器打开 **`http://localhost:8000`** 即可：
- 实时 21 点 3D 手部骨架追踪 + `UnifiedGestureGCN` 推理 + DRE 动/静态能量指示；
- 自动跳过虚拟摄像头，并支持下拉框实时切换物理摄像头；
- 网页端直接录制自己的真实静/动态手势样本并一键训练、热更新模型权重。
- 可选「课堂防误触」模式（中央保持 V 手势 0.6 秒唤醒、收起后 6 秒操作窗口），用法与验收标准见 [`docs/CLASSROOM.md`](docs/CLASSROOM.md)。

---

## 云端部署（Docker / Hugging Face Spaces / Render）

项目根目录已内置 [Dockerfile](Dockerfile)，支持一键构建并自带 HTTPS（满足浏览器调用摄像头的安全上下文要求）：

### 本地 Docker 运行
```bash
docker build -t unified-gesture-gcn .
docker run -p 7860:7860 unified-gesture-gcn
# 浏览器打开 http://localhost:7860
```

### 部署到 Hugging Face Spaces（免费公网 HTTPS）
1. 在 [Hugging Face Spaces](https://huggingface.co/new-space) 新建 Space，SDK 选择 **Docker (Blank)**。
2. 将本 GitHub 仓库关联或推送到该 Space，平台会自动按 `Dockerfile` 构建并监听 `7860` 端口。

### 部署到 Render
1. 在 [Render](https://render.com/) 选择 **New Web Service** -> 连接本 GitHub 仓库。
2. Runtime 自动识别为 **Docker**，`Dockerfile` 已自动兼容 Render 注入的 `$PORT` 环境变量。

---

## 论文消融与二次开发

* **消融实验**：复制修改 `configs/default.yaml` 中的 `use_aru`、`use_dru`、`use_dre`、`use_mstcn`、`use_bone_fusion`、`num_groups`，无需改动模型代码。
* **接入真实数据集（SHREC'17 / DHG-14/28 等）**：在 `src/gesture_gcn/data/` 新增 `Dataset` 读取 `(3, T, N)` 序列并传入 `SkeletonPreprocessor(spec)` 即可直接复用训练与推理管线。
