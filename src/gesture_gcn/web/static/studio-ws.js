/**
 * studio-ws.js — Realtime WebSocket transport (/ws/predict & /ws/pointer),
 * overlay & control config synchronization, latency/profile widgets, hand result
 * panels, and Canvas 2D skeleton/zoom/active-zone rendering for Web Studio.
 */
(function (root, factory) {
  const api = factory(root);
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.StudioWS = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function (root) {
  "use strict";

  const WS_MAX_INFLIGHT = 2;

  function createDefaultControlConfig() {
    return {
      enabled: true,
      confidence_threshold: 0.72,
      hold_frames: 4,
      cooldown_sec: 0.55,
      require_left_lock: false,
      lock_gesture: "static_open_palm",
      active_zone_margin_x: 0.08,
      active_zone_margin_top: 0.04,
      active_zone_margin_bottom: 0.16,
      subscribers: 0,
    };
  }

  function create(studio) {
    const { dom, state, labels } = studio;
    const ctx = dom.ctx;
    const canvas = dom.canvas;

    let overlayRunning = false;
    let overlayDisplaySyncedFromLocal = false;
    let activeUseShapeBranch = false;
    let shapeBranchSynced = false;
    let lastTriggeredText = "等待触发";
    let wsPending = false;
    let wsInflight = 0;
    let wsPendingSince = 0;
    let pointerWs = null;
    let pointerEnabled = true;

    const classroom = new root.ClassroomGate();
    state.classroom = classroom;

    function zhLabel(name) {
      return labels.zhLabel(name, state.customGestureMap);
    }

    // ---- Desktop Overlay Button & Display Settings ----
    function renderOverlayButtonUI() {
      if (!dom.btnOverlay) return;
      dom.btnOverlay.classList.toggle("active", Boolean(overlayRunning));
      dom.btnOverlay.textContent = overlayRunning ? "🫧 关闭圆形悬浮窗" : "🫧 圆形状态悬浮窗";
    }

    async function toggleDesktopOverlay() {
      if (!dom.btnOverlay) return;
      dom.btnOverlay.disabled = true;
      try {
        const res = await fetch("/api/overlay/toggle", { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        overlayRunning = Boolean(data.running);
        renderOverlayButtonUI();
        studio.logMsg(
          overlayRunning
            ? "已开启桌面半透明圆形悬浮窗（可任意拖动、滚轮调透明度、右键快捷菜单，悬浮于其他应用之上）。"
            : "已关闭桌面圆形状态悬浮窗。"
        );
      } catch (err) {
        studio.logMsg("切换圆形悬浮窗失败: " + err.message);
      } finally {
        dom.btnOverlay.disabled = false;
      }
    }

    function readOverlayDisplayUI() {
      const els = dom.ovDisplayEls;
      return {
        show_function: Boolean(els.show_function?.checked ?? true),
        show_gesture: Boolean(els.show_gesture?.checked ?? true),
        show_liquid: Boolean(els.show_liquid?.checked ?? true),
        show_accuracy_text: Boolean(els.show_accuracy_text?.checked ?? true),
        show_hand_title: Boolean(els.show_hand_title?.checked ?? true),
      };
    }

    function applyOverlayDisplayUI(cfg) {
      if (!cfg || typeof cfg !== "object") return;
      for (const [k, el] of Object.entries(dom.ovDisplayEls)) {
        if (el && typeof cfg[k] === "boolean") el.checked = cfg[k];
      }
      try {
        localStorage.setItem("overlayDisplayV1", JSON.stringify(readOverlayDisplayUI()));
      } catch (_) {}
    }

    async function syncOverlayDisplayToServer() {
      const payload = readOverlayDisplayUI();
      try {
        localStorage.setItem("overlayDisplayV1", JSON.stringify(payload));
      } catch (_) {}
      try {
        const res = await fetch("/api/overlay/display", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (res.ok) applyOverlayDisplayUI(await res.json());
      } catch (_) {}
    }

    // ---- Shape Branch Hint & Control Config ----
    function renderShapeBranchHint() {
      const checked = Boolean(dom.useShapeBranchEl.checked);
      if (checked === activeUseShapeBranch) {
        dom.shapeBranchHintEl.textContent = activeUseShapeBranch
          ? "当前模型: 已启用（局部轮廓与扫掠形状）"
          : "当前模型: 未启用（纯骨架 GCN）";
        dom.shapeBranchHintEl.style.color = activeUseShapeBranch ? "var(--green)" : "var(--muted)";
      } else {
        dom.shapeBranchHintEl.textContent = checked
          ? "待启用：点击「一键训练并热加载」生效"
          : "待关闭：点击「一键训练并热加载」生效";
        dom.shapeBranchHintEl.style.color = "var(--amber)";
      }
    }

    function renderHeroControlUI() {
      const on = Boolean(state.controlConfig.enabled);
      const sub = state.controlConfig.subscribers || 0;
      if (dom.heroControlToggleEl) dom.heroControlToggleEl.checked = on;
      if (dom.controlEnabledEl) dom.controlEnabledEl.checked = on;
      if (dom.heroControlBarEl) dom.heroControlBarEl.classList.toggle("paused", !on);
      if (dom.heroControlPillEl) {
        dom.heroControlPillEl.textContent = on
          ? (sub > 0 ? `操控中 · ${sub} 端在线` : "已开启")
          : "已暂停操控";
      }
      if (dom.heroControlSubEl) {
        dom.heroControlSubEl.textContent = on
          ? "实时识别正常，手势触发将推送电脑操控指令（关闭后可自由比划不误触）"
          : "已暂停电脑操控指令推送（画面与骨架识别继续运行，不会误翻页/缩放）";
      }
      if (dom.stagePauseBadgeEl) {
        dom.stagePauseBadgeEl.classList.toggle("show", !on);
      }
    }

    function renderControlStatus() {
      const sub = state.controlConfig.subscribers || 0;
      const stateText = state.controlConfig.enabled ? `操控端: ${sub}` : `已暂停 (操控端: ${sub})`;
      dom.controlStatusEl.textContent = `${stateText} | ${lastTriggeredText}`;
      dom.controlStatusEl.style.color = state.controlConfig.enabled
        ? (sub > 0 ? "var(--green)" : "var(--accent)")
        : "var(--muted)";
      renderHeroControlUI();
    }

    async function setControlEnabled(nextEnabled, announce = false) {
      const enabled = Boolean(nextEnabled);
      state.controlConfig.enabled = enabled;
      if (dom.controlEnabledEl) dom.controlEnabledEl.checked = enabled;
      if (dom.heroControlToggleEl) dom.heroControlToggleEl.checked = enabled;
      renderControlStatus();
      if (announce) {
        studio.logMsg(
          enabled
            ? "已开启手势操控：手势触发将正常推送操控指令。"
            : "已暂停手势操控：可自由比划，不会触发电脑翻页或缩放。"
        );
      }
      await syncControlConfig();
    }

    async function syncControlConfig() {
      state.controlConfig.enabled = Boolean(dom.controlEnabledEl.checked);
      state.controlConfig.require_left_lock = dom.requireLeftLockEl.checked;
      renderHeroControlUI();
      try {
        const res = await fetch("/api/control/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            enabled: state.controlConfig.enabled,
            require_left_lock: state.controlConfig.require_left_lock,
            lock_gesture: state.controlConfig.lock_gesture,
          }),
        });
        if (res.ok) {
          state.controlConfig = await res.json();
          renderControlStatus();
        }
      } catch (_) {}
    }

    // ---- Status & Hand Panels ----
    async function fetchStatus() {
      try {
        const res = await fetch("/api/status");
        const data = await res.json();
        state.recordedCounts = data.recorded_counts || {};
        activeUseShapeBranch = Boolean(data.use_shape_branch);
        if (!shapeBranchSynced) {
          dom.useShapeBranchEl.checked = activeUseShapeBranch;
          shapeBranchSynced = true;
        }
        renderShapeBranchHint();
        const shapeTag = activeUseShapeBranch ? "相对形状分支: 开启" : "相对形状分支: 关闭";
        dom.modelMeta.textContent =
          `运行设备: ${labels.zhDevice(data.device)} | 骨架: ${labels.zhSkeleton(data.skeleton_type)} | 窗口: ${data.seq_len} 帧 | 参数量: ${data.params_m}M | 类别数: ${data.labels.length} | ${shapeTag}`;
        if (typeof data.overlay_running === "boolean") {
          overlayRunning = data.overlay_running;
          renderOverlayButtonUI();
        }
        if (data.overlay_display) {
          if (!overlayDisplaySyncedFromLocal) {
            overlayDisplaySyncedFromLocal = true;
            let savedDisp = null;
            try {
              const raw = localStorage.getItem("overlayDisplayV1");
              if (raw) savedDisp = JSON.parse(raw);
            } catch (_) {}
            if (savedDisp && typeof savedDisp === "object") {
              applyOverlayDisplayUI(savedDisp);
              syncOverlayDisplayToServer();
            } else {
              applyOverlayDisplayUI(data.overlay_display);
            }
          } else {
            applyOverlayDisplayUI(data.overlay_display);
          }
        }
        if (data.control) {
          state.controlConfig = data.control;
          dom.controlEnabledEl.checked = Boolean(state.controlConfig.enabled);
          if (dom.heroControlToggleEl) dom.heroControlToggleEl.checked = Boolean(state.controlConfig.enabled);
          dom.requireLeftLockEl.checked = Boolean(state.controlConfig.require_left_lock);
          renderControlStatus();
        }
        if (data.backups) {
          const btnRestore = document.getElementById("btnRestoreCkpt");
          if (btnRestore) {
            btnRestore.style.display = data.backups.has_previous_backup ? "inline-flex" : "none";
          }
        }
        if (studio.train) studio.train.renderChips();
      } catch (_) {
        dom.modelMeta.textContent =
          "后端连接失败，请先运行启动脚本（launchers/windows/start_web.bat 或 launchers/macos/start_web.sh）启动服务";
      }
    }

    function resetHandPanel(side) {
      const ui = dom.handUI[side];
      if (!ui) return;
      ui.panel.classList.add("idle");
      ui.label.textContent = `等待${ui.name}进入`;
      ui.conf.textContent = "置信度: --";
      ui.latency.textContent = "延迟: -- ms";
      ui.energy.textContent = "能量: 0.000 | 窗口: 0%";
      ui.mode.textContent = "未检测";
      ui.mode.className = "tag idle";
      ui.probList.innerHTML = `<div class="prob-empty">等待${ui.name}关键点输入...</div>`;
    }

    function resetAllHandPanels() {
      state.lastPred = { Left: null, Right: null };
      state.handMissFrames = { Left: 0, Right: 0 };
      state.handTrack = { Left: null, Right: null };
      state.handAppearStreak = { Left: 0, Right: 0 };
      resetHandPanel("Left");
      resetHandPanel("Right");
    }

    function renderHandResult(side, d) {
      const ui = dom.handUI[side];
      if (!ui) return;
      const zh = zhLabel(d.label);
      ui.panel.classList.remove("idle");
      ui.label.textContent = zh;
      ui.conf.textContent = `置信度: ${(d.confidence * 100).toFixed(1)}%`;
      ui.latency.textContent = `延迟: ${d.latency_ms.toFixed(1)} ms`;
      ui.energy.textContent = `能量: ${d.motion_energy.toFixed(4)} | 窗口: ${Math.round(d.buffer_fill * 100)}%`;
      ui.mode.textContent = d.is_dynamic ? "动态手势" : "静态手势";
      ui.mode.className = "tag " + (d.is_dynamic ? "dynamic" : "static");

      const entries = Object.entries(d.probabilities).sort((a, b) => b[1] - a[1]);
      ui.probList.innerHTML = entries
        .map(([k, v]) => `
          <div class="prob-row">
            <span class="prob-name" title="${k}">${zhLabel(k)}</span>
            <div class="bar-bg"><div class="bar-fill" style="width:${(v * 100).toFixed(1)}%"></div></div>
            <span style="width:36px;text-align:right;">${(v * 100).toFixed(0)}%</span>
          </div>
        `)
        .join("");
    }

    // ---- WebSocket /ws/predict & /ws/pointer ----
    function wsDone() {
      wsInflight = Math.max(0, wsInflight - 1);
      wsPending = wsInflight > 0;
    }

    function connectPointerWS() {
      if (!pointerEnabled || !state.ws || (pointerWs && pointerWs.readyState < 2)) return;
      const proto = location.protocol === "https:" ? "wss" : "ws";
      try {
        pointerWs = new WebSocket(`${proto}://${location.host}/ws/pointer`);
      } catch (_) {
        pointerWs = null;
        return;
      }
      const current = pointerWs;
      pointerWs.onclose = () => {
        if (pointerWs !== current) return;
        pointerWs = null;
        if (pointerEnabled) setTimeout(connectPointerWS, 1500);
      };
      pointerWs.onerror = () => {};
    }

    function closeSockets() {
      if (state.ws) {
        try { state.ws.close(); } catch (_) {}
        state.ws = null;
      }
      if (pointerWs) {
        try { pointerWs.close(); } catch (_) {}
        pointerWs = null;
      }
      wsInflight = 0;
      wsPending = false;
      wsPendingSince = 0;
    }

    function connectWS() {
      if (state.ws) {
        try { state.ws.close(); } catch (_) {}
      }
      wsPending = false;
      wsPendingSince = 0;
      wsInflight = 0;
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${location.host}/ws/predict`);
      state.ws = ws;
      connectPointerWS();
      ws.onmessage = (evt) => {
        const d = JSON.parse(evt.data);
        if (d.status === "reset" || d.status === "hands_idle") return;
        wsDone();
        if (d.status === "training") return;
        if (d.error) return;
        if (typeof d.subscribers === "number") {
          state.controlConfig.subscribers = d.subscribers;
        }
        if (typeof d.control_enabled === "boolean" && d.control_enabled !== state.controlConfig.enabled) {
          state.controlConfig.enabled = d.control_enabled;
          renderControlStatus();
        }
        if (typeof d.overlay_running === "boolean" && d.overlay_running !== overlayRunning) {
          overlayRunning = d.overlay_running;
          renderOverlayButtonUI();
        }
        if (d.overlay_display && typeof d.overlay_display === "object") {
          applyOverlayDisplayUI(d.overlay_display);
        }
        if (d.results && typeof d.results === "object") {
          state.lastTwoHandZoom = (d.two_hand_zoom && typeof d.two_hand_zoom === "object")
            ? d.two_hand_zoom
            : { active: false };
          for (const [rawSide, res] of Object.entries(d.results)) {
            const side = rawSide === "Left" ? "Left" : "Right";
            state.lastPred[side] = res;
            renderHandResult(side, res);
            if (res.triggered_event) {
              const ev = res.triggered_event;
              const hName = ev.hand === "Both" ? "双手" : (ev.hand === "Left" ? "左手" : "右手");
              lastTriggeredText = `⚡ ${hName}·${zhLabel(ev.gesture)} (${Math.round(ev.confidence * 100)}%)`;
            }
          }
          if (d.triggered_event) {
            const ev = d.triggered_event;
            const hName = ev.hand === "Both" ? "双手" : (ev.hand === "Left" ? "左手" : "右手");
            lastTriggeredText = `⚡ ${hName}·${zhLabel(ev.gesture)} (${Math.round(ev.confidence * 100)}%)`;
          }
          renderControlStatus();
          return;
        }
        const side = d.hand === "Left" ? "Left" : "Right";
        state.lastPred[side] = d;
        renderHandResult(side, d);
        if (d.triggered_event) {
          const ev = d.triggered_event;
          const hName = ev.hand === "Left" ? "左手" : "右手";
          lastTriggeredText = `⚡ ${hName}·${zhLabel(ev.gesture)} (${Math.round(ev.confidence * 100)}%)`;
          renderControlStatus();
        }
      };
      ws.onerror = () => { wsInflight = 0; wsPending = false; };
      ws.onclose = () => { wsInflight = 0; wsPending = false; };
    }

    function clearInference(hand) {
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ action: "reset", hand }));
      }
    }

    function sendHandsIdle(hand) {
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        const msg = hand ? { action: "hands_idle", hand } : { action: "hands_idle" };
        state.ws.send(JSON.stringify(msg));
      }
    }

    function notifyHandLost(side) {
      if (pointerWs && pointerWs.readyState === WebSocket.OPEN) {
        try { pointerWs.send(JSON.stringify({ hands: { [side]: [] } })); } catch (_) {}
      }
      sendHandsIdle(side);
    }

    function resetInferenceAll() {
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ action: "reset" }));
      }
    }

    function sendHandsBatch(handsBatch, worldBatch) {
      handsBatch = root.classroomBatch(classroom, handsBatch, studio.trackingTime(), {
        aspect: state.video?.videoWidth / state.video?.videoHeight || 1,
        faces: dom.antiFaceEl?.checked ? state.cachedFaceBoxes : [],
        classroomMode: Boolean(dom.classroomMode?.checked),
        controlEnabled: state.controlConfig.enabled,
        isRecordBusy: state.isRecordBusy,
        wsOpen: Boolean(state.ws && state.ws.readyState === WebSocket.OPEN),
      }, clearInference);
      if (!handsBatch || Object.keys(handsBatch).length === 0) return;
      const now = Date.now();
      if (wsPending && now - wsPendingSince > 2000) {
        wsInflight = 0; // 超时自解锁，防止偶发丢包导致卡死
        wsPending = false;
      }
      let sentInlinePointer = false;
      if (state.ws && state.ws.readyState === WebSocket.OPEN && wsInflight < WS_MAX_INFLIGHT) {
        wsInflight += 1;
        wsPending = true;
        wsPendingSince = now;
        const payload = { hands: handsBatch, t: state.processingFrameTs };
        if (worldBatch && Object.keys(worldBatch).length > 0) {
          const filteredWorld = {};
          for (const k of Object.keys(handsBatch)) {
            if (worldBatch[k]) filteredWorld[k] = worldBatch[k];
          }
          if (Object.keys(filteredWorld).length > 0) payload.world_hands = filteredWorld;
        }
        if (pointerEnabled) {
          payload.pointer = true;
          sentInlinePointer = true;
        }
        // 使用取帧时刻，包含 MediaPipe 和前端排队耗时。
        state.ws.send(JSON.stringify(payload));
      }
      if (!sentInlinePointer && pointerEnabled && pointerWs && pointerWs.readyState === WebSocket.OPEN && pointerWs.bufferedAmount < 16384) {
        try {
          pointerWs.send(JSON.stringify({ hands: handsBatch, t: state.processingFrameTs }));
        } catch (_) {}
      }
    }

    // ---- Canvas 2D Skeleton, Active Zone & Two-Hand Zoom Overlays ----
    function drawActiveZoneGuide() {
      const mx = Number(state.controlConfig.active_zone_margin_x || 0);
      const mt = Number(state.controlConfig.active_zone_margin_top || 0);
      const mb = Number(state.controlConfig.active_zone_margin_bottom || 0);
      if (mx <= 0 && mt <= 0 && mb <= 0) return;
      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 6]);
      ctx.strokeRect(
        mx * canvas.width,
        mt * canvas.height,
        Math.max(0, 1 - 2 * mx) * canvas.width,
        Math.max(0, 1 - mt - mb) * canvas.height
      );
      ctx.restore();
    }

    function drawHandLabel(lm, side, color) {
      const w = canvas.width;
      const h = canvas.height;
      const name = side === "Left" ? "左手" : "右手";
      ctx.font = "bold 28px 'Microsoft YaHei', sans-serif";
      const tx = lm[0].x * w + 11;
      const ty = lm[0].y * h - 11;
      ctx.save();
      ctx.translate(tx, ty);
      ctx.scale(-1, 1);
      ctx.fillStyle = "rgba(0,0,0,.6)";
      ctx.fillText(name, 2, 2);
      ctx.fillStyle = color;
      ctx.fillText(name, 0, 0);
      ctx.restore();
    }

    function drawHandSkeleton(lm, side) {
      const col = labels.HAND_COLORS[side] || labels.HAND_COLORS.Right;
      if (typeof root.drawConnectors === "function" && typeof root.drawLandmarks === "function" && typeof root.HAND_CONNECTIONS !== "undefined") {
        root.drawConnectors(ctx, lm, root.HAND_CONNECTIONS, { color: col.line, lineWidth: 3 });
        root.drawLandmarks(ctx, lm, { color: col.joint, lineWidth: 1, radius: 3 });
        drawHandLabel(lm, side, col.text);
        return;
      }
      const w = canvas.width;
      const h = canvas.height;
      ctx.strokeStyle = col.line;
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (const [a, b] of labels.FALLBACK_HAND_CONNECTIONS) {
        ctx.moveTo(lm[a].x * w, lm[a].y * h);
        ctx.lineTo(lm[b].x * w, lm[b].y * h);
      }
      ctx.stroke();

      ctx.fillStyle = col.joint;
      for (const p of lm) {
        ctx.beginPath();
        ctx.arc(p.x * w, p.y * h, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
      drawHandLabel(lm, side, col.text);
    }

    function drawTwoHandZoomOverlay(leftLm, rightLm) {
      if (!leftLm || !rightLm) return;
      if (dom.requireLeftLockEl && dom.requireLeftLockEl.checked) return;
      if (dom.controlEnabledEl && !dom.controlEnabledEl.checked) return;
      const leftOpen = labels.handOpen4Ratio(leftLm);
      const rightOpen = labels.handOpen4Ratio(rightLm);
      const bothFist = leftOpen <= 1.05 && rightOpen <= 1.05;
      const active = leftOpen >= 1.20 && rightOpen >= 1.20;
      const w = canvas.width;
      const h = canvas.height;
      const lc = studio.roi.palmCenter(leftLm);
      const rc = studio.roi.palmCenter(rightLm);
      const x1 = lc.cx * w;
      const y1 = lc.cy * h;
      const x2 = rc.cx * w;
      const y2 = rc.cy * h;
      const mx = (x1 + x2) * 0.5;
      const my = (y1 + y2) * 0.5;

      ctx.save();
      ctx.setLineDash(active ? [8, 6] : [4, 6]);
      ctx.lineWidth = active ? 3 : 2;
      ctx.strokeStyle = active
        ? "rgba(167, 139, 250, 0.92)"
        : (bothFist ? "rgba(251, 191, 36, 0.80)" : "rgba(148, 163, 184, 0.55)");
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);

      for (const [px, py] of [[x1, y1], [x2, y2]]) {
        ctx.beginPath();
        ctx.arc(px, py, active ? 6 : 4, 0, Math.PI * 2);
        ctx.fillStyle = active ? "#a78bfa" : (bothFist ? "#fbbf24" : "#94a3b8");
        ctx.fill();
      }

      const label = active
        ? "双手缩放"
        : (bothFist ? "双手握拳(原地张掌重置 / 移动换位)" : "握拳松开(可重置手位)");
      ctx.translate(mx, my - 14);
      ctx.scale(-1, 1);
      ctx.font = "bold 16px 'Microsoft YaHei', sans-serif";
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = active ? "rgba(15, 23, 42, 0.78)" : "rgba(15, 23, 42, 0.65)";
      ctx.fillRect(-tw / 2 - 8, -15, tw + 16, 22);
      ctx.fillStyle = active ? "#c4b5fd" : (bothFist ? "#fde68a" : "#cbd5e1");
      ctx.textAlign = "center";
      ctx.fillText(label, 0, 1);
      ctx.restore();
    }

    // ---- Latency Chip & Scene Profiles ----
    function renderLatencyChip(snap) {
      const chip = document.getElementById("latChip");
      const val = document.getElementById("latValue");
      if (!chip || !val || !snap || !snap.stages) return;
      const paired = snap.stages.frame_to_key;
      const p95 = paired && paired.count ? paired.p95 : null;
      val.textContent = p95 === null ? "--" : p95.toFixed(0);
      chip.classList.toggle("warn", p95 > 250 && p95 <= 300);
      chip.classList.toggle("bad", p95 > 300);
      chip.title = p95 === null
        ? "等待控机端执行实际动作，暂无配对样本"
        : `触发帧读取至按键调用完成 · P50 ${paired.p50.toFixed(0)} ms · P95 ${p95.toFixed(0)} ms · 累计 ${paired.count} 次（不含起手到触发前的等待）`;
    }

    async function pollLatency() {
      try {
        const res = await fetch("/api/latency");
        if (res.ok) renderLatencyChip(await res.json());
      } catch (_) {}
    }

    async function loadProfiles() {
      const sel = document.getElementById("profileSelect");
      if (!sel) return;
      try {
        const res = await fetch("/api/profiles");
        if (!res.ok) return;
        const data = await res.json();
        sel.innerHTML = "";
        for (const p of data.profiles || []) {
          const opt = document.createElement("option");
          opt.value = p.id;
          opt.textContent = p.name;
          opt.title = p.description || "";
          if (p.id === data.active) opt.selected = true;
          sel.appendChild(opt);
        }
      } catch (_) {}
    }

    async function setActiveProfile(id) {
      try {
        const res = await fetch("/api/profiles/active", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id }),
        });
        if (!res.ok) return;
        const data = await res.json();
        if (data.control && typeof data.control.enabled === "boolean") {
          state.controlConfig.enabled = data.control.enabled;
          renderControlStatus();
        }
        lastTriggeredText = `🎬 场景切换：${(data.active_profile && data.active_profile.name) || id}`;
        renderControlStatus();
      } catch (_) {}
    }

    async function syncProfileSelection() {
      try {
        const res = await fetch("/api/profiles");
        if (!res.ok) return;
        const data = await res.json();
        const sel = document.getElementById("profileSelect");
        if (sel && data.active && sel.value !== data.active) sel.value = data.active;
      } catch (_) {}
    }

    // ---- Bind DOM listeners once ----
    function bindEvents() {
      if (dom.btnOverlay) dom.btnOverlay.onclick = toggleDesktopOverlay;
      for (const el of Object.values(dom.ovDisplayEls)) {
        if (el) el.onchange = syncOverlayDisplayToServer;
      }
      if (dom.useShapeBranchEl) dom.useShapeBranchEl.onchange = renderShapeBranchHint;
      if (dom.controlEnabledEl) {
        dom.controlEnabledEl.onchange = () => setControlEnabled(dom.controlEnabledEl.checked, true);
      }
      if (dom.heroControlToggleEl) {
        dom.heroControlToggleEl.onchange = () => setControlEnabled(dom.heroControlToggleEl.checked, true);
      }
      if (dom.requireLeftLockEl) dom.requireLeftLockEl.onchange = syncControlConfig;
      if (dom.classroomMode) {
        dom.classroomMode.onchange = () => {
        state.lifted = state.recovered = 0;
        root.classroomToggle(classroom, clearInference);
      };
      }
      const profileSel = document.getElementById("profileSelect");
      if (profileSel) {
        profileSel.addEventListener("change", (ev) => setActiveProfile(ev.target.value));
      }
      // 外部（激光笔 / 3D 演示页）可随时开关连续指针流
      root.setPointerStream = (on) => {
        pointerEnabled = Boolean(on);
        if (pointerEnabled && (!pointerWs || pointerWs.readyState > 1)) connectPointerWS();
        if (!pointerEnabled && pointerWs) {
          try { pointerWs.close(); } catch (_) {}
          pointerWs = null;
        }
        return pointerEnabled;
      };
      if (!state.replayMode) {
        setInterval(pollLatency, 2000);
        setInterval(syncProfileSelection, 8000);
        loadProfiles().then(pollLatency);
      }
    }

    return {
      WS_MAX_INFLIGHT,
      bindEvents,
      renderOverlayButtonUI,
      toggleDesktopOverlay,
      readOverlayDisplayUI,
      applyOverlayDisplayUI,
      syncOverlayDisplayToServer,
      renderShapeBranchHint,
      renderHeroControlUI,
      renderControlStatus,
      setControlEnabled,
      syncControlConfig,
      fetchStatus,
      resetHandPanel,
      resetAllHandPanels,
      renderHandResult,
      connectWS,
      connectPointerWS,
      closeSockets,
      wsDone,
      clearInference,
      sendHandsIdle,
      notifyHandLost,
      resetInferenceAll,
      sendHandsBatch,
      drawActiveZoneGuide,
      drawHandLabel,
      drawHandSkeleton,
      drawTwoHandZoomOverlay,
      renderLatencyChip,
      pollLatency,
      loadProfiles,
      setActiveProfile,
      syncProfileSelection,
      getActiveUseShapeBranch: () => activeUseShapeBranch,
      setActiveUseShapeBranch: (v) => { activeUseShapeBranch = Boolean(v); },
      resetShapeBranchSync: () => { shapeBranchSynced = false; },
      isOverlayRunning: () => overlayRunning,
      isPointerEnabled: () => pointerEnabled,
    };
  }

  return {
    WS_MAX_INFLIGHT,
    createDefaultControlConfig,
    create,
  };
});
