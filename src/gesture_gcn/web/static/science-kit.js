/**
 * ScienceKit v1.0 — Shared zero-dependency runtime library for
 * Unified Gesture GCN interactive science teaching labs & teacher cases.
 *
 * Provides:
 *  - Web Audio procedural sound synthesizer (createSoundFX, bindSoundToggle)
 *  - Floating action toast controller (createToast)
 *  - RFC-4180 UTF-8 BOM CSV export (csvCell, buildCsv, downloadCsv)
 *  - Bottom 8-gesture dock builder & pulse feedback (buildDock, pulseDock)
 *  - Classroom projection clean-mode controller + `F` shortcut (createProjectionController)
 *  - Offline keyboard fallback gesture client (createFallbackCtrl, createGestureClient, bindConnectionPill)
 *  - Canvas 2D rounded-pill & particle/confetti helpers (Canvas.roundRectPath, Canvas.drawPill, Canvas.createBurstSystem, Canvas.createConfettiSystem)
 *
 * Works both in browsers via `<script src="/static/science-kit.js"></script>` (window.ScienceKit)
 * and in Node.js via `require("./science-kit.js")` for unit testing.
 */
(function (root, factory) {
  const api = factory(root);
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.ScienceKit = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function (root) {
  "use strict";

  const DEFAULT_KEY_MAP = Object.freeze({
    ArrowRight: ["navigate", { dir: 1 }],
    ArrowLeft: ["navigate", { dir: -1 }],
    ArrowUp: ["adjust", { delta: 1 }],
    ArrowDown: ["adjust", { delta: -1 }],
    "]": ["fine_tune", { delta: 1 }],
    "[": ["fine_tune", { delta: -1 }],
    "=": ["zoom", { delta: 1 }],
    "+": ["zoom", { delta: 1 }],
    "-": ["zoom", { delta: -1 }],
    " ": ["toggle_play", { state: "toggle" }],
    i: ["toggle_info", {}],
    I: ["toggle_info", {}],
    Enter: ["confirm", {}],
    r: ["reset", {}],
    R: ["reset", {}],
  });

  function isEditableTarget(target) {
    return Boolean(target && /INPUT|TEXTAREA|SELECT/.test(target.tagName || ""));
  }

  // ---------------------------------------------------------------------------
  // 1. RFC-4180 CSV + UTF-8 BOM Download
  // ---------------------------------------------------------------------------
  function csvCell(val) {
    const s = String(val ?? "");
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  function buildCsv(headers, rows, { bom = true } = {}) {
    const lines = [];
    if (Array.isArray(headers) && headers.length) {
      lines.push(headers.map(csvCell).join(","));
    } else if (typeof headers === "string" && headers) {
      lines.push(headers.replace(/\r?\n$/, ""));
    }
    for (const row of rows || []) {
      lines.push(row.map(csvCell).join(","));
    }
    return (bom ? "\uFEFF" : "") + lines.join("\n");
  }

  function downloadCsv({ filename, headers, rows, bom = true } = {}) {
    if (!rows || !rows.length) return false;
    const csv = buildCsv(headers, rows, { bom });
    const BlobCtor = root.Blob;
    const URLObj = root.URL;
    const doc = root.document;
    if (!BlobCtor || !URLObj || !doc) return csv;
    const blob = new BlobCtor([csv], { type: "text/csv;charset=utf-8" });
    const url = URLObj.createObjectURL(blob);
    const a = doc.createElement("a");
    a.href = url;
    a.download = filename || `实验记录_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    setTimeout(() => URLObj.revokeObjectURL(url), 1000);
    return true;
  }

  // ---------------------------------------------------------------------------
  // 2. Procedural Web Audio SoundFX
  // ---------------------------------------------------------------------------
  function createSoundFX(customCues = {}) {
    const fx = {
      enabled: true,
      ctx: null,
      lastTickTs: 0,
      ensure() {
        if (!this.enabled) return null;
        if (!this.ctx) {
          const AC = root.AudioContext || root.webkitAudioContext;
          if (AC) this.ctx = new AC();
        }
        if (this.ctx && this.ctx.state === "suspended") {
          this.ctx.resume().catch(() => {});
        }
        return this.ctx;
      },
      tone(freq, dur, type = "sine", vol = 0.05, slideTo = null, delay = 0) {
        const ac = this.ensure();
        if (!ac) return;
        const now = ac.currentTime + delay;
        const osc = ac.createOscillator();
        const gain = ac.createGain();
        osc.type = type;
        osc.frequency.setValueAtTime(freq, now);
        if (slideTo) osc.frequency.exponentialRampToValueAtTime(slideTo, now + dur);
        gain.gain.setValueAtTime(0.0001, now);
        gain.gain.exponentialRampToValueAtTime(vol, now + 0.008);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
        osc.connect(gain);
        gain.connect(ac.destination);
        osc.start(now);
        osc.stop(now + dur + 0.02);
      },
      chord(freqs, dur = 0.16, type = "triangle", vol = 0.05, stepDelay = 0.07) {
        (freqs || []).forEach((f, i) => this.tone(f, dur, type, vol, null, i * stepDelay));
      },
      playTick(pitchRatio = 0.5, minGapMs = 55) {
        const now = root.performance ? root.performance.now() : Date.now();
        if (now - this.lastTickTs < minGapMs) return;
        this.lastTickTs = now;
        const f = 300 + pitchRatio * 260;
        this.tone(f, 0.035, "triangle", 0.024, f * 1.05);
      },
      playSwitch() {
        this.tone(420, 0.075, "sine", 0.045, 600);
        this.tone(660, 0.085, "triangle", 0.028, 780, 0.035);
      },
      playAdjust(up = true) {
        this.tone(up ? 460 : 380, 0.07, "sine", 0.045, up ? 620 : 300);
      },
      playRecord() {
        this.tone(660, 0.075, "sine", 0.045, 880);
        this.tone(988, 0.1, "triangle", 0.038, null, 0.06);
      },
      playSuccess() {
        this.chord([523, 659, 784, 1046], 0.18, "triangle", 0.052, 0.075);
      },
      playReset() {
        this.tone(480, 0.09, "sine", 0.04, 320);
      },
      playWarn() {
        this.tone(240, 0.12, "sawtooth", 0.045, 180);
      },
    };
    for (const [k, v] of Object.entries(customCues || {})) {
      fx[k] = v;
    }
    return fx;
  }

  function bindSoundToggle(buttonEl, soundFx, { onText = "🔊 音效", offText = "🔇 静音", playOnEnable = false, onToggle } = {}) {
    if (!buttonEl || !soundFx) return;
    buttonEl.onclick = () => {
      soundFx.enabled = !soundFx.enabled;
      buttonEl.classList.toggle("active", soundFx.enabled);
      buttonEl.textContent = soundFx.enabled ? onText : offText;
      if (playOnEnable && soundFx.enabled && typeof soundFx.playSwitch === "function") {
        soundFx.playSwitch();
      }
      if (typeof onToggle === "function") onToggle(soundFx.enabled);
    };
  }

  // ---------------------------------------------------------------------------
  // 3. Action Toast Controller
  // ---------------------------------------------------------------------------
  function createToast({ rootEl, sourceEl, messageEl, defaultSource = "系统", durationMs = 2200 } = {}) {
    let timer = null;
    function show(source, msg) {
      if (sourceEl) sourceEl.textContent = source || defaultSource;
      if (messageEl) messageEl.textContent = msg;
      if (rootEl) rootEl.classList.add("show");
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (rootEl) rootEl.classList.remove("show");
      }, durationMs);
    }
    function hide() {
      clearTimeout(timer);
      if (rootEl) rootEl.classList.remove("show");
    }
    return { show, hide };
  }

  // ---------------------------------------------------------------------------
  // 4. Bottom 8-Gesture Dock
  // ---------------------------------------------------------------------------
  function pulseDock(containerEl, actionName, { durationMs = 340, resetReflow = true } = {}) {
    if (!containerEl) return;
    const el = containerEl.querySelector(`[data-action="${actionName}"]`);
    if (!el) return;
    if (resetReflow) {
      el.classList.remove("pulse");
      void el.offsetWidth;
    }
    el.classList.add("pulse");
    setTimeout(() => el.classList.remove("pulse"), durationMs);
  }

  function buildDock(containerEl, items, { onRun, pulseMs = 340, resetReflow = true } = {}) {
    if (!containerEl) return;
    const doc = root.document;
    containerEl.innerHTML = "";
    (items || []).forEach((it) => {
      const btn = doc.createElement("button");
      btn.className = "gesture-key";
      btn.type = "button";
      btn.dataset.action = it.action;
      btn.innerHTML =
        `<span class="g-icon">${it.icon}</span>` +
        `<span class="g-meta"><span class="g-title">${it.title}</span>` +
        `<span class="g-hint">${it.hint}</span></span>`;
      btn.onclick = () => {
        pulseDock(containerEl, it.action, { durationMs: pulseMs, resetReflow });
        if (typeof it.run === "function") it.run();
        else if (typeof onRun === "function") onRun(it);
      };
      containerEl.appendChild(btn);
    });
  }

  // ---------------------------------------------------------------------------
  // 5. Classroom Projection Clean Mode + `F` Keybinding
  // ---------------------------------------------------------------------------
  function createProjectionController({
    buttonEl = null,
    exitButtonEl = null,
    bodyClass = "projection-mode",
    resize = null,
    resizeDelayMs = 260,
    bindKeyF = true,
    onToggle = null,
    onExitClick = null,
    onKeyToggle = null,
  } = {}) {
    let active = false;
    function toggle(forceState) {
      active = typeof forceState === "boolean" ? forceState : !active;
      if (root.document && root.document.body) {
        root.document.body.classList.toggle(bodyClass, active);
      }
      if (buttonEl) buttonEl.classList.toggle("active", active);
      if (typeof onToggle === "function") onToggle(active);
      if (typeof resize === "function") setTimeout(resize, resizeDelayMs);
      return active;
    }
    if (buttonEl) buttonEl.onclick = () => toggle();
    if (exitButtonEl) {
      exitButtonEl.onclick = () => {
        if (typeof onExitClick === "function") onExitClick();
        else toggle(false);
      };
    }
    let keyHandler = null;
    if (bindKeyF && root.addEventListener) {
      keyHandler = (ev) => {
        if (isEditableTarget(ev.target)) return;
        if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
        if (ev.key === "f" || ev.key === "F") {
          ev.preventDefault();
          if (typeof onKeyToggle === "function") onKeyToggle();
          else toggle();
        }
      };
      root.addEventListener("keydown", keyHandler);
    }
    return {
      toggle,
      isActive: () => active,
      destroy() {
        if (keyHandler && root.removeEventListener) {
          root.removeEventListener("keydown", keyHandler);
        }
      },
    };
  }

  // ---------------------------------------------------------------------------
  // 6. Offline Keyboard Fallback GestureControlClient + Status Pill
  // ---------------------------------------------------------------------------
  function createFallbackCtrl(customKeyMap) {
    const bus = new Map();
    const keyMap = Object.assign({}, DEFAULT_KEY_MAP, customKeyMap || {});
    let keyListener = null;

    function fire(name, payload) {
      const set = bus.get(name);
      if (set) set.forEach((fn) => fn(payload));
    }

    const client = {
      on(name, fn) {
        if (typeof fn !== "function") return () => {};
        if (!bus.has(name)) bus.set(name, new Set());
        bus.get(name).add(fn);
        return () => {
          const set = bus.get(name);
          if (set) set.delete(fn);
        };
      },
      off(name, fn) {
        const set = bus.get(name);
        if (set) set.delete(fn);
      },
      emitAction(action, params = {}, meta = {}) {
        fire(action, Object.assign({ source_gesture_zh: "界面点击" }, params, meta));
        return true;
      },
      getStatus() {
        return {
          connected: false,
          controlEnabled: true,
          labels: [],
          lastError: "GestureControlClient 未加载",
        };
      },
      connect() {
        if (keyListener || !root.addEventListener) return client;
        keyListener = (ev) => {
          if (isEditableTarget(ev.target)) return;
          if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
          const hit = keyMap[ev.key] || keyMap[ev.code];
          if (!hit) return;
          ev.preventDefault();
          fire(hit[0], Object.assign({ source_gesture_zh: "键盘模拟" }, hit[1]));
        };
        root.addEventListener("keydown", keyListener);
        return client;
      },
      disconnect() {
        if (keyListener && root.removeEventListener) {
          root.removeEventListener("keydown", keyListener);
          keyListener = null;
        }
      },
    };
    return client;
  }

  function createGestureClient(options = {}) {
    if (root.GestureControlClient) {
      return new root.GestureControlClient(
        Object.assign({ enableKeyboardFallback: true, minIntervalMs: 140 }, options)
      );
    }
    return createFallbackCtrl(options.keyMap);
  }

  function bindConnectionPill(
    ctrl,
    pillEl,
    textEl,
    {
      disconnectedText = "等待手势引擎（键鼠可用）",
      pausedText = "引擎已连接（暂停中）",
      connectedText = "手势引擎已连接",
    } = {}
  ) {
    if (!ctrl) return () => {};
    return ctrl.on("status", (st) => {
      if (pillEl) {
        pillEl.classList.toggle("connected", Boolean(st.connected && st.controlEnabled));
        pillEl.classList.toggle("paused", Boolean(st.connected && !st.controlEnabled));
      }
      if (textEl) {
        if (!st.connected) textEl.textContent = disconnectedText;
        else if (!st.controlEnabled) textEl.textContent = pausedText;
        else textEl.textContent = connectedText;
      }
    });
  }

  // ---------------------------------------------------------------------------
  // 7. Canvas 2D Helpers (Rounded Rect, Glass Pill, Burst & Confetti Particles)
  // ---------------------------------------------------------------------------
  function roundRectPath(ctx, x, y, w, h, r) {
    const rr = Math.max(0, Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2));
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function drawPill(ctx, text, x, y, opt = {}) {
    const font = opt.font || "600 11.5px -apple-system, 'Microsoft YaHei', sans-serif";
    const padX = opt.padX === undefined ? 8 : opt.padX;
    const h = opt.height || 22;
    const align = opt.align || "center";
    ctx.save();
    ctx.font = font;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const tw = ctx.measureText(text).width;
    const dotSpace = opt.dot ? 13 : 0;
    const w = tw + padX * 2 + dotSpace;
    let left = x - w / 2;
    if (align === "left") left = x;
    else if (align === "right") left = x - w;
    roundRectPath(ctx, left, y - h / 2, w, h, opt.radius === undefined ? h / 2 : opt.radius);
    if (opt.glow) {
      ctx.shadowColor = opt.glow;
      ctx.shadowBlur = opt.glowBlur || 18;
    }
    ctx.fillStyle = opt.bg || "rgba(6, 11, 22, 0.72)";
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.shadowColor = "transparent";
    if (opt.border) {
      ctx.strokeStyle = opt.border;
      ctx.lineWidth = opt.borderWidth || 1;
      ctx.stroke();
    }
    if (opt.dot) {
      ctx.beginPath();
      ctx.fillStyle = opt.dot;
      ctx.arc(left + padX + 3.5, y, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = opt.color || "#e2e8f0";
    ctx.fillText(text, left + padX + dotSpace, y + 0.5);
    ctx.restore();
    return { x: left, y: y - h / 2, w, h };
  }

  function createBurstSystem({ maxCount = 90 } = {}) {
    const items = [];
    function spawn(x, y, opts = {}) {
      const count = opts.count || 16;
      const colors = opts.colors || ["#fbbf24", "#fde68a", "#38bdf8"];
      const speed = opts.speed || 210;
      const gravity = opts.gravity ?? 360;
      const size = opts.size || 4.5;
      for (let i = 0; i < count; i++) {
        if (items.length >= maxCount) items.shift();
        const ang = Math.random() * Math.PI * 2;
        const sp = speed * (0.45 + Math.random() * 0.7);
        items.push({
          x,
          y,
          vx: Math.cos(ang) * sp,
          vy: Math.sin(ang) * sp - 40,
          g: gravity,
          t: 0,
          life: 0.65 + Math.random() * 0.45,
          size: size * (0.7 + Math.random() * 0.5),
          color: colors[i % colors.length],
        });
      }
    }
    function update(dt) {
      for (let i = items.length - 1; i >= 0; i--) {
        const p = items[i];
        p.t += dt;
        if (p.t >= p.life) {
          items.splice(i, 1);
          continue;
        }
        p.vy += p.g * dt;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
      }
    }
    function draw(ctx) {
      if (!items.length) return;
      ctx.save();
      for (const p of items) {
        const a = Math.max(0, 1 - p.t / p.life);
        ctx.globalAlpha = a;
        ctx.fillStyle = p.color;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size * (0.5 + 0.5 * a), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
    function clear() {
      items.length = 0;
    }
    return { items, spawn, update, draw, clear };
  }

  function createConfettiSystem({ maxCount = 120 } = {}) {
    const items = [];
    const defaultColors = ["#38bdf8", "#a855f7", "#fbbf24", "#22c55e", "#f472b6"];
    function spawn(x, y, opts = {}) {
      const count = opts.count || 32;
      const colors = opts.colors || defaultColors;
      for (let i = 0; i < count; i++) {
        if (items.length >= maxCount) items.shift();
        const ang = -Math.PI / 2 + (Math.random() - 0.5) * 1.9;
        const spd = 160 + Math.random() * 240;
        items.push({
          x,
          y,
          vx: Math.cos(ang) * spd,
          vy: Math.sin(ang) * spd - 40,
          rot: Math.random() * Math.PI * 2,
          vrot: (Math.random() - 0.5) * 9,
          w: 6 + Math.random() * 4,
          h: 3.5 + Math.random() * 2.5,
          color: colors[i % colors.length],
          life: 1.4 + Math.random() * 0.7,
          t: 0,
        });
      }
    }
    function update(dt) {
      for (let i = items.length - 1; i >= 0; i--) {
        const c = items[i];
        c.t += dt;
        if (c.t >= c.life) {
          items.splice(i, 1);
          continue;
        }
        c.vy += 420 * dt;
        c.vx *= 0.992;
        c.x += c.vx * dt;
        c.y += c.vy * dt;
        c.rot += c.vrot * dt;
      }
    }
    function draw(ctx) {
      if (!items.length) return;
      ctx.save();
      for (const c of items) {
        const a = Math.max(0, 1 - c.t / c.life);
        ctx.save();
        ctx.globalAlpha = a;
        ctx.translate(c.x, c.y);
        ctx.rotate(c.rot);
        ctx.fillStyle = c.color;
        ctx.fillRect(-c.w / 2, -c.h / 2, c.w, c.h);
        ctx.restore();
      }
      ctx.restore();
    }
    function clear() {
      items.length = 0;
    }
    return { items, spawn, update, draw, clear };
  }

  return {
    version: "1.0.0",
    DEFAULT_KEY_MAP,
    isEditableTarget,
    csvCell,
    buildCsv,
    downloadCsv,
    createSoundFX,
    bindSoundToggle,
    createToast,
    pulseDock,
    buildDock,
    createProjectionController,
    createFallbackCtrl,
    createGestureClient,
    bindConnectionPill,
    Canvas: {
      roundRectPath,
      drawPill,
      createBurstSystem,
      createConfettiSystem,
    },
  };
});
