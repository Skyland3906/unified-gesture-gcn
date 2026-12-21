/**
 * GestureControlClient — Decoupled Semantic Gesture Interaction SDK (v1.1)
 *
 * Bridges the Unified Gesture GCN backend (/ws/actions) and any interactive
 * HTML scene (e.g. primary school science demos, 3D viewers, slide decks).
 *
 * Usage:
 *   const ctrl = new GestureControlClient({ enableKeyboardFallback: true });
 *   ctrl.on("navigate", ({ dir }) => ...);
 *   ctrl.on("adjust",   ({ delta }) => ...);
 *   ctrl.on("zoom",     ({ delta }) => ...);
 *   ctrl.on("fine_tune", ({ delta }) => ...);
 *   ctrl.on("toggle_play", ({ state }) => ...);
 *   ctrl.on("toggle_info", () => ...);
 *   ctrl.on("confirm",  () => ...);
 *   ctrl.on("reset",    () => ...);
 *   ctrl.connect();
 */
(function (global) {
  "use strict";

  const DEFAULT_GESTURE_MAP = {
    dynamic_swipe_right: { action: "navigate", params: { dir: 1 } },
    dynamic_swipe_left: { action: "navigate", params: { dir: -1 } },
    dynamic_swipe_up: { action: "adjust", params: { delta: 1 } },
    dynamic_swipe_down: { action: "adjust", params: { delta: -1 } },
    combo_two_hand_zoom_in: { action: "zoom", params: { delta: 1 } },
    combo_two_hand_zoom_out: { action: "zoom", params: { delta: -1 } },
    static_thumb_up: { action: "fine_tune", params: { delta: 1 } },
    static_thumb_down: { action: "fine_tune", params: { delta: -1 } },
    static_fist: { action: "toggle_play", params: { state: "pause" } },
    static_open_palm: { action: "toggle_play", params: { state: "play" } },
    dynamic_grab_close: { action: "toggle_play", params: { state: "toggle" } },
    static_peace: { action: "toggle_info", params: {} },
    static_ok_pinch: { action: "confirm", params: {} },
    combo_two_hand_peace: { action: "toggle_view", params: {} },
    combo_two_hand_ok: { action: "toggle_hand_direct", params: {} },
    combo_two_hand_fist_palm: { action: "reset", params: {} },
  };

  const GESTURE_ZH = {
    static_open_palm: "张开手掌",
    static_fist: "握拳",
    static_ok_pinch: "OK 捏合",
    static_peace: "剪刀手",
    static_thumb_up: "大拇指向上",
    static_thumb_down: "大拇指向下",
    dynamic_swipe_right: "向右划",
    dynamic_swipe_left: "向左划",
    dynamic_swipe_up: "向上划",
    dynamic_swipe_down: "向下划",
    dynamic_push: "前推",
    dynamic_pull: "后拉",
    dynamic_grab_close: "抓握",
    combo_two_hand_zoom_in: "双手拉开",
    combo_two_hand_zoom_out: "双手合拢",
    combo_two_hand_fist_palm: "双手握拳→张掌",
    combo_two_hand_peace: "双手剪刀手",
    combo_two_hand_ok: "双手 OK",
    keyboard: "键盘模拟",
    ui_button: "界面点击",
  };

  function resolveDefaultUrls() {
    if (
      typeof window !== "undefined" &&
      window.location &&
      (window.location.protocol === "http:" || window.location.protocol === "https:")
    ) {
      const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const host = window.location.host;
      return {
        wsUrl: `${wsProto}//${host}/ws/actions`,
        apiBase: `${window.location.protocol}//${host}`,
      };
    }
    return {
      wsUrl: "ws://127.0.0.1:8000/ws/actions",
      apiBase: "http://127.0.0.1:8000",
    };
  }

  class GestureControlClient {
    constructor(options = {}) {
      const defaults = resolveDefaultUrls();
      this.wsUrl = options.wsUrl || defaults.wsUrl;
      this.apiBase = (options.apiBase || defaults.apiBase).replace(/\/+$/, "");
      this.autoReconnect = options.autoReconnect !== false;
      this.enableKeyboardFallback = options.enableKeyboardFallback !== false;
      this.reconnectBaseMs = options.reconnectBaseMs || 1200;
      this.reconnectMaxMs = options.reconnectMaxMs || 6000;
      this.minIntervalMs = options.minIntervalMs || 140;
      this.gestureOverrides = Object.assign({}, options.gestureOverrides || {});

      this._listeners = new Map();
      this._ws = null;
      this._reconnectTimer = null;
      this._pingTimer = null;
      this._reconnectAttempts = 0;
      this._closedByUser = false;
      this._lastActionTs = new Map();
      this._status = {
        connected: false,
        controlEnabled: true,
        labels: [],
        url: this.wsUrl,
        lastError: null,
      };
      this._boundKeyDown = this._onKeyDown.bind(this);
      this._keyboardAttached = false;
      this._boundReportState = () => this._reportClientState();
      this._boundPageHide = () => this._reportClientState({ active: false, visible: false });
      this._stateListenersAttached = false;
    }

    /** Subscribe to a semantic action or lifecycle event ('status', 'action', 'raw'). */
    on(eventName, handler) {
      if (typeof handler !== "function") return () => {};
      if (!this._listeners.has(eventName)) {
        this._listeners.set(eventName, new Set());
      }
      this._listeners.get(eventName).add(handler);
      return () => this.off(eventName, handler);
    }

    off(eventName, handler) {
      const set = this._listeners.get(eventName);
      if (set) set.delete(handler);
    }

    getStatus() {
      return Object.assign({}, this._status);
    }

    /** Connect to the backend semantic action WebSocket stream. */
    connect() {
      this._closedByUser = false;
      if (this.enableKeyboardFallback && !this._keyboardAttached && typeof window !== "undefined") {
        window.addEventListener("keydown", this._boundKeyDown);
        this._keyboardAttached = true;
      }
      this._attachStateListeners();
      this._openSocket();
      return this;
    }

    /** Disconnect WebSocket and detach keyboard fallback listeners. */
    disconnect() {
      this._closedByUser = true;
      this._clearTimers();
      this._detachStateListeners();
      if (this._ws) {
        this._reportClientState({ active: false, visible: false });
        try {
          this._ws.close();
        } catch (_) {
          // ignore
        }
        this._ws = null;
      }
      if (this._keyboardAttached && typeof window !== "undefined") {
        window.removeEventListener("keydown", this._boundKeyDown);
        this._keyboardAttached = false;
      }
      this._setStatus({ connected: false });
    }

    _attachStateListeners() {
      if (this._stateListenersAttached || typeof window === "undefined") return;
      if (typeof window.addEventListener === "function") {
        window.addEventListener("focus", this._boundReportState);
        window.addEventListener("blur", this._boundReportState);
        window.addEventListener("pagehide", this._boundPageHide);
      }
      if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
        document.addEventListener("visibilitychange", this._boundReportState);
      }
      this._stateListenersAttached = true;
    }

    _detachStateListeners() {
      if (!this._stateListenersAttached || typeof window === "undefined") return;
      if (typeof window.removeEventListener === "function") {
        window.removeEventListener("focus", this._boundReportState);
        window.removeEventListener("blur", this._boundReportState);
        window.removeEventListener("pagehide", this._boundPageHide);
      }
      if (typeof document !== "undefined" && typeof document.removeEventListener === "function") {
        document.removeEventListener("visibilitychange", this._boundReportState);
      }
      this._stateListenersAttached = false;
    }

    _reportClientState(overrides) {
      if (!this._ws || this._ws.readyState !== 1) return;
      let visible = true;
      let active = true;
      if (overrides && typeof overrides === "object") {
        visible = Boolean(overrides.visible);
        active = Boolean(overrides.active) && visible;
      } else if (typeof document !== "undefined") {
        visible = document.visibilityState !== "hidden";
        const focused = typeof document.hasFocus === "function" ? document.hasFocus() : true;
        active = visible && focused;
      }
      const page =
        typeof window !== "undefined" && window.location
          ? String(window.location.pathname || "")
          : "";
      try {
        this._ws.send(
          JSON.stringify({
            action: "client_state",
            active,
            visible,
            page,
          })
        );
      } catch (_) {
        // ignore
      }
    }

    /** Manually emit a semantic action (used by keyboard fallback, UI buttons, or tests). */
    emitAction(action, params = {}, meta = {}) {
      const now = Date.now();
      const throttleKey = `${action}:${JSON.stringify(params || {})}`;
      const isContinuous = action === "zoom" || action === "adjust" || action === "fine_tune";
      const minGap = meta.bypassThrottle ? 0 : isContinuous ? 90 : this.minIntervalMs;
      const prevTs = this._lastActionTs.get(throttleKey) || 0;
      if (minGap > 0 && now - prevTs < minGap) {
        return false;
      }
      this._lastActionTs.set(throttleKey, now);

      const sourceGesture = meta.source_gesture || meta.sourceGesture || "ui_button";
      const payload = Object.assign({}, params, {
        action,
        params: Object.assign({}, params),
        source_gesture: sourceGesture,
        source_gesture_zh:
          meta.source_gesture_zh || GESTURE_ZH[sourceGesture] || sourceGesture,
        hand: meta.hand || "System",
        confidence: typeof meta.confidence === "number" ? meta.confidence : 1.0,
        timestamp: meta.timestamp || now / 1000,
      });

      this._dispatch(action, payload);
      this._dispatch("action", payload);
      return true;
    }

    /** Fetch backend semantic action schema via REST API (GET /api/actions). */
    async fetchSchema() {
      const res = await fetch(`${this.apiBase}/api/actions`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    }

    /** Trigger a semantic action through the backend REST API (POST /api/actions/trigger). */
    async triggerRemote(action, params = {}) {
      const res = await fetch(`${this.apiBase}/api/actions/trigger`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, params }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    }

    _openSocket() {
      this._clearTimers();
      if (this._ws) {
        try {
          this._ws.close();
        } catch (_) {
          // ignore
        }
        this._ws = null;
      }

      let ws;
      try {
        ws = new WebSocket(this.wsUrl);
      } catch (err) {
        this._setStatus({ connected: false, lastError: String(err) });
        this._scheduleReconnect();
        return;
      }

      this._ws = ws;

      ws.onopen = () => {
        this._reconnectAttempts = 0;
        this._setStatus({ connected: true, lastError: null });
        this._reportClientState();
        this._pingTimer = setInterval(() => {
          if (this._ws && this._ws.readyState === WebSocket.OPEN) {
            try {
              this._ws.send(JSON.stringify({ action: "ping" }));
              this._reportClientState();
            } catch (_) {
              // ignore
            }
          }
        }, 20000);
      };

      ws.onmessage = (ev) => {
        let msg;
        try {
          msg = JSON.parse(ev.data);
        } catch (_) {
          return;
        }
        this._dispatch("raw", msg);

        if (msg.event === "connected") {
          this._setStatus({
            connected: true,
            labels: Array.isArray(msg.labels) ? msg.labels : [],
            controlEnabled: msg.config ? Boolean(msg.config.enabled) : true,
          });
          return;
        }

        if (msg.event === "profile_changed" && msg.control) {
          this._setStatus({ controlEnabled: Boolean(msg.control.enabled) });
          return;
        }

        if (msg.event === "config_updated" && msg.config) {
          this._setStatus({ controlEnabled: Boolean(msg.config.enabled) });
          return;
        }

        if (msg.event === "action_triggered" && msg.action) {
          const override = msg.source_gesture ? this.gestureOverrides[msg.source_gesture] : null;
          const finalAction = override ? override.action : msg.action;
          const finalParams = override ? override.params || {} : msg.params || {};
          this.emitAction(finalAction, finalParams, {
            source_gesture: msg.source_gesture,
            source_gesture_zh: msg.source_gesture_zh,
            hand: msg.hand,
            confidence: msg.confidence,
            timestamp: msg.timestamp,
          });
          return;
        }

        // Backwards compatibility if connected directly to /ws/events
        if (msg.event === "gesture_triggered" && msg.gesture) {
          const mapped =
            this.gestureOverrides[msg.gesture] || DEFAULT_GESTURE_MAP[msg.gesture];
          if (mapped) {
            this.emitAction(mapped.action, mapped.params || {}, {
              source_gesture: msg.gesture,
              hand: msg.hand,
              confidence: msg.confidence,
              timestamp: msg.timestamp,
            });
          }
        }
      };

      ws.onerror = () => {
        this._setStatus({ lastError: "WebSocket 连接异常" });
      };

      ws.onclose = () => {
        this._clearTimers();
        this._setStatus({ connected: false });
        if (!this._closedByUser && this.autoReconnect) {
          this._scheduleReconnect();
        }
      };
    }

    _scheduleReconnect() {
      if (this._reconnectTimer) return;
      const delay = Math.min(
        this.reconnectMaxMs,
        this.reconnectBaseMs * Math.pow(1.4, this._reconnectAttempts)
      );
      this._reconnectAttempts += 1;
      this._reconnectTimer = setTimeout(() => {
        this._reconnectTimer = null;
        if (!this._closedByUser) this._openSocket();
      }, delay);
    }

    _clearTimers() {
      if (this._reconnectTimer) {
        clearTimeout(this._reconnectTimer);
        this._reconnectTimer = null;
      }
      if (this._pingTimer) {
        clearInterval(this._pingTimer);
        this._pingTimer = null;
      }
    }

    _setStatus(partial) {
      this._status = Object.assign({}, this._status, partial);
      this._dispatch("status", this.getStatus());
    }

    _dispatch(eventName, payload) {
      const set = this._listeners.get(eventName);
      if (!set || set.size === 0) return;
      for (const fn of Array.from(set)) {
        try {
          fn(payload);
        } catch (err) {
          console.error(`[GestureControlClient] handler error for "${eventName}":`, err);
        }
      }
    }

    _hasListener(eventName) {
      const set = this._listeners.get(eventName);
      return !!set && set.size > 0;
    }

    _onKeyDown(ev) {
      if (ev.target && /INPUT|TEXTAREA|SELECT/.test(ev.target.tagName)) return;
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;

      const key = ev.key;
      const meta = { source_gesture: "keyboard", hand: "Keyboard", bypassThrottle: true };
      if (key === "ArrowRight") {
        ev.preventDefault();
        this.emitAction("navigate", { dir: 1 }, meta);
      } else if (key === "ArrowLeft") {
        ev.preventDefault();
        this.emitAction("navigate", { dir: -1 }, meta);
      } else if (key === "ArrowUp") {
        ev.preventDefault();
        this.emitAction("adjust", { delta: 1 }, meta);
      } else if (key === "ArrowDown") {
        ev.preventDefault();
        this.emitAction("adjust", { delta: -1 }, meta);
      } else if (key === "=" || key === "+") {
        ev.preventDefault();
        this.emitAction("zoom", { delta: 1 }, meta);
      } else if (key === "-" || key === "_") {
        ev.preventDefault();
        this.emitAction("zoom", { delta: -1 }, meta);
      } else if (key === "]") {
        ev.preventDefault();
        this.emitAction("fine_tune", { delta: 1 }, meta);
      } else if (key === "[") {
        ev.preventDefault();
        this.emitAction("fine_tune", { delta: -1 }, meta);
      } else if (key === " " || ev.code === "Space") {
        ev.preventDefault();
        this.emitAction("toggle_play", { state: "toggle" }, meta);
      } else if (key === "i" || key === "I") {
        ev.preventDefault();
        this.emitAction("toggle_info", {}, meta);
      } else if (key === "Enter") {
        ev.preventDefault();
        this.emitAction("confirm", {}, meta);
      } else if (key === "v" || key === "V") {
        // Only swallow V/H when the page actually handles these actions. The SDK is
        // loaded by every lab page, but toggle_view / toggle_hand_direct are
        // microscope-specific; intercepting unconditionally would eat the key on
        // every other page (including uploaded third-party cases).
        if (!this._hasListener("toggle_view")) return;
        ev.preventDefault();
        this.emitAction("toggle_view", {}, meta);
      } else if (key === "h" || key === "H") {
        if (!this._hasListener("toggle_hand_direct")) return;
        ev.preventDefault();
        this.emitAction("toggle_hand_direct", {}, meta);
      } else if (key === "r" || key === "R") {
        ev.preventDefault();
        this.emitAction("reset", {}, meta);
      }
    }
  }

  /**
   * PointerStreamClient — continuous mid-air pointer / pinch stream (`/ws/pointer`)
   *
   * Discrete gesture events tell you *what* happened; this stream tells you *where* the
   * hand is, every camera frame, already smoothed server-side by a 1€ filter, with a
   * hysteresis-latched `pinching` flag for grab / release.
   *
   * Usage (laser pointer / 3D rotation / air drag):
   *   const ptr = new PointerStreamClient();
   *   ptr.on("move", ({x, y}) => { cursor.style.left = `${x * innerWidth}px`; });
   *   ptr.on("pinchstart", () => model.startRotate());
   *   ptr.on("drag", ({dx, dy}) => model.rotate(dx * 180, dy * 180));
   *   ptr.connect();
   *   // Feed the same landmark frames you send to /ws/predict:
   *   ptr.sendHands({ Right: landmarks }, { gesture: label });
   *
   * `ptr.enableLaserOverlay()` gives you a ready-made air-laser dot for slide talks.
   */
  class PointerStreamClient {
    constructor(options = {}) {
      const defaults = resolveDefaultUrls();
      this.wsUrl =
        options.wsUrl ||
        (defaults.wsUrl || "").replace("/ws/actions", "/ws/pointer") ||
        "ws://127.0.0.1:8000/ws/pointer";
      this.hand = options.hand || "Any";
      this.autoReconnect = options.autoReconnect !== false;
      this.reconnectBaseMs = options.reconnectBaseMs || 1200;
      this.reconnectMaxMs = options.reconnectMaxMs || 6000;
      this.suppressOnTwoHands = options.suppressOnTwoHands !== false;
      this.twoHandCooldownMs =
        typeof options.twoHandCooldownMs === "number" ? options.twoHandCooldownMs : 600;
      this._listeners = new Map();
      this._ws = null;
      this._reconnectTimer = null;
      this._attempts = 0;
      this._closedByUser = false;
      this._positions = new Map();
      this._grab = null;
      this._twoHandHoldoffUntil = 0;
      this._status = { connected: false, url: this.wsUrl, lastError: null, frames: 0 };
    }

    on(eventName, handler) {
      if (typeof handler !== "function") return () => {};
      if (!this._listeners.has(eventName)) this._listeners.set(eventName, new Set());
      this._listeners.get(eventName).add(handler);
      return () => this.off(eventName, handler);
    }

    off(eventName, handler) {
      const set = this._listeners.get(eventName);
      if (set) set.delete(handler);
    }

    getStatus() {
      return Object.assign({}, this._status);
    }

    connect() {
      if (this._ws && this._ws.readyState < 2) return this;
      this._closedByUser = false;
      this._open();
      return this;
    }

    disconnect() {
      this._closedByUser = true;
      this._releaseAll();
      this._clearTimer();
      if (this._ws) {
        try {
          this._ws.close();
        } catch (_) {
          /* ignore */
        }
        this._ws = null;
      }
      this._setStatus({ connected: false });
    }

    /**
     * Push one camera frame. `hands` uses the same shape as /ws/predict:
     * `{ Left: [[x,y,z] x21], Right: [...] }`. `t` is the capture time (epoch ms)
     * so the server can measure browser→server latency.
     */
    sendHands(hands, meta = {}) {
      if (!this._ws || this._ws.readyState !== WebSocket.OPEN) return false;
      const payload = {
        hands: hands || {},
        t: meta.t || Date.now(),
        gesture: meta.gesture || "",
      };
      try {
        this._ws.send(JSON.stringify(payload));
        return true;
      } catch (_) {
        return false;
      }
    }

    reset(hand) {
      if (this._ws && this._ws.readyState === WebSocket.OPEN) {
        try {
          this._ws.send(JSON.stringify({ action: "reset", hand: hand || null }));
        } catch (_) {
          /* ignore */
        }
      }
    }

    /** Ready-made translucent always-on-top laser dot bound to the pointer stream. */
    enableLaserOverlay(opts = {}) {
      const color = opts.color || "#ff3b30";
      const core = opts.size || 14;
      const doc = document;
      const dot = doc.createElement("div");
      dot.style.cssText = [
        "position:fixed",
        "left:0",
        "top:0",
        "width:" + core + "px",
        "height:" + core + "px",
        "margin-left:" + -core / 2 + "px",
        "margin-top:" + -core / 2 + "px",
        "border-radius:50%",
        "pointer-events:none",
        "z-index:2147483000",
        "opacity:0",
        "transition:opacity .12s linear, box-shadow .12s linear",
        "background:radial-gradient(circle at 35% 35%, #fff 0%, " + color + " 55%, rgba(255,59,48,0) 72%)",
        "box-shadow:0 0 12px " + color,
        "will-change:transform",
      ].join(";");
      const ring = doc.createElement("div");
      ring.style.cssText = [
        "position:fixed",
        "left:0",
        "top:0",
        "width:" + core * 2.2 + "px",
        "height:" + core * 2.2 + "px",
        "margin-left:" + -core * 1.1 + "px",
        "margin-top:" + -core * 1.1 + "px",
        "border-radius:50%",
        "border:2px solid " + color,
        "pointer-events:none",
        "z-index:2147482999",
        "opacity:0",
        "transition:opacity .12s linear, transform .08s linear",
        "will-change:transform",
      ].join(";");
      doc.body.appendChild(ring);
      doc.body.appendChild(dot);

      let lastMove = 0;
      let lastPointer = null;
      const hide = () => {
        dot.style.opacity = "0";
        ring.style.opacity = "0";
      };
      const unsub = this.on("frame", (f) => {
        if (this.hand !== "Any" && f.hand !== this.hand) return;
        lastPointer = f.pointerId;
        const rx = typeof f.xa === "number" ? f.xa : f.x;
        const ry = typeof f.ya === "number" ? f.ya : f.y;
        const px = (opts.mirror === false ? rx : 1 - rx) * window.innerWidth;
        const py = ry * window.innerHeight;
        dot.style.transform = "translate(" + px + "px," + py + "px)";
        ring.style.transform =
          "translate(" + px + "px," + py + "px) scale(" + (0.8 + f.strength * 0.5) + ")";
        dot.style.opacity = "1";
        ring.style.opacity = f.pinching ? "0.95" : "0.35";
        lastMove = performance.now();
      });
      const unsubLost = this.on("lost", (f) => { if (f.pointerId === lastPointer) hide(); });
      const timer = setInterval(() => {
        if (performance.now() - lastMove > 400) hide();
      }, 200);
      return {
        element: dot,
        destroy: () => {
          clearInterval(timer);
          unsub();
          unsubLost();
          dot.remove();
          ring.remove();
        },
      };
    }

    _releaseAll() {
      for (const [pointerId, frame] of this._positions) {
        this._updatePointer({ type: "pointer_lost", hand: frame.hand, pointerId });
      }
    }

    _updatePointer(frame, opts = {}) {
      const id = frame.pointerId;
      const prev = this._positions.get(id);
      if (frame.type === "pointer_lost") {
        this._positions.delete(id);
        if (this._grab === id) {
          this._grab = null;
          this._dispatch("pinchend", frame);
        }
        if (prev) this._dispatch("lost", frame);
        return;
      }
      this._positions.set(id, frame);
      this._dispatch("frame", frame);
      this._setStatus({ frames: this._status.frames + 1 });
      const curX = typeof frame.xa === "number" ? frame.xa : frame.x;
      const curY = typeof frame.ya === "number" ? frame.ya : frame.y;
      const prevX = prev ? (typeof prev.xa === "number" ? prev.xa : prev.x) : curX;
      const prevY = prev ? (typeof prev.ya === "number" ? prev.ya : prev.y) : curY;
      const dx = prev ? curX - prevX : 0;
      const dy = prev ? curY - prevY : 0;
      this._dispatch("move", { ...frame, dx, dy });

      const twoHandsNow = Boolean(opts.twoHandsActive) || this._positions.size >= 2;
      if (this.suppressOnTwoHands && twoHandsNow) {
        this._twoHandHoldoffUntil = Date.now() + this.twoHandCooldownMs;
        if (this._grab !== null) {
          this._grab = null;
          this._dispatch("pinchend", { ...frame, reason: "two_hand_suppressed" });
        }
        return;
      }
      if (this.suppressOnTwoHands && Date.now() < this._twoHandHoldoffUntil) {
        if (this._grab !== null) {
          this._grab = null;
          this._dispatch("pinchend", { ...frame, reason: "two_hand_holdoff" });
        }
        return;
      }

      // Only the hand that started a grab can drag or release it. A second
      // hand must start a new pinch after release to take ownership.
      if (this._grab === null && frame.pinching && !(prev && prev.pinching)) {
        this._grab = id;
        this._dispatch("pinchstart", frame);
      } else if (this._grab === id) {
        if (!frame.pinching) {
          this._grab = null;
          this._dispatch("pinchend", frame);
        } else if (dx !== 0 || dy !== 0) {
          this._dispatch("drag", { ...frame, dx, dy });
        }
      }
    }

    _open() {
      this._clearTimer();
      let ws;
      try {
        ws = new WebSocket(this.wsUrl);
      } catch (err) {
        this._setStatus({ connected: false, lastError: String(err) });
        this._reconnect();
        return;
      }
      this._ws = ws;

      ws.onopen = () => {
        if (this._ws !== ws) return;
        this._attempts = 0;
        // 订阅者注册：服务端只把帧 fan-out 给发过 subscribe 的连接
        try {
          ws.send(JSON.stringify({ action: "subscribe" }));
        } catch (_) {}
        this._setStatus({ connected: true, lastError: null });
      };

      ws.onmessage = (ev) => {
        if (this._ws !== ws) return;
        let msg;
        try {
          msg = JSON.parse(ev.data);
        } catch (_) {
          return;
        }
        if (msg.type !== "pointer_batch") return;
        const frames = Array.isArray(msg.frames) ? msg.frames : [];
        const activeBatchHands = frames.filter((f) => f && f.type !== "pointer_lost").length;
        const twoHandsInBatch = activeBatchHands >= 2;
        for (const frame of frames) {
          if (this.hand !== "Any" && frame.hand !== this.hand) continue;
          const pointerId = (msg.source || "default") + ":" + frame.hand;
          this._updatePointer({ ...frame, pointerId }, { twoHandsActive: twoHandsInBatch });
        }
      };

      ws.onerror = () => this._setStatus({ lastError: "指针流连接异常" });
      ws.onclose = () => {
        if (this._ws !== ws) return;
        this._clearTimer();
        this._setStatus({ connected: false });
        this._releaseAll();
        if (!this._closedByUser && this.autoReconnect) this._reconnect();
      };
    }

    _reconnect() {
      if (this._reconnectTimer) return;
      const delay = Math.min(
        this.reconnectMaxMs,
        this.reconnectBaseMs * Math.pow(1.4, this._attempts)
      );
      this._attempts += 1;
      this._reconnectTimer = setTimeout(() => {
        this._reconnectTimer = null;
        if (!this._closedByUser) this._open();
      }, delay);
    }

    _clearTimer() {
      if (this._reconnectTimer) {
        clearTimeout(this._reconnectTimer);
        this._reconnectTimer = null;
      }
    }

    _setStatus(partial) {
      this._status = Object.assign({}, this._status, partial);
      this._dispatch("status", this.getStatus());
    }

    _dispatch(name, payload) {
      const set = this._listeners.get(name);
      if (!set || set.size === 0) return;
      for (const fn of Array.from(set)) {
        try {
          fn(payload);
        } catch (err) {
          console.error('[PointerStreamClient] handler error for "' + name + '":', err);
        }
      }
    }
  }

  GestureControlClient.DEFAULT_GESTURE_MAP = DEFAULT_GESTURE_MAP;
  GestureControlClient.GESTURE_ZH = GESTURE_ZH;
  global.GestureControlClient = GestureControlClient;
  global.PointerStreamClient = PointerStreamClient;
})(typeof window !== "undefined" ? window : globalThis);
