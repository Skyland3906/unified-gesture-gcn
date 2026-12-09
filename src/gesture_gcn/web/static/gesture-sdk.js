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
    dynamic_push: { action: "fine_tune", params: { delta: 1 } },
    dynamic_pull: { action: "fine_tune", params: { delta: -1 } },
    static_fist: { action: "toggle_play", params: { state: "pause" } },
    static_open_palm: { action: "toggle_play", params: { state: "play" } },
    dynamic_grab_close: { action: "toggle_play", params: { state: "toggle" } },
    static_peace: { action: "toggle_info", params: {} },
    static_ok_pinch: { action: "confirm", params: {} },
    combo_two_hand_fist_palm: { action: "reset", params: {} },
  };

  const GESTURE_ZH = {
    static_open_palm: "张开手掌",
    static_fist: "握拳",
    static_ok_pinch: "OK 捏合",
    static_peace: "剪刀手",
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
      this._openSocket();
      return this;
    }

    /** Disconnect WebSocket and detach keyboard fallback listeners. */
    disconnect() {
      this._closedByUser = true;
      this._clearTimers();
      if (this._ws) {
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
        this._pingTimer = setInterval(() => {
          if (this._ws && this._ws.readyState === WebSocket.OPEN) {
            try {
              this._ws.send(JSON.stringify({ action: "ping" }));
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
      } else if (key === "r" || key === "R") {
        ev.preventDefault();
        this.emitAction("reset", {}, meta);
      }
    }
  }

  GestureControlClient.DEFAULT_GESTURE_MAP = DEFAULT_GESTURE_MAP;
  GestureControlClient.GESTURE_ZH = GESTURE_ZH;
  global.GestureControlClient = GestureControlClient;
})(typeof window !== "undefined" ? window : globalThis);
