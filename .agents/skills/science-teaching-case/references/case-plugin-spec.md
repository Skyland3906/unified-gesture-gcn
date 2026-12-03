# Standardized Teaching Case Plugin Protocol (`ScienceCase v1.0`)

This specification defines the contract shared between:
1. **AI-generated teaching cases** (produced via the `science-teaching-case` skill)
2. **The Unified Gesture Science Lab Shell** (`/science`)
3. **The Teacher Upload & Sharing Platform** (future web portal where teachers generate, upload, preview, and share interactive science models)

---

## 1. Case Metadata Manifest (`window.SCIENCE_CASE_MANIFEST`)

Every standalone HTML teaching case (or `.js` plugin bundle) **must** expose a
JSON-serializable manifest object so the platform can index, categorize, search,
and validate uploaded cases automatically without executing arbitrary setup code.

```js
window.SCIENCE_CASE_MANIFEST = {
  schemaVersion: "1.0",
  id: "simple-circuit",                 // lowercase kebab-case unique slug
  title: "简单电路与串并联",             // Display title
  emoji: "⚡",                          // Icon badge
  grade: "小学四年级",                   // Target grade level
  subject: "物质科学 · 电学",            // Curriculum domain
  engine: "canvas2d",                   // "canvas2d" | "threejs"
  author: "AI + 科学教师",               // Creator attribution
  version: "1.0.0",
  offlineReady: true,                   // Must be true (no external CDN/images/audio)
  tags: ["串联", "并联", "电路", "导体"],
  summary: "隔空控制开关通断与电池电压，直观观察串联与并联灯泡亮度及电子流动。",
  gestures: {
    navigate: "切换串联 / 并联 / 导体测试",
    adjust: "调节电源电压（1.5V ~ 6V）",
    zoom: "放大观察导线内部电子流动",
    toggle_play: "定格 / 继续电子运动",
    toggle_info: "开关电路符号与原理卡片",
    confirm: "闭合 / 断开主开关",
    reset: "一键复位默认串联电路"
  },
  presets: [
    { id: "series", label: "🔗 串联电路" },
    { id: "parallel", label: "🔀 并联电路" }
  ],
  challenges: [
    { id: "ch1", title: "点亮并联双灯并对比亮度" },
    { id: "ch2", title: "调高电压观察电子流速变化" }
  ]
};
```

---

## 2. Plugin Interface (For Multi-Case Platform Shell Hosting)

When the Teacher Platform hosts multiple uploaded cases inside one unified Shell
(providing shared Top Bar, Gesture API connection, `SoundFX`, Knowledge Card,
Challenge Engine, and Projection Mode), a case module implements:

```js
export default {
  manifest: { /* ScienceCase v1.0 manifest above */ },

  /**
   * Called once when the teacher selects this case.
   * @param {Object} host - Platform services provided by the Shell:
   *   host.container   - DOM element for 3D WebGL or 2D Canvas
   *   host.hudCanvas   - Optional 2D overlay canvas for crisp Chinese labels & insets
   *   host.sound       - Shared procedural SoundFX instance
   *   host.showToast   - (sourceText, message) => void
   *   host.spawnConfetti - (x, y, count) => void
   *   host.syncUI      - (uiSnapshot) => void
   */
  mount(host) {},

  /** Clean up WebGL renderer / listeners when switching away. */
  unmount() {},

  /** Called on window resize or Projection Mode toggle. */
  resize(width, height, dpr) {},

  /** Fixed/capped dt physics & animation update (skipped when paused). */
  update(dt, paused) {},

  /** Draw one frame. */
  render(dt) {},

  /**
   * Handle any of the 7 standard semantic gesture actions:
   *   "navigate" | "adjust" | "zoom" | "toggle_play" | "toggle_info" | "confirm" | "reset"
   */
  onAction(action, params, meta) {},

  /** Return current knowledge card + HUD + preset snapshot for the Shell. */
  getUISnapshot() {
    return {
      hudMain: "",
      hudSub: "",
      activePresetIndex: 0,
      infoCard: {
        tag: "",
        title: "",
        desc: "",
        metrics: [["指标", "数值"]],
        quiz: ""
      }
    };
  },

  /** Return true when challengeIndex is satisfied by current simulation state. */
  checkChallenge(challengeIndex) {
    return false;
  }
};
```

---

## 3. Upload & Validation Rules (Teacher Platform Security & Quality Gate)

When a teacher uploads a generated `.html` or `.js` case to the platform, the
platform validator checks:

1. **Manifest Presence**: Valid `schemaVersion: "1.0"`, `id`, `title`, `engine`,
   and `gestures` map.
2. **Offline Self-Containment**: No external `http://` or `https://` script,
   stylesheet, font, or image links — only `/static/gesture-sdk.js` and
   `/static/vendor/three.min.js`.
3. **Gesture Contract**: Subscribes to `GestureControlClient` and handles all 7
   semantic actions gracefully with keyboard/mouse fallback.
4. **Sandbox Compatibility**: Runs inside an isolated iframe or module container
   without mutating parent window storage or making unauthorized network calls.
