---
name: science-teaching-case
description: >-
  Guides the design, implementation, and visual verification of polished,
  offline-ready, gesture-controlled interactive science teaching cases
  (HTML5 Canvas 2D physics or Three.js 3D) compatible with the Unified Gesture
  GCN semantic action SDK (/ws/actions) and the upcoming Teacher Case Platform.
  Use this skill whenever the user or a teacher asks to create, design,
  refine, or package a new interactive science teaching model or classroom
  experiment (such as circuits, levers, optics, solar system, states of matter,
  weather, or biology).
---

# Interactive Science Teaching Case Generator

Use this workflow to turn any science lesson topic into a classroom-ready,
gesture-controlled interactive teaching model that matches the quality bar of
the flagship cases in `unified-gesture-gcn/src/gesture_gcn/web/static/science_lab.html`
and conforms to the standardized Teacher Platform contract.

## Step 1: Break Down the Lesson & Core Visual Phenomena

Before writing code, define the pedagogical blueprint for the requested topic:

1. **Target Grade & Core Concepts**: Identify 1–2 visualizable principles from
   the curriculum (e.g., *series vs. parallel brightness*, *lever effort arm vs.
   load arm*, *angle of incidence = angle of reflection*).
2. **3–5 Teaching Presets**: Concrete states a teacher can jump to with
   `navigate` (left/right swipe) or preset pills (e.g., `串联电路`, `并联电路`,
   `短路演示`, `绝缘体测试`).
3. **1–2 Live Scientific Data Insets**: Small corner HUD visualizations that
   connect the model to real-world measurements or curves (e.g., real-time
   `温度—时间曲线`, `操场立竿见影`, `电流表/电压表指针`, `力臂与力矩天平`).
4. **2 Classroom Gesture Challenges (`🎯 课堂闯关`)**: Actionable missions the
   teacher or student completes using gestures, with automatic completion checks
   and confetti + audio celebration.

## Step 2: Select Rendering Engine (100% Offline-Ready)

All cases **must work 100% offline** with zero external CDN requests, external
image files, or external audio files:

- **3D Spatial / Astronomical / Structural Models** (e.g., Solar System, Earth
  layers, Molecular 3D geometry, Optical prisms):
  - Use the locally bundled Three.js at `/static/vendor/three.min.js`.
  - Generate all surface textures procedurally via offscreen `<canvas>`
    (`THREE.CanvasTexture`) and layer a transparent 2D HUD `<canvas>` on top for
    crisp Chinese labels and inset charts.
  - Support mouse drag orbit/tilt + double-click reset alongside gesture zoom.
- **2D Experimental / Physical / Particle Models** (e.g., States of Matter,
  Circuits, Levers & Pulleys, Optics ray tracing):
  - Use high-DPI HTML5 2D Canvas (`devicePixelRatio` capped at 2).
  - Use real physical formulas and collision/thermostat dynamics rather than
    static canned animations.

## Step 3: Implement the Standardized Case Contract & 7 Semantic Gestures

Read [case-plugin-spec.md](./references/case-plugin-spec.md) for the full
`ScienceCase v1.0` manifest and plugin interface, and start from
[case-template.html](./examples/case-template.html) when building a standalone
case page.

Every case **must** connect to `/static/gesture-sdk.js` (`GestureControlClient`)
and map all **7 semantic actions** cleanly:

| Semantic Action | Default Gesture | Required Classroom Behavior |
| :--- | :--- | :--- |
| `navigate` (`dir: ±1`) | 左右划 | Cycle teaching presets / objects |
| `adjust` (`delta: ±1`) | 上下划 | Continuously adjust the primary physical parameter (temp, voltage, speed, angle, fulcrum) |
| `zoom` (`delta: ±1`) | 双手拉开 / 合拢 | Zoom into detail / microscopic view / close-up |
| `toggle_play` | 握拳 / 张掌 | Freeze (`pause`) or resume (`play` / `toggle`) simulation |
| `toggle_info` | 剪刀手 | Toggle scientific annotations & right knowledge card |
| `confirm` | OK 捏合 | Toggle mode / trigger key experiment switch / switch sub-lab |
| `reset` | 双手握拳→张掌 | One-click reset to initial classroom state |

Always keep full **keyboard + mouse/click fallback** active so teachers can
demonstrate even without a camera connected.

## Step 4: Polish & Anti-Pitfall Checklist

Enforce these quality standards learned from flagship case testing:

1. **Zero Layout Overlap**:
   - Stack the `🎯 课堂闯关` banner cleanly inside `.hud-left` directly below
     `.preset-strip` (never `position: absolute; left: 50%` over the top HUD).
   - Keep bottom-left inset charts inside `x: 18..420, y: h-145..h-14` and shift
     the main visual center slightly downward when Challenge Mode is active.
2. **Fluid, Non-Jamming Physics**:
   - For particle/molecule simulations, never apply heavy per-frame velocity
     damping that freezes particles; use a temperature/energy-driven target
     speed regulator (thermostat) and verify `minDist` leaves free packing room.
3. **Zero-Asset Procedural Audio (`SoundFX`)**:
   - Synthesize subtle feedback chimes (switch, zoom, adjust, challenge success)
     with browser `AudioContext`, with a top-bar mute toggle.
4. **Classroom Projection Mode (`📺 投影`, shortcut `F`)**:
   - Hide top bar and bottom dock, enlarge HUD typography, and display a subtle
     floating exit pill.
5. **Platform Metadata Export**:
   - Declare `window.SCIENCE_CASE_MANIFEST` (matching
     [case-plugin-spec.md](./references/case-plugin-spec.md)) so the upcoming
     Teacher Upload Platform can automatically index the case title, grade,
     tags, gesture bindings, and preview metadata.

## Step 5: Verify Visually Before Finishing

1. Serve the `web/` directory (so `/static/vendor/three.min.js` and
   `/static/gesture-sdk.js` resolve identically to FastAPI):
   ```bash
   python3 -m http.server 8766 --bind 127.0.0.1 --directory unified-gesture-gcn/src/gesture_gcn/web
   ```
2. Open the case in the browser at `1280x800` and verify:
   - Zero JS console errors and zero 404 asset requests (ignore `/ws/actions`
     WebSocket refused when running without the FastAPI backend).
   - All presets, continuous parameter adjustments, zoom transitions, inset
     charts, Challenge Mode, and Projection Mode (`F`) render cleanly with zero
     text/element overlap.
