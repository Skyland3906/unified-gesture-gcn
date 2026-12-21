const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const STATIC_DIR = path.resolve(__dirname, "../src/gesture_gcn/web/static");
const StudioLabels = require(path.join(STATIC_DIR, "studio-labels.js"));
const StudioROI = require(path.join(STATIC_DIR, "studio-roi.js"));

test("all modular Studio JS files parse cleanly and index.html stays slim & linked", () => {
  const modules = [
    "studio-labels.js",
    "studio-ws.js",
    "studio-roi.js",
    "studio-camera.js",
    "studio-train.js",
    "studio-custom.js",
  ];
  const indexHtml = fs.readFileSync(path.join(STATIC_DIR, "index.html"), "utf8");
  const lineCount = indexHtml.split("\n").length;
  assert.ok(lineCount < 900, `index.html should stay modular (<900 lines), got ${lineCount}`);

  for (const mod of modules) {
    assert.ok(indexHtml.includes(`/static/${mod}`), `index.html missing <script src="/static/${mod}">`);
    const code = fs.readFileSync(path.join(STATIC_DIR, mod), "utf8");
    new vm.Script(code, { filename: mod });
  }
});

test("studio-labels translates built-in & custom labels, devices, and clip quality", () => {
  assert.equal(StudioLabels.zhLabel("static_peace"), "剪刀手");
  assert.equal(StudioLabels.zhLabel("custom_abc", { custom_abc: { name: "点赞" } }), "点赞");
  assert.equal(StudioLabels.zhLabel("dynamic_wave_hello"), "wave hello");
  assert.equal(StudioLabels.toInternalLabel("向右划"), "dynamic_swipe_right");
  assert.equal(StudioLabels.toInternalLabel("自定义手势"), "自定义手势");
  assert.equal(StudioLabels.zhDevice("mps"), "苹果芯片加速");
  assert.equal(StudioLabels.zhDevice("cuda:0"), "显卡加速");
  assert.equal(StudioLabels.zhDevice("cpu"), "处理器");
  assert.equal(StudioLabels.zhSkeleton("mediapipe_21"), "21 点手部骨架");
  assert.equal(StudioLabels.isDynamicBuiltinLabel("dynamic_swipe_left"), true);
  assert.equal(StudioLabels.isDynamicBuiltinLabel("static_fist"), false);

  assert.equal(
    StudioLabels.formatPcActionLabel({ action: "hotkey", keys: ["cmd", "shift", "4"] }, []),
    "热键: cmd+shift+4"
  );
  assert.equal(
    StudioLabels.formatSemActionLabel(
      { action: "adjust", params: { delta: 1 } },
      [{ action: "adjust", params: { delta: 1 }, short_zh: "参数+" }]
    ),
    "参数+"
  );

  // Mirrored screen-right means x decreases from 0.7 -> 0.4
  const makeFrame = (x, y) => Array.from({ length: 21 }, (_, i) => [x, y + (i === 9 ? -0.1 : 0), 0]);
  const goodRight = StudioLabels.inspectRecordedClip("dynamic_swipe_right", [makeFrame(0.7, 0.5), makeFrame(0.4, 0.5)]);
  assert.ok(!goodRight.includes("⚠"), goodRight);
  const badRight = StudioLabels.inspectRecordedClip("dynamic_swipe_right", [makeFrame(0.4, 0.5), makeFrame(0.7, 0.5)]);
  assert.ok(badRight.includes("⚠"), badRight);
});

function makeSyntheticHand(cx, cy, palmLen = 0.14) {
  const lm = Array.from({ length: 21 }, () => ({ x: cx, y: cy, z: 0 }));
  lm[0] = { x: cx, y: cy + palmLen * 0.5, z: 0 };
  lm[5] = { x: cx - palmLen * 0.45, y: cy - palmLen * 0.35, z: 0 };
  lm[9] = { x: cx, y: cy - palmLen * 0.5, z: 0 };
  lm[13] = { x: cx + palmLen * 0.32, y: cy - palmLen * 0.42, z: 0 };
  lm[17] = { x: cx + palmLen * 0.55, y: cy - palmLen * 0.25, z: 0 };
  lm[8] = { x: cx - palmLen * 0.45, y: cy - palmLen * 1.1, z: 0 };
  lm[12] = { x: cx, y: cy - palmLen * 1.2, z: 0 };
  lm[16] = { x: cx + palmLen * 0.32, y: cy - palmLen * 1.1, z: 0 };
  lm[20] = { x: cx + palmLen * 0.55, y: cy - palmLen * 0.9, z: 0 };
  return lm;
}

test("studio-roi pure geometry, remapping, plausibility, and stable two-hand assignment", () => {
  const lm = makeSyntheticHand(0.5, 0.5, 0.14);
  const c = StudioROI.palmCenter(lm);
  assert.ok(Math.abs(c.cx - 0.5) < 1e-6);
  assert.ok(Math.abs(c.cy - 0.5) < 1e-6);

  const bb = StudioROI.handBoundingBox(lm);
  assert.ok(bb.maxX > bb.minX && bb.maxY > bb.minY);
  assert.ok(StudioROI.palmAspectRatio(lm, 1280, 720) > 0.05);

  const remapped = StudioROI.remapLandmarksToFullFrame(
    [{ x: 0.5, y: 0.25, z: -0.1 }],
    { x0: 0.2, y0: 0.4, w: 0.4, h: 0.2 }
  );
  assert.ok(Math.abs(remapped[0].x - 0.4) < 1e-6);
  assert.ok(Math.abs(remapped[0].y - 0.45) < 1e-6);
  assert.ok(Math.abs(remapped[0].z - (-0.04)) < 1e-6);

  assert.equal(StudioROI.isPlausibleHand(lm, 0.92, false, false, 640, 480), true);
  assert.equal(StudioROI.isPlausibleHand(lm, 0.30, false, false, 640, 480), false);

  // Two-hand assignment preserves identity by minimum total spatial displacement
  const track = {
    Left: { cx: 0.25, cy: 0.5, ts: 1000, createdAt: 100 },
    Right: { cx: 0.75, cy: 0.5, ts: 1000, createdAt: 100 },
  };
  const assigned = StudioROI.resolveHandAssignments(
    [
      { cx: 0.74, cy: 0.51, rawSide: "Left", score: 0.95 },
      { cx: 0.26, cy: 0.49, rawSide: "Left", score: 0.91 },
    ],
    1050,
    track
  );
  assert.equal(assigned[0].side, "Right");
  assert.equal(assigned[1].side, "Left");
});

test("studio modules wire cleanly in browser-like global scope (top-level class export)", () => {
  const noop = () => {};
  const makeEl = () => ({
    checked: false,
    disabled: false,
    value: "",
    textContent: "",
    innerHTML: "",
    options: [],
    style: {},
    classList: { add: noop, remove: noop, toggle: noop, contains: () => false },
    addEventListener: noop,
    removeEventListener: noop,
    appendChild: noop,
    getContext: () => ({
      save: noop, restore: noop, clearRect: noop, fillRect: noop, strokeRect: noop,
      beginPath: noop, moveTo: noop, lineTo: noop, stroke: noop, arc: noop, fill: noop,
      translate: noop, scale: noop, fillText: noop, measureText: () => ({ width: 10 }),
      setLineDash: noop, drawImage: noop, getImageData: () => ({ data: new Uint8ClampedArray(32 * 24 * 4) }),
    }),
  });

  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    setInterval: () => 0,
    clearInterval: noop,
    Math,
    Date,
    Object,
    Array,
    Number,
    String,
    Boolean,
    JSON,
    Promise,
    Error,
    Float32Array,
    Uint8ClampedArray,
    Map,
    Set,
    location: { protocol: "http:", host: "127.0.0.1:8000", search: "" },
    localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
    performance: { now: () => 1000 },
    navigator: { mediaDevices: { enumerateDevices: async () => [] } },
    fetch: async () => ({ ok: false, status: 503, json: async () => ({}) }),
    WebSocket: function MockWS() { this.readyState = 3; this.close = noop; },
    document: {
      hidden: false,
      visibilityState: "visible",
      activeElement: null,
      documentElement: makeEl(),
      getElementById: () => makeEl(),
      createElement: () => makeEl(),
      addEventListener: noop,
    },
    addEventListener: noop,
    removeEventListener: noop,
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.createContext(sandbox);

  // Load scripts in exact index.html order; top-level `class` does not auto-attach to `window`.
  const scripts = [
    "classroom.js",
    "studio-vision.js",
    "studio-labels.js",
    "studio-ws.js",
    "studio-roi.js",
    "studio-camera.js",
    "studio-train.js",
    "studio-custom.js",
  ];
  for (const file of scripts) {
    const code = fs.readFileSync(path.join(STATIC_DIR, file), "utf8");
    vm.runInContext(code, sandbox, { filename: file });
  }

  assert.equal(typeof sandbox.window.ClassroomGate, "function", "classroom.js must expose ClassroomGate on window");
  assert.equal(typeof sandbox.window.classroomBatch, "function", "classroom.js must expose classroomBatch on window");
  assert.equal(typeof sandbox.window.classroomToggle, "function", "classroom.js must expose classroomToggle on window");

  const dom = {
    video: makeEl(),
    canvas: makeEl(),
    ctx: makeEl().getContext("2d"),
    camStatus: makeEl(),
    videoStage: makeEl(),
    recHud: makeEl(),
    recBig: makeEl(),
    recSub: makeEl(),
    recPill: makeEl(),
    recPillText: makeEl(),
    recBarWrap: makeEl(),
    recBarFill: makeEl(),
    modelMeta: makeEl(),
    labelInput: makeEl(),
    presetChips: makeEl(),
    statusLog: makeEl(),
    btnStart: makeEl(),
    btnStop: makeEl(),
    btnReset: makeEl(),
    btnPip: makeEl(),
    btnOverlay: makeEl(),
    btnRecord: makeEl(),
    btnTrain: makeEl(),
    btnClearOne: makeEl(),
    btnClear: makeEl(),
    useShapeBranchEl: makeEl(),
    shapeBranchHintEl: makeEl(),
    trainProgressWrap: makeEl(),
    trainProgressText: makeEl(),
    trainProgressPct: makeEl(),
    trainProgressFill: makeEl(),
    cameraSelect: makeEl(),
    btnRefreshCams: makeEl(),
    controlEnabledEl: makeEl(),
    heroControlToggleEl: makeEl(),
    heroControlBarEl: makeEl(),
    heroControlPillEl: makeEl(),
    heroControlSubEl: makeEl(),
    stagePauseBadgeEl: makeEl(),
    requireLeftLockEl: makeEl(),
    controlStatusEl: makeEl(),
    classroomMode: makeEl(),
    swapHandsEl: makeEl(),
    hqModeEl: makeEl(),
    roiZoomEl: makeEl(),
    autoEnhanceEl: makeEl(),
    antiFaceEl: makeEl(),
    ovDisplayEls: {},
    handUI: {
      Left: { name: "左手", panel: makeEl(), label: makeEl(), conf: makeEl(), latency: makeEl(), mode: makeEl(), energy: makeEl(), probList: makeEl() },
      Right: { name: "右手", panel: makeEl(), label: makeEl(), conf: makeEl(), latency: makeEl(), mode: makeEl(), energy: makeEl(), probList: makeEl() },
    },
  };
  const state = {
    replayMode: false,
    replayFrame: null,
    video: dom.video,
    ws: null,
    stream: null,
    running: false,
    switchingCamera: false,
    isProcessing: false,
    activeSessionId: 0,
    handLandmarker: null,
    roiLandmarker: null,
    faceDetector: null,
    hands: null,
    handsReady: false,
    trackerEngineName: "",
    mpVisionFileset: null,
    mpHandLandmarkerClass: null,
    handLandmarkerNeedsRebuild: false,
    handLandmarkerRebuilding: false,
    lastVideoTs: 0,
    lastFaceTs: 0,
    roiTsCounter: 0,
    faceFrameCounter: 0,
    cachedFaceBoxes: [],
    cachedFaceTs: 0,
    processingFrameTs: null,
    consecutiveErrors: 0,
    recording: false,
    isRecordBusy: false,
    recordedFrames: [],
    recordedCounts: {},
    recordingSide: "右手",
    customGestures: [],
    customGestureMap: {},
    pcActionPresets: [],
    semanticActionPresets: [],
    handMissFrames: { Left: 0, Right: 0 },
    handTrack: { Left: null, Right: null },
    handAppearStreak: { Left: 0, Right: 0 },
    lastPred: { Left: null, Right: null },
    lastTwoHandZoom: { active: false },
    controlConfig: sandbox.StudioWS.createDefaultControlConfig(),
    classroom: null,
  };
  const studio = {
    dom,
    state,
    labels: sandbox.StudioLabels,
    closeAdvModal: noop,
    trackingTime: () => 1000,
    logMsg: (t) => { dom.statusLog.textContent = t; },
    sleep: async () => {},
    withTimeout: (p) => p,
  };
  studio.ws = sandbox.StudioWS.create(studio);
  studio.roi = sandbox.StudioROI.create(studio);
  studio.camera = sandbox.StudioCamera.create(studio);
  studio.train = sandbox.StudioTrain.create(studio);
  studio.custom = sandbox.StudioCustom.create(studio);

  studio.ws.bindEvents();
  studio.camera.bindEvents();
  studio.train.bindEvents();
  studio.custom.bindEvents();

  assert.equal(typeof dom.btnStart.onclick, "function", "#btnStart onclick must be bound");
  assert.equal(typeof dom.btnStop.onclick, "function", "#btnStop onclick must be bound");
  assert.equal(typeof dom.btnReset.onclick, "function", "#btnReset onclick must be bound");
  assert.equal(typeof dom.btnRecord.onclick, "function", "#btnRecord onclick must be bound");
});
