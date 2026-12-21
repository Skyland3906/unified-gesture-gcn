// Run with node tests/gesture_sdk_keys.cjs.
// Guards the SDK keydown handler: V/H must only be swallowed on pages that
// actually subscribe to toggle_view / toggle_hand_direct. The SDK is loaded by
// every lab page (including uploaded third-party cases), so intercepting
// unconditionally would eat those keys everywhere else.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const dir = path.resolve(__dirname, "../src/gesture_gcn/web/static");

// Minimal DOM/window shim: the SDK attaches a keydown listener on connect().
const listeners = [];
const sandbox = {
  window: null,
  document: { addEventListener() {}, querySelector() { return null; } },
  location: { host: "127.0.0.1:8000", protocol: "http:", href: "http://127.0.0.1:8000/" },
  navigator: { userAgent: "node" },
  console,
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  Date,
  JSON,
  Math,
  Object,
  Array,
  Map,
  Set,
  RegExp,
  Promise,
  Error,
  fetch: async () => ({ ok: false, status: 500, json: async () => ({}) }),
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.addEventListener = (type, fn) => {
  if (type === "keydown") listeners.push(fn);
};
sandbox.removeEventListener = () => {};
sandbox.WebSocket = class {
  constructor() { this.readyState = 0; }
  send() {}
  close() {}
};

const source = fs.readFileSync(path.join(dir, "gesture-sdk.js"), "utf8");
vm.createContext(sandbox);
vm.runInContext(source, sandbox, { filename: "gesture-sdk.js" });

const { GestureControlClient } = sandbox;

function makeClient() {
  listeners.length = 0;
  const client = new GestureControlClient({ autoReconnect: false });
  // connect() attaches the keydown listener; the socket is never opened here.
  client.connect();
  assert.equal(listeners.length, 1, "expected exactly one keydown listener");
  return { client, onKeyDown: listeners[0] };
}

function press(onKeyDown, key) {
  let prevented = false;
  const emitted = [];
  const ev = {
    key,
    code: key.length === 1 ? `Key${key.toUpperCase()}` : key,
    target: { tagName: "BODY" },
    metaKey: false,
    ctrlKey: false,
    altKey: false,
    preventDefault() { prevented = true; },
  };
  const orig = onKeyDown;
  // Capture emitted actions by wrapping emitAction on the instance.
  return { ev, prevented, emitted };
}

function run(client, onKeyDown, key) {
  const emitted = [];
  const origEmit = client.emitAction.bind(client);
  client.emitAction = (action, params, meta) => {
    emitted.push(action);
    return origEmit(action, params, meta);
  };
  let prevented = false;
  onKeyDown({
    key,
    code: key.length === 1 ? `Key${key.toUpperCase()}` : key,
    target: { tagName: "BODY" },
    metaKey: false,
    ctrlKey: false,
    altKey: false,
    preventDefault() { prevented = true; },
  });
  client.emitAction = origEmit;
  return { prevented, emitted };
}

// --- 1. Page without subscribers must NOT swallow V/H ------------------------
{
  const { client, onKeyDown } = makeClient();
  for (const key of ["v", "V", "h", "H"]) {
    const r = run(client, onKeyDown, key);
    assert.equal(r.prevented, false, `key "${key}" must not be preventDefault-ed without subscribers`);
    assert.deepEqual(r.emitted, [], `key "${key}" must not emit without subscribers`);
  }
  console.log("ok  V/H untouched on pages without toggle_view / toggle_hand_direct listeners");
}

// --- 2. Page WITH subscribers still gets the shortcut -----------------------
{
  const { client, onKeyDown } = makeClient();
  const seen = [];
  client.on("toggle_view", () => seen.push("toggle_view"));
  client.on("toggle_hand_direct", () => seen.push("toggle_hand_direct"));

  let r = run(client, onKeyDown, "v");
  assert.equal(r.prevented, true, "V must be intercepted when toggle_view is subscribed");
  assert.deepEqual(r.emitted, ["toggle_view"]);
  assert.deepEqual(seen, ["toggle_view"]);

  r = run(client, onKeyDown, "H");
  assert.equal(r.prevented, true, "H must be intercepted when toggle_hand_direct is subscribed");
  assert.deepEqual(r.emitted, ["toggle_hand_direct"]);
  assert.deepEqual(seen, ["toggle_view", "toggle_hand_direct"]);
  console.log("ok  V/H still work on pages that subscribe (microscope_lab / science_lab)");
}

// --- 3. Subscribing to only one of the two keys ----------------------------
{
  const { client, onKeyDown } = makeClient();
  client.on("toggle_view", () => {});
  assert.equal(run(client, onKeyDown, "v").prevented, true, "V handled");
  const h = run(client, onKeyDown, "h");
  assert.equal(h.prevented, false, "H must stay untouched when only toggle_view is subscribed");
  assert.deepEqual(h.emitted, []);
  console.log("ok  per-key guard: subscribing to toggle_view does not enable H");
}

// --- 4. Pre-existing behaviour must be unchanged ---------------------------
{
  const { client, onKeyDown } = makeClient();
  const r = run(client, onKeyDown, "ArrowRight");
  assert.equal(r.prevented, true, "arrow keys keep their existing behaviour");
  assert.deepEqual(r.emitted, ["navigate"]);
  console.log("ok  arrow keys unchanged (no regression)");
}

// --- 5. Input-field and modifier guards still short-circuit ----------------
{
  const { client, onKeyDown } = makeClient();
  client.on("toggle_view", () => {});
  let prevented = false;
  onKeyDown({
    key: "v", code: "KeyV",
    target: { tagName: "INPUT" },
    metaKey: false, ctrlKey: false, altKey: false,
    preventDefault() { prevented = true; },
  });
  assert.equal(prevented, false, "typing V in an INPUT must not be intercepted");

  prevented = false;
  onKeyDown({
    key: "v", code: "KeyV",
    target: { tagName: "BODY" },
    metaKey: false, ctrlKey: true, altKey: false,
    preventDefault() { prevented = true; },
  });
  assert.equal(prevented, false, "Ctrl+V must not be intercepted");
  console.log("ok  INPUT / modifier guards intact");
}

// --- 6. client_state reports active/visible lifecycle to /ws/actions --------
{
  const sent = [];
  const winListeners = new Map();
  const docListeners = new Map();
  const mockDoc = {
    visibilityState: "visible",
    hasFocus: () => true,
    addEventListener(name, fn) { docListeners.set(name, fn); },
    removeEventListener(name) { docListeners.delete(name); },
  };
  const mockWin = {
    location: { protocol: "http:", host: "127.0.0.1:8000", pathname: "/cases/custom" },
    addEventListener(name, fn) { winListeners.set(name, fn); },
    removeEventListener(name) { winListeners.delete(name); },
  };
  function MockWebSocket() {
    this.readyState = 1;
    this.send = (s) => sent.push(JSON.parse(s));
    this.close = () => { this.readyState = 3; };
  }
  MockWebSocket.OPEN = 1;
  const ctx = {
    window: mockWin,
    document: mockDoc,
    WebSocket: MockWebSocket,
    console,
    setTimeout: () => 0,
    clearTimeout: () => {},
    setInterval: () => 0,
    clearInterval: () => {},
  };
  vm.runInNewContext(fs.readFileSync(path.join(dir, "gesture-sdk.js"), "utf8"), ctx);
  const client = new mockWin.GestureControlClient({ enableKeyboardFallback: false });
  client.connect();
  client._ws.onopen();
  assert.deepEqual(sent.at(-1), {
    action: "client_state",
    active: true,
    visible: true,
    page: "/cases/custom",
  });
  mockDoc.hasFocus = () => false;
  winListeners.get("blur")();
  assert.deepEqual(sent.at(-1), {
    action: "client_state",
    active: false,
    visible: true,
    page: "/cases/custom",
  });
  mockDoc.visibilityState = "hidden";
  docListeners.get("visibilitychange")();
  assert.deepEqual(sent.at(-1), {
    action: "client_state",
    active: false,
    visible: false,
    page: "/cases/custom",
  });
  mockDoc.visibilityState = "visible";
  mockDoc.hasFocus = () => true;
  winListeners.get("pagehide")();
  assert.deepEqual(sent.at(-1), {
    action: "client_state",
    active: false,
    visible: false,
    page: "/cases/custom",
  });
  client.disconnect();
  assert.equal(winListeners.size, 0, "disconnect must detach window listeners");
  assert.equal(docListeners.size, 0, "disconnect must detach document listeners");
  console.log("ok  client_state lifecycle reporting (focus/blur/visibilitychange/pagehide/disconnect)");
}

console.log("\nAll gesture-sdk keydown guard tests passed.");
