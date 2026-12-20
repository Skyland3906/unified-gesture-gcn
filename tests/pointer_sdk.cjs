// Run with node tests/pointer_sdk.cjs. Simulates the public SDK's WebSocket input.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const dir = path.resolve(__dirname, "../src/gesture_gcn/web/static");
const htmlFiles = [
  "index.html",
  "cases_hub.html",
  "science_lab.html",
  "microscope_lab.html",
  "optics_lab.html",
  "pendulum_lab.html",
  "lens_lab.html",
  "circuit_lab.html",
];
for (const file of htmlFiles) {
  const html = fs.readFileSync(path.join(dir, file), "utf8");
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  new vm.Script(script, {filename: file});
}
let ws;
global.WebSocket = class {
  constructor() { ws = this; }
  send(msg) { assert.deepEqual(JSON.parse(msg), {action: "subscribe"}); }
  close() { this.onclose(); }
};
require(path.join(dir, "gesture-sdk.js"));

const right = {type: "pointer", hand: "Right", x: 0.75, y: 0.5, pinching: true};
const left = {type: "pointer", hand: "Left", x: 0.25, y: 0.5, pinching: false};

/** Drive one client through `script(send)` and return the recorded events. */
function collect(options, script, types = ["pinchstart", "pinchend", "drag"]) {
  const ptr = new PointerStreamClient({hand: "Any", autoReconnect: false, ...options});
  const events = [];
  for (const type of types) {
    ptr.on(type, frame => events.push([type, frame.pointerId, frame.dx, frame.reason]));
  }
  ptr.connect();
  ws.onopen();
  const send = (source, ...frames) => {
    ws.onmessage({data: JSON.stringify({source, type: "pointer_batch", frames})});
  };
  script(send);
  ptr.disconnect();
  return events;
}

// --- 1. Grab ownership across sources -------------------------------------
// suppressOnTwoHands is disabled here so the original single-hand grab
// semantics stay observable; the two-hand guard has its own cases below.
{
  const events = collect({suppressOnTwoHands: false}, send => {
    send("a", left, right);
    send("a", left, right);
    send("b", {...right, x: 0.1, pinching: false});
    send("a", {type: "pointer_lost", hand: "Left"});
    send("a", {...right, x: 0.875});
    send("a", {type: "pointer_lost", hand: "Right"});
    send("a", {...right, x: 0.25});
  });
  assert.deepEqual(events.map(([t, id, dx]) => [t, id, dx]), [
    ["pinchstart", "a:Right", undefined],
    ["drag", "a:Right", 0.125],
    ["pinchend", "a:Right", undefined],
    ["pinchstart", "a:Right", undefined],
    ["pinchend", "a:Right", undefined],
  ]);
  console.log("ok  grab ownership across sources (suppression off)");
}

// --- 2. Single hand is never suppressed -----------------------------------
{
  const events = collect({}, send => {
    send("a", right);
    send("a", {...right, x: 0.875});
    send("a", {...right, pinching: false});
  });
  assert.deepEqual(events.map(([t, id, dx]) => [t, id, dx]), [
    ["pinchstart", "a:Right", undefined],
    ["drag", "a:Right", 0.125],
    ["pinchend", "a:Right", undefined],
  ]);
  console.log("ok  single-hand pinch/drag unaffected by the two-hand guard");
}

// --- 3. Two hands in one batch suppress single-hand pinch -----------------
{
  const events = collect({}, send => {
    send("a", left, right);
    send("a", left, right);
  });
  assert.deepEqual(events, [], "no pinch events while both hands are in frame");
  console.log("ok  two hands in frame suppress single-hand pinch");
}

// --- 4. A second hand entering mid-grab ends the grab ---------------------
{
  const events = collect({}, send => {
    send("a", right);
    send("a", {...right, x: 0.875});
    send("a", left, {...right, x: 0.9});
  });
  assert.deepEqual(events.map(([t, id, , reason]) => [t, id, reason]), [
    ["pinchstart", "a:Right", undefined],
    ["drag", "a:Right", undefined],
    ["pinchend", "a:Left", "two_hand_suppressed"],
  ]);
  console.log("ok  second hand entering mid-grab emits pinchend(two_hand_suppressed)");
}

// --- 5. Holdoff keeps suppressing right after the second hand leaves ------
{
  const events = collect({}, send => {
    send("a", left, right);
    send("a", {type: "pointer_lost", hand: "Left"});
    send("a", right);
    send("a", {...right, x: 0.875});
  });
  assert.deepEqual(events, [], "holdoff window must still suppress single-hand pinch");
  console.log("ok  post-two-hand holdoff still suppresses");
}

// --- 6. twoHandCooldownMs: 0 disables the holdoff window ------------------
{
  const events = collect({twoHandCooldownMs: 0}, send => {
    send("a", left, right);
    send("a", {type: "pointer_lost", hand: "Left"});
    send("a", {type: "pointer_lost", hand: "Right"});
    send("a", right);
  });
  assert.equal(events[0]?.[0], "pinchstart", "no holdoff when twoHandCooldownMs is 0");
  console.log("ok  twoHandCooldownMs: 0 removes the holdoff");
}

// --- 7. Anticipated xa/ya coordinates drive drag deltas when present -------
{
  const events = collect({}, send => {
    send("a", {...right, x: 0.50, xa: 0.52});
    send("a", {...right, x: 0.60, xa: 0.645});
    send("a", {...right, x: 0.60, xa: 0.645, pinching: false});
  });
  assert.equal(events[0]?.[0], "pinchstart");
  assert.equal(events[1]?.[0], "drag");
  assert.ok(Math.abs(events[1][2] - 0.125) < 1e-9, "drag dx must use anticipated xa delta");
  console.log("ok  anticipated xa/ya coordinates drive drag delta while preserving x/y");
}

console.log("\nAll pointer SDK tests passed.");
