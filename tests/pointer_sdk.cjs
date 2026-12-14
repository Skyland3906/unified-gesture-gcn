// Run with node tests/pointer_sdk.cjs. Simulates the public SDK's WebSocket input.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const dir = path.resolve(__dirname, "../src/gesture_gcn/web/static");
for (const file of ["index.html", "microscope_lab.html", "science_lab.html"]) {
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
const ptr = new PointerStreamClient({hand: "Any", autoReconnect: false});
const events = [];
for (const type of ["pinchstart", "pinchend", "drag"]) {
  ptr.on(type, frame => events.push([type, frame.pointerId, frame.dx]));
}
ptr.connect();
ws.onopen();
function send(source, ...frames) {
  ws.onmessage({data: JSON.stringify({source, type: "pointer_batch", frames})});
}
const right = {type: "pointer", hand: "Right", x: 0.75, y: 0.5, pinching: true};
const left = {type: "pointer", hand: "Left", x: 0.25, y: 0.5, pinching: false};
send("a", left, right);
send("a", left, right);
send("b", {...right, x: 0.1, pinching: false});
send("a", {type: "pointer_lost", hand: "Left"});
send("a", {...right, x: 0.875});
send("a", {type: "pointer_lost", hand: "Right"});
send("a", {...right, x: 0.25});
ptr.disconnect();
assert.deepEqual(events, [
  ["pinchstart", "a:Right", undefined],
  ["drag", "a:Right", 0.125],
  ["pinchend", "a:Right", undefined],
  ["pinchstart", "a:Right", undefined],
  ["pinchend", "a:Right", undefined],
]);
