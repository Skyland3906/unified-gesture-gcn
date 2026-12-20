import test from "node:test";
import assert from "node:assert/strict";
import {
  buildRealClips,
  comparePresets,
  score,
  validate
} from "../src/gesture_gcn/web/static/replay-score.mjs";

const labels = new Set(["a", "b"]);
const first = {start: 100, end: 200, gesture: "a"};
const second = {start: 200, end: 300, gesture: "b"};

test("annotations are sorted and disjoint", () => {
  assert.deepEqual(validate([second, first], 300, labels), [first, second]);
  assert.throws(() => validate([first, first], 300, labels));
  assert.throws(() => validate([second], 299, labels));
  assert.throws(() => validate([first], 300, new Set()));
});

test("only the first correct event per interval counts", () => {
  const events = [99, 100, 150, 200, 300].map(ms => ({ms, gesture:"a"}));
  const r = score([first, second], events);
  assert.deepEqual(r.triggers.map(e => e.result), ["区间外","命中","重复","错识","区间外"]);
  assert.equal(r.recall, .5);
  assert.equal(r.precision, .2);
  assert.equal(r.misses, 1);
  assert.equal(r.delayMs.mean, 0);
  assert.equal(score([first], []).delayMs.mean, null);
  const hit = score([first, second], [{ms:130, gesture:"a"}, {ms:270, gesture:"b"}]);
  assert.deepEqual(hit.delayMs, {mean:50, p95:70});
});

test("comparePresets summarizes side-by-side preset metrics", () => {
  const rows = comparePresets([first, second], {
    responsive: [{ms: 120, gesture: "a"}, {ms: 235, gesture: "b"}],
    classic: [{ms: 170, gesture: "a"}]
  });
  assert.equal(rows.length, 2);
  assert.equal(rows[0].preset, "responsive");
  assert.equal(rows[0].recall, 1);
  assert.equal(rows[0].precision, 1);
  assert.equal(rows[0].meanDelayMs, 27.5);
  assert.equal(rows[1].preset, "classic");
  assert.equal(rows[1].recall, 0.5);
  assert.equal(rows[1].misses, 1);
});

test("buildRealClips slices annotated gestures and unannotated idle intervals", () => {
  const lm = Array.from({length: 21}, (_, j) => [0.4 + j * 0.01, 0.5, 0.0]);
  const batches = [];
  for (let ms = 0; ms < 2400; ms += 33) {
    batches.push({ms, hands: {Right: lm}});
  }
  const segs = [{start: 1200, end: 1700, gesture: "dynamic_swipe_right"}];
  const out = buildRealClips(segs, batches, {durationMs: 2400, minFrames: 4, minIdleMs: 600});
  assert.equal(out.schema, "gesture_gcn.real_clips.v1");
  assert.equal(out.clips.dynamic_swipe_right.length, 1);
  assert.ok(out.clips.dynamic_swipe_right[0].length >= 10);
  assert.equal(out.clips.dynamic_swipe_right[0][0].length, 21);
  // Leading [0, 1000) idle gap >= 600ms is harvested as static_idle
  assert.ok(out.clips.static_idle?.length >= 1);
});
