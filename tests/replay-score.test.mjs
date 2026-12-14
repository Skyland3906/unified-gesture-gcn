import test from "node:test";
import assert from "node:assert/strict";
import {score, validate} from "../src/gesture_gcn/web/static/replay-score.mjs";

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
