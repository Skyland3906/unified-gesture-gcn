const test = require("node:test");
const assert = require("node:assert/strict");
const {
  computeAdaptiveLighting,
  detectMotionPeaksRgba,
  detectSkinBlobsRgba,
} = require("../src/gesture_gcn/web/static/studio-vision.js");

test("detectSkinBlobsRgba locates small far-field skin patch and filters giant background blocks", () => {
  const w = 64, h = 48;
  const rgba = new Uint8ClampedArray(w * h * 4);
  // Neutral dark slate background (R=30, G=40, B=55)
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4] = 30;
    rgba[i * 4 + 1] = 40;
    rgba[i * 4 + 2] = 55;
    rgba[i * 4 + 3] = 255;
  }
  // Small 5x5 warm skin-tone hand patch around (20..24, 14..18)
  for (let y = 14; y <= 18; y++) {
    for (let x = 20; x <= 24; x++) {
      const idx = (y * w + x) * 4;
      rgba[idx] = 215;
      rgba[idx + 1] = 155;
      rgba[idx + 2] = 125;
    }
  }
  const blobs = detectSkinBlobsRgba(rgba, w, h);
  assert.equal(blobs.length, 1);
  assert.ok(Math.abs(blobs[0].cx - 22.5 / w) < 0.04);
  assert.ok(Math.abs(blobs[0].cy - 16.5 / h) < 0.04);
});

test("detectMotionPeaksRgba suppresses static noise floor and merges moving plateau via greedy NMS", () => {
  const w = 80, h = 60;
  const prev = new Uint8ClampedArray(w * h * 4);
  const cur = new Uint8ClampedArray(w * h * 4);
  // Identical frames -> 0 peaks (floor >= 12 blocks zero-mean false flood)
  assert.deepEqual(detectMotionPeaksRgba(cur, prev, w, h), []);

  // Old hand at (16..20, 26..30) in prev, moved to (52..56, 26..30) in cur
  for (let y = 26; y <= 30; y++) {
    for (let x = 16; x <= 20; x++) {
      const i = (y * w + x) * 4;
      prev[i] = 180; prev[i + 1] = 180; prev[i + 2] = 180;
    }
    for (let x = 52; x <= 56; x++) {
      const i = (y * w + x) * 4;
      cur[i] = 180; cur[i + 1] = 180; cur[i + 2] = 180;
    }
  }
  const peaks = detectMotionPeaksRgba(cur, prev, w, h);
  // Greedy NMS collapses each 5x5 patch into 1 peak -> both old & new positions survive (2 peaks)
  assert.equal(peaks.length, 2);
  const cxs = peaks.map((p) => p.cx).sort((a, b) => a - b);
  assert.ok(Math.abs(cxs[0] - 18.5 / w) < 0.04);
  assert.ok(Math.abs(cxs[1] - 54.5 / w) < 0.04);
});

test("computeAdaptiveLighting boosts brightness under backlit dark center ROI", () => {
  const w = 32, h = 24;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const inCenter = x >= 4 && x <= 27 && y >= 6;
      const v = inCenter ? 45 : 210; // bright window behind dark hand
      rgba[idx] = v; rgba[idx + 1] = v; rgba[idx + 2] = v; rgba[idx + 3] = 255;
    }
  }
  const res = computeAdaptiveLighting(rgba, w, h, 1.0, 1.0);
  assert.equal(res.isBacklit, true);
  assert.ok(res.brightness > 1.15);
  assert.ok(res.contrast > 1.05);
});
