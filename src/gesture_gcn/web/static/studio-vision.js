/**
 * Pure RGBA pixel-level computer-vision helpers for Web Studio:
 *   1. Adaptive backlit/low-light metering (`computeAdaptiveLighting`)
 *   2. Far-field YCbCr skin-blob connected-components (`detectSkinBlobsRgba`)
 *   3. Far-field frame-difference + 3x3 smoothing + greedy NMS motion peaks (`detectMotionPeaksRgba`)
 *
 * Zero DOM / MediaPipe dependency so both the browser Studio and Node unit tests run the exact
 * same code offline.
 */
(function (root) {
  "use strict";

  function computeAdaptiveLighting(rgba, width, height, prevBrightness = 1.0, prevContrast = 1.0) {
    if (!rgba || width <= 0 || height <= 0) {
      return { brightness: prevBrightness, contrast: prevContrast, isBacklit: false };
    }
    const xLo = Math.floor(width * 0.125);
    const xHi = Math.floor(width * 0.84375);
    const yLo = Math.floor(height * 0.25);
    let roiSum = 0, roiCnt = 0;
    let borderSum = 0, borderCnt = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const luma = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
        if (x >= xLo && x <= xHi && y >= yLo) {
          roiSum += luma;
          roiCnt += 1;
        } else {
          borderSum += luma;
          borderCnt += 1;
        }
      }
    }
    const handLuma = roiSum / Math.max(roiCnt, 1);
    const borderLuma = borderSum / Math.max(borderCnt, 1);
    const isBacklit = (borderLuma - handLuma) > 30;
    const targetLuma = isBacklit ? 132 : 118;

    let targetB = 1.0;
    let targetC = 1.0;
    if (handLuma < targetLuma) {
      const deficit = targetLuma - handLuma;
      targetB = Math.min(1.78, 1.0 + deficit / 105);
      targetC = Math.min(1.30, 1.0 + deficit / 240);
    }
    return {
      brightness: 0.35 * targetB + 0.65 * prevBrightness,
      contrast: 0.35 * targetC + 0.65 * prevContrast,
      isBacklit,
    };
  }

  function detectSkinBlobsRgba(data, workW, workH, opts = {}) {
    if (!data || workW <= 2 || workH <= 2) return [];
    const maxBlobW = opts.maxBlobW ?? 0.55;
    const maxBlobH = opts.maxBlobH ?? 0.55;
    const maxCount = opts.maxCount ?? 6;
    const n = workW * workH;
    const mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      if (cb >= 78 && cb <= 132 && cr >= 134 && cr <= 182 && r > g && g > b && y > 28 && y < 252) {
        mask[i] = 1;
      }
    }
    const dil = new Uint8Array(n);
    for (let y = 1; y < workH - 1; y++) {
      for (let x = 1; x < workW - 1; x++) {
        let c = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) c += mask[(y + dy) * workW + (x + dx)];
        }
        dil[y * workW + x] = c >= 3 ? 1 : 0;
      }
    }
    const labels = new Int32Array(n).fill(-1);
    const blobs = [];
    for (let i = 0; i < n; i++) {
      if (!dil[i] || labels[i] >= 0) continue;
      const stack = [i];
      labels[i] = 1;
      let size = 0, x0 = workW, y0 = workH, x1 = -1, y1 = -1, sumX = 0, sumY = 0;
      while (stack.length) {
        const p = stack.pop();
        size++;
        const py = (p / workW) | 0, px = p % workW;
        sumX += px; sumY += py;
        if (px < x0) x0 = px;
        if (px > x1) x1 = px;
        if (py < y0) y0 = py;
        if (py > y1) y1 = py;
        const nb = [[px - 1, py], [px + 1, py], [px, py - 1], [px, py + 1]];
        for (const pair of nb) {
          const nx = pair[0], ny = pair[1];
          if (nx < 0 || ny < 0 || nx >= workW || ny >= workH) continue;
          const np = ny * workW + nx;
          if (dil[np] && labels[np] < 0) { labels[np] = 1; stack.push(np); }
        }
      }
      if (size < 3) continue;
      blobs.push({
        x0: x0 / workW, y0: y0 / workH,
        x1: (x1 + 1) / workW, y1: (y1 + 1) / workH,
        cx: (sumX / size) / workW, cy: (sumY / size) / workH,
        size,
      });
    }
    blobs.sort((a, b) => b.size - a.size);
    return blobs
      .filter((b) => (b.x1 - b.x0) <= maxBlobW && (b.y1 - b.y0) <= maxBlobH)
      .slice(0, maxCount);
  }

  function detectMotionPeaksRgba(cur, prev, workW, workH, opts = {}) {
    if (!cur || !prev || workW <= 0 || workH <= 0) return [];
    const nmsRadius = opts.nmsRadius ?? 8;
    const peaksLimit = opts.peaksLimit ?? 10;
    const minAbsDiff = opts.minAbsDiff ?? 12;
    const n = workW * workH;
    const diff = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const idx = i * 4;
      diff[i] = Math.abs(cur[idx] - prev[idx])
              + Math.abs(cur[idx + 1] - prev[idx + 1])
              + Math.abs(cur[idx + 2] - prev[idx + 2]);
    }
    const sm = new Float32Array(n);
    let mean = 0;
    for (let y = 0; y < workH; y++) {
      for (let x = 0; x < workW; x++) {
        let s = 0, c = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx, ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= workW || ny >= workH) continue;
            s += diff[ny * workW + nx];
            c++;
          }
        }
        sm[y * workW + x] = s / c;
        mean += sm[y * workW + x];
      }
    }
    mean /= Math.max(1, n);
    const thr = Math.max(mean * 2.5, minAbsDiff);
    const rawPeaks = [];
    for (let i = 0; i < n; i++) {
      const v = sm[i];
      if (v >= thr) rawPeaks.push({ px: i % workW, py: (i / workW) | 0, score: v });
    }
    rawPeaks.sort((a, b) => b.score - a.score);
    const peaks = [];
    const r2 = nmsRadius * nmsRadius;
    for (let i = 0; i < rawPeaks.length; i++) {
      const p = rawPeaks[i];
      let dominated = false;
      for (let j = 0; j < peaks.length; j++) {
        const q = peaks[j];
        const dx = p.px - q._px, dy = p.py - q._py;
        if (dx * dx + dy * dy <= r2) { dominated = true; break; }
      }
      if (!dominated) {
        peaks.push({
          cx: (p.px + 0.5) / workW,
          cy: (p.py + 0.5) / workH,
          score: p.score,
          _px: p.px,
          _py: p.py,
        });
      }
    }
    return peaks.slice(0, peaksLimit).map((p) => ({ cx: p.cx, cy: p.cy, score: p.score }));
  }

  const StudioVision = {
    computeAdaptiveLighting,
    detectSkinBlobsRgba,
    detectMotionPeaksRgba,
  };

  root.StudioVision = StudioVision;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = StudioVision;
  }
})(typeof window !== "undefined" ? window : globalThis);
