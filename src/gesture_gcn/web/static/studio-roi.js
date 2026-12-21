/**
 * studio-roi.js — Hand plausibility/face-region filtering, stable Left/Right
 * spatio-temporal assignment, and 5-stage far-field ROI zoom/tracking/scan cascade.
 *
 * Pure geometry & tracking functions are exported directly on `StudioROI` for Node unit testing.
 */
(function (root, factory) {
  const api = factory(root);
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.StudioROI = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function (root) {
  "use strict";

  // ---- Hand tracking & assignment constants ----
  const TRACK_MAX_AGE_MS = 450;
  const TRACK_MATCH_DIST = 0.28;
  const SINGLE_HAND_MATCH_DIST = 0.50;
  const PLAUSIBLE_TRACK_DIST = 0.22;
  const FACE_ENTRY_ALLOW_DIST = 0.24;
  const FACE_CACHE_TTL_MS = 1200;
  const HAND_CONFIRM_FRAMES = 3;
  const LOCK_SETTLE_MS = 600;
  const FLIP_CONFIRM_FRAMES = 4;

  // ---- Far-field ROI constants ----
  const ROI_ENABLED_DEFAULT = true;
  const ROI_MAX_PALM_RATIO = 0.15;
  const ROI_MIN_PALM_RATIO = 0.010;
  const ROI_PAD_FACTOR = 1.65;
  const ROI_TARGET_PX = 480;
  const ROI_MAX_PX = 640;
  const ROI_MIN_PX = 96;
  const ROI_MIN_ASPECT_SAMPLES = 1;
  const ROI_CAND_WORK_W = 160;
  const ROI_CAND_MAX = 5;
  const ROI_CAND_PROBE_SCALES = [0.55, 1.0, 1.8];
  const ROI_TRACK_SEARCH = true;
  const ROI_TRACK_MAX_AGE_MS = 60000;
  const ROI_TRACK_GROW = 1.45;
  const ROI_TRACK_SEARCH_EVERY = 2;
  const ROI_TRACK_ESCALE_EVERY = 6;
  const ROI_TRACK_HOLD_FRAMES = 1;
  const ROI_TRACK_MAX_MISS_MS = 2500;
  const ROI_TRACK_BACKOFF_MAX = 12;
  const ROI_GRID_SCAN = true;
  const ROI_GRID_INTERVAL_MS = 260;
  const ROI_GRID_WAIT_MS = 250;
  const ROI_GRID_BACKOFF_MAX_MS = 1500;
  const ROI_SLIDE_SCAN = true;
  const ROI_SLIDE_INTERVAL_MS = 180;
  const ROI_SLIDE_BACKOFF_MAX_MS = 800;
  const ROI_SLIDE_TILE = 192;
  const ROI_SLIDE_STRIDE = 96;
  const ROI_SLIDE_ROWS_PER_FRAME = 1;
  const ROI_SLIDE_BUDGET_MS = 14;

  // ---------------------------------------------------------------------------
  // Pure Geometry & Tracking Helpers (Directly Unit-Testable in Node)
  // ---------------------------------------------------------------------------
  function palmCenter(lm) {
    return {
      cx: (lm[0].x + lm[9].x) * 0.5,
      cy: (lm[0].y + lm[9].y) * 0.5,
    };
  }

  function dist2D(a, b) {
    return Math.hypot(a.cx - b.cx, a.cy - b.cy);
  }

  function handBoundingBox(lm) {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const p of lm || []) {
      if (!p) continue;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    if (!isFinite(minX) || !isFinite(minY) || !isFinite(maxX) || !isFinite(maxY)) {
      return null;
    }
    return { minX, minY, maxX, maxY };
  }

  function palmAspectRatio(lm, frameW, frameH) {
    if (!lm || lm.length < 10) return 1.0;
    const dx = (lm[9].x - lm[0].x) * frameW;
    const dy = (lm[9].y - lm[0].y) * frameH;
    const palmLen = Math.hypot(dx, dy);
    if (palmLen < 1e-6) return 1.0;
    const diag = Math.hypot(frameW, frameH);
    return palmLen / diag;
  }

  function normalizeHandedEntry(entry, fallbackLabel = "Right", fallbackScore = 0.5) {
    const top = Array.isArray(entry) ? (entry[0] || {}) : (entry || {});
    return {
      label: top.categoryName || top.displayName || top.label || fallbackLabel,
      score: typeof top.score === "number" ? top.score : fallbackScore,
    };
  }

  function remapLandmarksToFullFrame(roiLms, roiRect) {
    const out = [];
    for (const p of roiLms || []) {
      if (!p) continue;
      out.push({
        x: roiRect.x0 + p.x * roiRect.w,
        y: roiRect.y0 + p.y * roiRect.h,
        z: typeof p.z === "number" ? p.z * roiRect.w : p.z,
      });
    }
    return out;
  }

  function isPlausibleHand(lm, handedScore, isAlreadyTracked, relaxed, frameW = 640, frameH = 480) {
    const minScore = relaxed ? 0.40 : (isAlreadyTracked ? 0.45 : 0.80);
    if (handedScore < minScore) return false;

    const aspect = (frameW || 640) / Math.max(1, frameH || 480);
    const d = (i, j) => Math.hypot((lm[i].x - lm[j].x) * aspect, lm[i].y - lm[j].y);

    const palmLen = d(9, 0);
    const minPalmLen = relaxed ? 0.004 : (isAlreadyTracked ? 0.020 : 0.048);
    if (palmLen < minPalmLen || palmLen > 0.62) return false;

    const palmWidth = d(17, 5);
    const ratio = palmWidth / palmLen;
    const minRatio = relaxed ? 0.10 : (isAlreadyTracked ? 0.08 : 0.28);
    if (ratio < minRatio || ratio > 1.35) return false;

    const mcpDists = [d(5, 0), palmLen, d(13, 0), d(17, 0)];
    const minMcp = Math.min(...mcpDists);
    const maxMcp = Math.max(...mcpDists);
    if (minMcp / palmLen < (relaxed ? 0.30 : (isAlreadyTracked ? 0.35 : 0.48))) return false;
    if (maxMcp / palmLen > 1.55) return false;

    const knuckleChain = d(5, 9) + d(9, 13) + d(13, 17);
    const minKnuckle = relaxed ? 0.10 : (isAlreadyTracked ? 0.14 : 0.30);
    if (knuckleChain / palmLen < minKnuckle || knuckleChain / palmLen > 1.75) return false;

    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (const p of lm) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const bw = maxX - minX;
    const bh = maxY - minY;
    const minSpan = relaxed ? 0.004 : (isAlreadyTracked ? 0.014 : 0.035);
    if (bw < minSpan || bh < minSpan || bw > 0.78 || bh > 0.88) return false;
    return true;
  }

  function resolveHandAssignments(candidates, now, handTrack) {
    const alive = {
      Left: handTrack.Left && (now - handTrack.Left.ts) <= TRACK_MAX_AGE_MS ? handTrack.Left : null,
      Right: handTrack.Right && (now - handTrack.Right.ts) <= TRACK_MAX_AGE_MS ? handTrack.Right : null,
    };

    if (candidates.length === 0) return [];

    if (candidates.length === 1) {
      const c = candidates[0];
      const dL = alive.Left ? dist2D(c, alive.Left) : Infinity;
      const dR = alive.Right ? dist2D(c, alive.Right) : Infinity;
      const onlyOneAlive = Boolean(alive.Left) !== Boolean(alive.Right);
      const matchRadius = onlyOneAlive ? SINGLE_HAND_MATCH_DIST : TRACK_MATCH_DIST;

      let matchedSide = null;
      if (dL < matchRadius && dL < dR) matchedSide = "Left";
      else if (dR < matchRadius && dR <= dL) matchedSide = "Right";

      if (matchedSide) {
        const prev = alive[matchedSide];
        const trackAge = now - (prev.createdAt || now);
        c.createdAt = prev.createdAt || now;
        if (c.rawSide === matchedSide) {
          c.side = matchedSide;
          c.flipVotes = 0;
        } else if (trackAge <= LOCK_SETTLE_MS && c.score >= 0.88) {
          const votes = (prev.flipVotes || 0) + 1;
          if (votes >= FLIP_CONFIRM_FRAMES) {
            c.side = c.rawSide;
            c.flipVotes = 0;
            c.flippedFrom = matchedSide;
            c.createdAt = now;
          } else {
            c.side = matchedSide;
            c.flipVotes = votes;
          }
        } else {
          c.side = matchedSide;
          c.flipVotes = 0;
        }
        c.wasTracked = true;
      } else {
        c.side = c.rawSide;
        c.flipVotes = 0;
        c.createdAt = now;
        c.wasTracked = false;
      }
      return [c];
    }

    const [c0, c1] = candidates;
    if (alive.Left && alive.Right) {
      const costKeep = dist2D(c0, alive.Left) + dist2D(c1, alive.Right);
      const costSwap = dist2D(c0, alive.Right) + dist2D(c1, alive.Left);
      if (costKeep <= costSwap) {
        c0.side = "Left";
        c1.side = "Right";
      } else {
        c0.side = "Right";
        c1.side = "Left";
      }
      c0.wasTracked = true;
      c1.wasTracked = true;
      c0.flipVotes = 0;
      c1.flipVotes = 0;
      return [c0, c1];
    }

    if (alive.Left || alive.Right) {
      const lockedSide = alive.Left ? "Left" : "Right";
      const otherSide = lockedSide === "Left" ? "Right" : "Left";
      const ref = alive[lockedSide];
      const d0 = dist2D(c0, ref);
      const d1 = dist2D(c1, ref);
      if (d0 <= d1 && d0 < TRACK_MATCH_DIST) {
        c0.side = lockedSide;
        c0.wasTracked = true;
        c1.side = otherSide;
        c1.wasTracked = false;
      } else if (d1 < d0 && d1 < TRACK_MATCH_DIST) {
        c1.side = lockedSide;
        c1.wasTracked = true;
        c0.side = otherSide;
        c0.wasTracked = false;
      } else if (c0.rawSide !== c1.rawSide) {
        c0.side = c0.rawSide;
        c1.side = c1.rawSide;
      } else if (c0.score >= c1.score) {
        c0.side = c0.rawSide;
        c1.side = c0.rawSide === "Left" ? "Right" : "Left";
      } else {
        c1.side = c1.rawSide;
        c0.side = c1.rawSide === "Left" ? "Right" : "Left";
      }
      c0.flipVotes = 0;
      c1.flipVotes = 0;
      return [c0, c1];
    }

    if (c0.rawSide !== c1.rawSide) {
      c0.side = c0.rawSide;
      c1.side = c1.rawSide;
    } else if (c0.score >= c1.score) {
      c0.side = c0.rawSide;
      c1.side = c0.rawSide === "Left" ? "Right" : "Left";
    } else {
      c1.side = c1.rawSide;
      c0.side = c1.rawSide === "Left" ? "Right" : "Left";
    }
    c0.wasTracked = false;
    c1.wasTracked = false;
    c0.flipVotes = 0;
    c1.flipVotes = 0;
    return [c0, c1];
  }

  // ---------------------------------------------------------------------------
  // Stateful Far-Field ROI Cascade Controller
  // ---------------------------------------------------------------------------
  function create(studio) {
    const { dom, state } = studio;

    const candCanvas = document.createElement("canvas");
    const candCtx = candCanvas.getContext("2d", { willReadFrequently: true });
    const candSourceCanvas = document.createElement("canvas");
    const candSourceCtx = candSourceCanvas.getContext("2d", { willReadFrequently: false });
    const motionPrevCanvas = document.createElement("canvas");
    const motionPrevCtx = motionPrevCanvas.getContext("2d", { willReadFrequently: true });
    const roiCanvas = document.createElement("canvas");
    const roiCtx = roiCanvas.getContext("2d", { willReadFrequently: true });

    let motionPrevReady = false;
    let roiCandHitCount = 0;
    let roiTrackFrame = 0;
    let roiTrackScaleIdx = 0;
    let roiTrackSideIdx = 0;
    let roiTrackHoldLms = null;
    let roiTrackHoldHanded = null;
    let roiTrackHoldCount = 0;
    let roiTrackMissCount = 0;
    let roiTrackLastHitTs = 0;
    let roiGridLastScanTs = 0;
    let roiGridMissCount = 0;
    let roiSlideLastTs = 0;
    let roiSlideMissCount = 0;
    let roiNoHandSince = 0;
    let roiHandSeenFrames = 0;
    let roiRefineCount = 0;
    let roiTrackHits = 0;
    let roiTrackedSide = null;
    let roiSlideRow = 0;
    let roiSlideCol = 0;
    let roiMedCadenceTick = 0;
    const roiLastBox = { Left: null, Right: null };
    const roiLastBoxTs = { Left: 0, Right: 0 };

    function roiIsEnabled() {
      return ROI_ENABLED_DEFAULT && (!dom.roiZoomEl || dom.roiZoomEl.checked);
    }

    function nextMpegTs() {
      const now = Math.round(studio.trackingTime());
      const next = Math.max(state.lastVideoTs + 1, state.roiTsCounter + 1, now);
      state.lastVideoTs = next;
      state.roiTsCounter = next;
      return next;
    }

    function isHandInFaceRegion(lm, center) {
      if (!dom.antiFaceEl || !dom.antiFaceEl.checked || state.cachedFaceBoxes.length === 0) return false;
      for (const fb of state.cachedFaceBoxes) {
        const palmIn =
          center.cx >= fb.x0 && center.cx <= fb.x1 &&
          center.cy >= fb.y0 && center.cy <= fb.y1;
        if (palmIn) return true;
        let insideCount = 0;
        for (const p of lm) {
          if (p.x >= fb.x0 && p.x <= fb.x1 && p.y >= fb.y0 && p.y <= fb.y1) {
            insideCount += 1;
          }
        }
        if (insideCount >= 11) return true;
      }
      return false;
    }

    function resetHand(side) {
      if (state.replayFrame) state.replayFrame.reset.push(side);
      studio.ws.clearInference(side);
      state.lastPred[side] = null;
      state.handTrack[side] = null;
      state.handAppearStreak[side] = 0;
      studio.ws.resetHandPanel(side);
    }

    function resetRoiState() {
      if (state.classroom) state.classroom.reset(true);
      state.lifted = state.recovered = 0;
      roiHandSeenFrames = 0;
      roiLastBox.Left = null;
      roiLastBox.Right = null;
      roiLastBoxTs.Left = 0;
      roiLastBoxTs.Right = 0;
      roiTrackedSide = null;
      roiTrackHoldLms = null;
      roiTrackHoldHanded = null;
      roiTrackHoldCount = 0;
      roiTrackMissCount = 0;
      roiTrackLastHitTs = 0;
      roiTrackScaleIdx = 0;
      roiTrackSideIdx = 0;
      roiTrackFrame = 0;
      roiNoHandSince = 0;
      roiGridLastScanTs = 0;
      roiGridMissCount = 0;
      roiSlideLastTs = 0;
      roiSlideMissCount = 0;
      roiSlideRow = 0;
      roiSlideCol = 0;
      motionPrevReady = false;
    }

    function detectInRoi(sx, sy, sw, sh, ts, refCx, refCy, opts = null) {
      const video = state.video;
      if (!state.roiLandmarker || !video || !video.videoWidth || !video.videoHeight) return null;
      const frameW = video.videoWidth;
      const frameH = video.videoHeight;

      if (sw < 4 || sh < 4) return null;
      if (sx < 0 || sy < 0 || sx + sw > frameW || sy + sh > frameH) return null;

      const side = Math.max(sw, sh);
      const scale = Math.min(
        ROI_MAX_PX / Math.max(side, 1),
        Math.max(ROI_MIN_PX / Math.max(side, 1), ROI_TARGET_PX / Math.max(side, 1))
      );
      const rw = Math.max(ROI_MIN_PX, Math.min(ROI_MAX_PX, Math.round(sw * scale)));
      const rh = Math.max(ROI_MIN_PX, Math.min(ROI_MAX_PX, Math.round(sh * scale)));
      if (roiCanvas.width !== rw || roiCanvas.height !== rh) {
        roiCanvas.width = rw;
        roiCanvas.height = rh;
      }

      const allowLift = Boolean(opts && opts.allowLift);
      const matchFn = opts && typeof opts.matchFn === "function" ? opts.matchFn : null;
      try {
        roiCtx.save();
        roiCtx.imageSmoothingEnabled = true;
        roiCtx.imageSmoothingQuality = "high";
        roiCtx.drawImage(video, sx, sy, sw, sh, 0, 0, rw, rh);
        roiCtx.restore();
        if (allowLift && dom.classroomMode?.checked && dom.autoEnhanceEl?.checked && root.ClassroomGate?.liftShadows) {
          try { if (root.ClassroomGate.liftShadows(roiCtx, rw, rh)) state.lifted++; }
          catch (_) { /* Retain original pixels if canvas readback fails. */ }
        }
      } catch (_) {
        return null;
      }

      let roiRes;
      try {
        roiRes = state.roiLandmarker.detect(roiCanvas);
      } catch (err) {
        console.warn("ROI detect failed, scheduling HandLandmarker rebuild:", err);
        state.handLandmarkerNeedsRebuild = true;
        return null;
      }
      const roiLms = (roiRes && roiRes.landmarks) || [];
      const roiHanded = (roiRes && (roiRes.handednesses || roiRes.handedness)) || [];
      if (!roiLms.length) return null;

      const rect = { x0: sx / frameW, y0: sy / frameH, w: sw / frameW, h: sh / frameH, scale: rw / sw };

      let bestIdx = -1;
      if (matchFn) {
        let bestD = Infinity;
        for (let idx = 0; idx < roiLms.length; idx++) {
          const cand = roiLms[idx];
          if (!cand || cand.length < 21) continue;
          const remapped = remapLandmarksToFullFrame(cand, rect);
          if (!matchFn(remapped)) continue;
          const c = palmCenter(remapped);
          const d = (refCx !== undefined && refCy !== undefined)
            ? Math.hypot(c.cx - refCx, c.cy - refCy)
            : 0;
          if (d < bestD) { bestD = d; bestIdx = idx; }
        }
      }
      if (bestIdx < 0 && refCx !== undefined && refCy !== undefined) {
        let bestD = Infinity;
        for (let idx = 0; idx < roiLms.length; idx++) {
          const cand = roiLms[idx];
          if (!cand || cand.length < 10) continue;
          const c = palmCenter(cand);
          const fx = rect.x0 + c.cx * rect.w;
          const fy = rect.y0 + c.cy * rect.h;
          const d = Math.hypot(fx - refCx, fy - refCy);
          if (d < bestD) { bestD = d; bestIdx = idx; }
        }
      }
      if (bestIdx < 0) {
        let bestSpan = -1;
        for (let idx = 0; idx < roiLms.length; idx++) {
          const cand = roiLms[idx];
          if (!cand || cand.length < 10) continue;
          const bb = handBoundingBox(cand);
          if (!bb) continue;
          const span = (bb.maxX - bb.minX) * (bb.maxY - bb.minY);
          if (span > bestSpan) { bestSpan = span; bestIdx = idx; }
        }
      }
      if (bestIdx < 0) return null;

      return {
        lms: roiLms[bestIdx],
        handed: normalizeHandedEntry(roiHanded[bestIdx], "Right", 0.5),
        rect,
        frameW,
        frameH,
      };
    }

    function refineHandWithRoi(lm, ts) {
      const video = state.video;
      if (!roiIsEnabled() || !state.roiLandmarker || !lm || lm.length < 10) return null;
      if (!video || !video.videoWidth || !video.videoHeight) return null;

      const frameW = video.videoWidth;
      const frameH = video.videoHeight;
      const ratio = palmAspectRatio(lm, frameW, frameH);
      if (ratio > ROI_MAX_PALM_RATIO) return null;
      // 1.5m 标准讲台档（0.095 ~ 0.15）隔帧精修，节省 50% 二级推理耗时；< 0.095 远距小手每帧精修
      roiMedCadenceTick = (roiMedCadenceTick + 1) & 1;
      if (ratio >= 0.095 && roiMedCadenceTick === 1) return null;

      const bb = handBoundingBox(lm);
      if (!bb) return null;

      const bw = Math.max(bb.maxX - bb.minX, 1e-4) * frameW;
      const bh = Math.max(bb.maxY - bb.minY, 1e-4) * frameH;
      const cx = (bb.minX + bb.maxX) * 0.5 * frameW;
      const cy = (bb.minY + bb.maxY) * 0.5 * frameH;

      const half = Math.max(bw, bh) * ROI_PAD_FACTOR / 2;
      const sw = Math.max(8, Math.min(frameW, half * 2));
      const sh = Math.max(8, Math.min(frameH, half * 2));
      const sx = Math.max(0, Math.min(frameW - sw, cx - sw / 2));
      const sy = Math.max(0, Math.min(frameH - sh, cy - sh / 2));

      const found = detectInRoi(sx, sy, sw, sh, ts, cx / frameW, cy / frameH, { allowLift: true });
      if (!found) return null;

      const remapped = remapLandmarksToFullFrame(found.lms, found.rect);
      if (remapped.length < 10) return null;

      const origCx = cx / frameW;
      const origCy = cy / frameH;
      const newCenter = palmCenter(remapped);
      const drift = Math.hypot(newCenter.cx - origCx, newCenter.cy - origCy);
      const maxDrift = Math.max(found.rect.w, found.rect.h) * 0.35;
      if (drift > maxDrift) return null;

      const newRatio = palmAspectRatio(remapped, frameW, frameH);
      if (newRatio > 0 && ratio > 0) {
        const rel = Math.abs(newRatio - ratio) / Math.max(ratio, 1e-6);
        if (rel > 0.85) return null;
      }

      roiRefineCount += 1;
      return remapped;
    }

    function applyRoiRefinement(results, ts) {
      const flags = [];
      if (!roiIsEnabled() || !state.roiLandmarker) return flags;
      const lms = results.multiHandLandmarks || [];
      if (!lms.length) return flags;
      for (let i = 0; i < lms.length; i++) {
        const refined = refineHandWithRoi(lms[i], ts);
        if (refined) {
          lms[i] = refined;
          flags.push(true);
        } else {
          flags.push(false);
        }
      }
      return flags;
    }

    function findSkinBlobs(srcCanvas, workW) {
      const srcW = srcCanvas.width;
      const srcH = srcCanvas.height;
      if (!srcW || !srcH) return [];
      const workH = Math.max(1, Math.round(workW * srcH / srcW));
      if (candCanvas.width !== workW || candCanvas.height !== workH) {
        candCanvas.width = workW;
        candCanvas.height = workH;
      }
      try {
        candCtx.drawImage(srcCanvas, 0, 0, workW, workH);
        const data = candCtx.getImageData(0, 0, workW, workH).data;
        return root.StudioVision.detectSkinBlobsRgba(data, workW, workH);
      } catch (_) {
        return [];
      }
    }

    function findMotionPeaks(srcCanvas, workW) {
      const srcW = srcCanvas.width;
      const srcH = srcCanvas.height;
      if (!srcW || !srcH) return [];
      const workH = Math.max(1, Math.round(workW * srcH / srcW));
      if (candCanvas.width !== workW || candCanvas.height !== workH) {
        candCanvas.width = workW;
        candCanvas.height = workH;
      }
      if (motionPrevCanvas.width !== workW || motionPrevCanvas.height !== workH) {
        motionPrevCanvas.width = workW;
        motionPrevCanvas.height = workH;
      }
      try {
        candCtx.drawImage(srcCanvas, 0, 0, workW, workH);
      } catch (_) {
        return [];
      }
      if (!motionPrevReady) {
        try {
          motionPrevCtx.drawImage(candCanvas, 0, 0);
          motionPrevReady = true;
        } catch (_) {}
        return [];
      }
      let peaksOut = [];
      try {
        const cur = candCtx.getImageData(0, 0, workW, workH).data;
        const prev = motionPrevCtx.getImageData(0, 0, workW, workH).data;
        peaksOut = root.StudioVision.detectMotionPeaksRgba(cur, prev, workW, workH);
        motionPrevCtx.drawImage(candCanvas, 0, 0);
        motionPrevReady = true;
      } catch (_) {
        return [];
      }
      return peaksOut;
    }

    function probeCandidate(cand, scale) {
      const video = state.video;
      if (!state.roiLandmarker || !video || !video.videoWidth || !video.videoHeight) return null;
      const frameW = video.videoWidth;
      const frameH = video.videoHeight;
      const bw = Math.max((cand.x1 - cand.x0) * frameW, 16);
      const bh = Math.max((cand.y1 - cand.y0) * frameH, 16);
      const side = Math.max(bw, bh) * scale;
      const cx = cand.cx * frameW;
      const cy = cand.cy * frameH;
      const sw = Math.max(8, Math.min(frameW, side));
      const sh = Math.max(8, Math.min(frameH, side));
      const sx = Math.max(0, Math.min(frameW - sw, cx - sw / 2));
      const sy = Math.max(0, Math.min(frameH - sh, cy - sh / 2));
      const found = detectInRoi(sx, sy, sw, sh, nextMpegTs());
      if (!found) return null;
      const remapped = remapLandmarksToFullFrame(found.lms, found.rect);
      if (remapped.length < 10) return null;
      return { lms: remapped, handed: found.handed };
    }

    function scanGridForHand(ts) {
      const video = state.video;
      if (!ROI_GRID_SCAN || !state.roiLandmarker) return null;
      if (!video || !video.videoWidth || !video.videoHeight) return null;

      if (candSourceCanvas.width !== video.videoWidth || candSourceCanvas.height !== video.videoHeight) {
        candSourceCanvas.width = video.videoWidth;
        candSourceCanvas.height = video.videoHeight;
      }
      try {
        candSourceCtx.drawImage(video, 0, 0, video.videoWidth, video.videoHeight);
      } catch (_) {
        return null;
      }
      const probeSource = candSourceCanvas;
      const candidates = [];

      const skinBlobs = findSkinBlobs(probeSource, ROI_CAND_WORK_W);
      for (const b of skinBlobs) {
        candidates.push({
          cx: b.cx, cy: b.cy, x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1,
          size: b.size, src: "skin",
        });
      }
      const peaks = findMotionPeaks(probeSource, ROI_CAND_WORK_W);
      for (const p of peaks) {
        candidates.push({
          cx: p.cx, cy: p.cy,
          x0: Math.max(0, p.cx - 0.12), y0: Math.max(0, p.cy - 0.12),
          x1: Math.min(1, p.cx + 0.12), y1: Math.min(1, p.cy + 0.12),
          size: 0, src: "motion",
        });
      }
      if (!candidates.length) return null;

      const merged = [];
      for (const c of candidates) {
        const dup = merged.some((m) => {
          const dx = (m.cx - c.cx) * (video.videoWidth || 1280);
          const dy = (m.cy - c.cy) * (video.videoHeight || 720);
          const dist = Math.hypot(dx, dy);
          const rad = Math.max(60, Math.max(
            (m.x1 - m.x0) * (video.videoWidth || 1280),
            (m.y1 - m.y0) * (video.videoHeight || 720)
          ) * 0.75);
          return dist < rad;
        });
        if (!dup) merged.push(c);
      }

      merged.sort((a, b) => (b.size - a.size) || ((b.src === "skin" ? 1 : 0) - (a.src === "skin" ? 1 : 0)));
      const limit = Math.min(merged.length, ROI_CAND_MAX);
      for (let i = 0; i < limit; i++) {
        const c = merged[i];
        for (let si = 0; si < ROI_CAND_PROBE_SCALES.length; si++) {
          const hit = probeCandidate(c, ROI_CAND_PROBE_SCALES[si], ts);
          if (hit) {
            roiCandHitCount += 1;
            return hit;
          }
        }
      }
      return null;
    }

    function slideWindowScan() {
      const video = state.video;
      if (!ROI_SLIDE_SCAN || !state.roiLandmarker) return null;
      if (!video || !video.videoWidth || !video.videoHeight) return null;

      const frameW = video.videoWidth;
      const frameH = video.videoHeight;
      const tile = ROI_SLIDE_TILE;
      const stride = ROI_SLIDE_STRIDE;
      const cols = Math.max(1, Math.ceil((frameW - tile) / stride) + 1);
      const rows = Math.max(1, Math.ceil((frameH - tile) / stride) + 1);
      const scanStart = performance.now();

      for (let r = 0; r < ROI_SLIDE_ROWS_PER_FRAME; r++) {
        const row = roiSlideRow % rows;
        const y = Math.min(Math.max(0, row * stride), Math.max(0, frameH - tile));
        for (let c = roiSlideCol; c < cols; c++) {
          const x = Math.min(Math.max(0, c * stride), Math.max(0, frameW - tile));
          const found = detectInRoi(x, y, tile, tile, nextMpegTs());
          if (found) {
            const remapped = remapLandmarksToFullFrame(found.lms, found.rect);
            if (remapped.length >= 10) {
              roiCandHitCount += 1;
              roiSlideCol = 0;
              roiSlideRow = (row + 1) % rows;
              return { lms: remapped, handed: found.handed };
            }
          }
          if ((performance.now() - scanStart) >= ROI_SLIDE_BUDGET_MS && (c + 1) < cols) {
            roiSlideCol = c + 1;
            return null;
          }
        }
        roiSlideCol = 0;
        roiSlideRow = (row + 1) % rows;
      }
      return null;
    }

    function roiTrackInterval() {
      if (roiTrackMissCount <= 0) return ROI_TRACK_SEARCH_EVERY;
      const step = Math.min(roiTrackMissCount, 4);
      return Math.min(ROI_TRACK_SEARCH_EVERY * Math.pow(2, step - 1), ROI_TRACK_BACKOFF_MAX);
    }

    function searchHandInTrackedRoi(side, ts, scaleIdx) {
      const video = state.video;
      if (!ROI_TRACK_SEARCH || !state.roiLandmarker) return null;
      if (!video || !video.videoWidth || !video.videoHeight) return null;
      const box = roiLastBox[side];
      if (!box) return null;
      const age = studio.trackingTime() - roiLastBoxTs[side];
      if (age > ROI_TRACK_MAX_AGE_MS) return null;

      const frameW = video.videoWidth;
      const frameH = video.videoHeight;
      const cx = (box.minX + box.maxX) * 0.5 * frameW;
      const cy = (box.minY + box.maxY) * 0.5 * frameH;
      const baseW = (box.maxX - box.minX) * frameW;
      const baseH = (box.maxY - box.minY) * frameH;
      const baseSide = Math.max(baseW, baseH, 24);
      const lostSec = Math.min(age / 1000, 3);
      const grow = Math.min(ROI_TRACK_GROW + lostSec * 0.35, 2.6);

      const scales = [1.0, 1.7, 2.8];
      const idx = (typeof scaleIdx === "number" && scaleIdx >= 0 && scaleIdx < scales.length) ? scaleIdx : 0;
      const half = baseSide * grow * scales[idx] / 2;
      const sw = Math.max(8, Math.min(frameW, half * 2));
      const sh = Math.max(8, Math.min(frameH, half * 2));
      const sx = Math.max(0, Math.min(frameW - sw, cx - sw / 2));
      const sy = Math.max(0, Math.min(frameH - sh, cy - sh / 2));

      const found = detectInRoi(sx, sy, sw, sh, nextMpegTs());
      if (!found) return null;
      const remapped = remapLandmarksToFullFrame(found.lms, found.rect);
      if (remapped.length < 10) return null;
      roiRefineCount += 1;
      return { lms: remapped, handed: found.handed };
    }

    /** Run stages 2..5 of the far-field ROI cascade in place on (frameLms, rawHanded). */
    function runRoiCascade(frameLms, rawHanded, frameWorldLms=[]) {
      const roiFlags = [];
      if (!roiIsEnabled()) return roiFlags;

      // 第 2 级：仅对整帧检出的小手做 ROI 精修
      if (frameLms.length) {
        roiHandSeenFrames = Math.min(roiHandSeenFrames + 1, ROI_MIN_ASPECT_SAMPLES);
        if (roiHandSeenFrames >= ROI_MIN_ASPECT_SAMPLES) {
          try {
            const refinedFlags = applyRoiRefinement({ multiHandLandmarks: frameLms }, nextMpegTs());
            for (let i = 0; i < frameLms.length; i++) {
              if (refinedFlags[i]) roiFlags[i] = true;
            }
          } catch (_) {}
        }
      } else {
        roiHandSeenFrames = 0;
      }

      // 第 3 级：追踪式 ROI 搜索
      const video = state.video;
      const hunt = dom.classroomMode?.checked && (state.replayFrame || state.controlConfig.enabled)
        && state.roiLandmarker && !state.isRecordBusy
        && video && video.videoWidth > 0 && video.videoHeight > 0
        ? state.classroom.recovery(frameLms, studio.trackingTime(), video.videoWidth, video.videoHeight)
        : null;
      if (hunt) {
        const hit = detectInRoi(...hunt.rect, nextMpegTs(), hunt.x, hunt.y, {
          allowLift: true,
          matchFn: hunt.near,
        });
        if (hit && hit.lms.length === 21 && hit.handed.score >= 0.40) {
          const lm = remapLandmarksToFullFrame(hit.lms, hit.rect);
          const slot = root.ClassroomGate.recoverySlot(hunt, frameLms, lm, state.classroom.owner);
          if (slot >= 0) {
            frameLms[slot] = lm;
            rawHanded[slot] = hit.handed;
            // Never reuse another person's world landmarks after replacing a slot.
            frameWorldLms[slot] = null;
            // Mark as classroom-verified recovery so throttled cold/peer probes pass directly to ClassroomGate.
            roiFlags[slot] = "classroom";
            state.recovered++;
          }
        }
      }
      if (!hunt && !frameLms.length && ROI_TRACK_SEARCH && (roiLastBox.Left || roiLastBox.Right)) {
        try {
          roiTrackFrame += 1;
          if (!dom.classroomMode?.checked && roiTrackHoldLms && roiTrackHoldCount > 0) {
            roiTrackHoldCount -= 1;
            frameLms.push(roiTrackHoldLms);
            rawHanded.push(roiTrackHoldHanded || { label: roiTrackedSide || "Right", score: 0.5 });
            roiFlags.push(true);
            roiTrackHits += 1;
            const bbH = handBoundingBox(roiTrackHoldLms);
            if (bbH && roiTrackedSide) {
              roiLastBox[roiTrackedSide] = bbH;
              roiLastBoxTs[roiTrackedSide] = studio.trackingTime();
            }
          } else if (roiTrackFrame % roiTrackInterval() === 0) {
            const sides = ["Right", "Left"].sort((a, b) => {
              const ta = roiLastBoxTs[a] || 0;
              const tb = roiLastBoxTs[b] || 0;
              if (roiLastBox[a] && !roiLastBox[b]) return -1;
              if (!roiLastBox[a] && roiLastBox[b]) return 1;
              return tb - ta;
            });
            let found = null;
            let foundSide = null;
            let foundScale = roiTrackScaleIdx;
            for (const side of sides) {
              if (!roiLastBox[side]) continue;
              const r = searchHandInTrackedRoi(side, nextMpegTs(), roiTrackScaleIdx);
              if (r) { found = r; foundSide = side; break; }
              if (roiTrackFrame % ROI_TRACK_ESCALE_EVERY === 0 && roiTrackScaleIdx < 2) {
                const nextScale = roiTrackScaleIdx + 1;
                const r2 = searchHandInTrackedRoi(side, nextMpegTs(), nextScale);
                if (r2) { found = r2; foundSide = side; foundScale = nextScale; break; }
              }
            }
            if (found) {
              const handedObj = found.handed || { label: foundSide, score: 0.5 };
              frameLms.push(found.lms);
              rawHanded.push(handedObj);
              roiFlags.push(true);
              roiTrackHits += 1;
              roiTrackedSide = foundSide;
              roiTrackSideIdx = foundSide === "Left" ? 1 : 0;
              roiTrackScaleIdx = foundScale;
              roiTrackHoldLms = found.lms;
              roiTrackHoldHanded = handedObj;
              roiTrackHoldCount = ROI_TRACK_HOLD_FRAMES;
              roiTrackMissCount = 0;
              roiTrackLastHitTs = studio.trackingTime();
            } else {
              roiTrackHits = 0;
              roiTrackedSide = null;
              roiTrackHoldLms = null;
              roiTrackHoldHanded = null;
              roiTrackHoldCount = 0;
              roiTrackMissCount += 1;
              if (roiTrackLastHitTs && (studio.trackingTime() - roiTrackLastHitTs) > ROI_TRACK_MAX_MISS_MS) {
                roiLastBox.Left = null;
                roiLastBox.Right = null;
                roiTrackLastHitTs = 0;
                roiTrackMissCount = 0;
              }
            }
          }
        } catch (_) {}
      }

      // 第 4 级：冷启动候选扫描（肤色 + 运动）
      if (!frameLms.length && ROI_GRID_SCAN) {
        try {
          const now = studio.trackingTime();
          if (!roiNoHandSince) roiNoHandSince = now;
          const waitedMs = now - roiNoHandSince;
          const gridInterval = Math.min(
            ROI_GRID_INTERVAL_MS * Math.pow(2, Math.min(roiGridMissCount, 3)),
            ROI_GRID_BACKOFF_MAX_MS
          );
          if (waitedMs > ROI_GRID_WAIT_MS && (now - roiGridLastScanTs) > gridInterval) {
            roiGridLastScanTs = now;
            const found = scanGridForHand(nextMpegTs());
            if (found && found.lms && found.lms.length >= 10) {
              roiGridMissCount = 0;
              roiSlideMissCount = 0;
              frameLms.push(found.lms);
              rawHanded.push(found.handed || { label: "Right", score: 0.5 });
              roiFlags.push(true);
              roiRefineCount += 1;
            } else {
              roiGridMissCount += 1;
            }
          }
        } catch (_) {}
      }

      // 第 5 级：滑动窗口扫描（14ms 单帧预算）
      if (!frameLms.length && ROI_SLIDE_SCAN && roiGridMissCount >= 2) {
        try {
          const now = studio.trackingTime();
          const slideInterval = Math.min(
            ROI_SLIDE_INTERVAL_MS * Math.pow(2, Math.min(Math.floor(roiSlideMissCount / 7), 2)),
            ROI_SLIDE_BACKOFF_MAX_MS
          );
          if ((now - roiSlideLastTs) >= slideInterval) {
            roiSlideLastTs = now;
            const found = slideWindowScan(nextMpegTs());
            if (found && found.lms && found.lms.length >= 10) {
              roiGridMissCount = 0;
              roiSlideMissCount = 0;
              frameLms.push(found.lms);
              rawHanded.push(found.handed || { label: "Right", score: 0.5 });
              roiFlags.push(true);
              roiRefineCount += 1;
            } else {
              roiSlideMissCount += 1;
            }
          }
        } catch (_) {}
      }

      // 记录每只手的最后已知手位框
      if (frameLms.length) {
        roiNoHandSince = 0;
        roiGridMissCount = 0;
        roiSlideMissCount = 0;
        if (!roiFlags.some(Boolean) || roiTrackHoldCount <= 0) {
          roiTrackHoldLms = null;
          roiTrackHoldHanded = null;
          roiTrackHoldCount = 0;
        }
        for (let i = 0; i < frameLms.length; i++) {
          const bb = handBoundingBox(frameLms[i]);
          if (!bb) continue;
          const normH = normalizeHandedEntry(rawHanded[i], "Right", 0.5);
          const side = normH.label === "Left" ? "Left" : "Right";
          let key;
          if (rawHanded.length === 2) {
            key = side;
          } else if (roiTrackedSide && roiLastBox[roiTrackedSide]) {
            key = roiTrackedSide;
          } else {
            let bestKey = null;
            let bestAge = Infinity;
            for (const k of ["Left", "Right"]) {
              if (!roiLastBox[k]) continue;
              const age = studio.trackingTime() - roiLastBoxTs[k];
              if (age < bestAge) { bestAge = age; bestKey = k; }
            }
            if (bestKey && bestAge < ROI_TRACK_MAX_AGE_MS) {
              key = bestKey;
            } else {
              key = palmCenter(frameLms[i]).cx < 0.5 ? "Left" : "Right";
            }
          }
          roiLastBox[key] = bb;
          roiLastBoxTs[key] = studio.trackingTime();
        }
      }
      return roiFlags;
    }

    function onHandResults(results) {
      if (!state.running) return;
      const now = studio.trackingTime();
      const lms = results.multiHandLandmarks || [];
      const worldLms = results.multiWorldLandmarks || [];
      const handed = results.multiHandedness || [];
      const roiFlags = results.roiFlags || [];
      dom.ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);

      if (state.controlConfig.enabled && !dom.classroomMode.checked && !state.isRecordBusy) {
        studio.ws.drawActiveZoneGuide();
      }

      if (state.cachedFaceBoxes.length > 0 && (now - state.cachedFaceTs) > FACE_CACHE_TTL_MS) {
        state.cachedFaceBoxes = [];
      }
      const candidates = [];
      for (let i = 0; i < lms.length; i++) {
        const lm = lms[i];
        const info = handed[i] || {};
        const score = typeof info.score === "number" ? info.score : 0.0;
        let rawSide = info.label === "Left" ? "Left" : "Right";
        if (dom.swapHandsEl && dom.swapHandsEl.checked) rawSide = rawSide === "Left" ? "Right" : "Left";

        const center = palmCenter(lm);
        const aliveL = state.handTrack.Left && (now - state.handTrack.Left.ts) <= TRACK_MAX_AGE_MS;
        const aliveR = state.handTrack.Right && (now - state.handTrack.Right.ts) <= TRACK_MAX_AGE_MS;
        const inFace = isHandInFaceRegion(lm, center);

        if (inFace) {
          const fromOutsideL = aliveL && state.handTrack.Left.outsideFaceConfirmed && dist2D(center, state.handTrack.Left) < FACE_ENTRY_ALLOW_DIST;
          const fromOutsideR = aliveR && state.handTrack.Right.outsideFaceConfirmed && dist2D(center, state.handTrack.Right) < FACE_ENTRY_ALLOW_DIST;
          if (!fromOutsideL && !fromOutsideR) continue;
        }

        const nearExisting =
          (aliveL && dist2D(center, state.handTrack.Left) < PLAUSIBLE_TRACK_DIST) ||
          (aliveR && dist2D(center, state.handTrack.Right) < PLAUSIBLE_TRACK_DIST);
        const relaxed = Boolean(roiFlags && roiFlags[i]);
        const classroomRecovered = Boolean(roiFlags && roiFlags[i] === "classroom");

        if (!isPlausibleHand(lm, score, nearExisting, relaxed, dom.canvas.width, dom.canvas.height)) {
          continue;
        }
        candidates.push({
          lm,
          wlm: worldLms[i] || null,
          rawSide,
          score,
          cx: center.cx,
          cy: center.cy,
          inFace,
          roiFlag: relaxed,
          classroomRecovered,
        });
      }

      const assigned = resolveHandAssignments(candidates, now, state.handTrack);

      const seen = { Left: false, Right: false };
      const seenLms = { Left: null, Right: null };
      const handsBatch = {};
      const worldBatch = {};
      let recordTarget = null;

      for (const item of assigned) {
        if (item.flippedFrom) resetHand(item.flippedFrom);
        const side = item.side;
        const prevTrack = state.handTrack[side];
        state.handAppearStreak[side] = (item.wasTracked || item.classroomRecovered)
          ? HAND_CONFIRM_FRAMES
          : (item.roiFlag
              ? Math.min(HAND_CONFIRM_FRAMES, Math.max(state.handAppearStreak[side] + 1, HAND_CONFIRM_FRAMES - 1))
              : (state.handAppearStreak[side] + 1));
        state.handTrack[side] = {
          cx: item.cx,
          cy: item.cy,
          ts: now,
          createdAt: item.createdAt || (prevTrack && prevTrack.createdAt) || now,
          flipVotes: item.flipVotes || 0,
          outsideFaceConfirmed: Boolean((prevTrack && prevTrack.outsideFaceConfirmed) || (!item.inFace && state.handAppearStreak[side] >= HAND_CONFIRM_FRAMES)),
        };

        if (state.handAppearStreak[side] < HAND_CONFIRM_FRAMES) continue;

        seen[side] = true;
        seenLms[side] = item.lm;
        state.handMissFrames[side] = 0;

        if (!document.hidden) studio.ws.drawHandSkeleton(item.lm, side);

        const coords = item.lm.map((p) => [p.x, p.y, p.z]);
        if (!recordTarget) recordTarget = { side, coords };
        handsBatch[side] = coords;
        if (Array.isArray(item.wlm) && item.wlm.length === 21) {
          worldBatch[side] = item.wlm.map((p) => [p.x, p.y, p.z]);
        }
      }

      if (seen.Left && seen.Right && !document.hidden) {
        studio.ws.drawTwoHandZoomOverlay(seenLms.Left, seenLms.Right);
      }

      if (state.replayFrame) {
        const frame = state.replayFrame;
        frame.hands = root.classroomBatch(state.classroom, handsBatch, now, {
          classroomMode: Boolean(dom.classroomMode?.checked),
          controlEnabled: true,
          wsOpen: true,
          aspect: state.video.videoWidth / state.video.videoHeight || 1,
          faces: dom.antiFaceEl?.checked ? state.cachedFaceBoxes : [],
        }, (side) => {
          for (const key of side ? [side] : ["Left", "Right"]) {
            if (!frame.reset.includes(key)) frame.reset.push(key);
          }
        }) || {};
      } else {
        studio.ws.sendHandsBatch(handsBatch, worldBatch);
      }

      // 某只手离开画面：3 帧（~100ms）快速释放连续捏合指针，10 帧（~330ms）清空滑动窗口
      for (const side of ["Left", "Right"]) {
        if (!seen[side]) {
          if (!assigned.some((a) => a.side === side)) {
            state.handAppearStreak[side] = 0;
          }
          state.handMissFrames[side] += 1;
          if (state.handMissFrames[side] === 3) studio.ws.notifyHandLost(side);
          if (state.handMissFrames[side] === 10) resetHand(side);
        }
      }

      if (state.recording && recordTarget) {
        state.recordedFrames.push(recordTarget.coords);
        state.recordingSide = recordTarget.side === "Left" ? "左手" : "右手";
      }

      const found = [];
      if (seen.Left) found.push("左手");
      if (seen.Right) found.push("右手");
      if (dom.classroomMode?.checked && !state.isRecordBusy) {
        dom.camStatus.textContent = state.controlConfig.enabled ? state.classroom.status + " · " + state.video.videoWidth + "×" + state.video.videoHeight + " · 补检候选 " + state.recovered + " · 提亮 " + state.lifted : "操控已关闭（G）";
      } else if (found.length === 0) {
        dom.camStatus.textContent = "未检测到手部";
      } else {
        dom.camStatus.textContent = state.recording
          ? `● 正在录制 [${studio.labels.zhLabel(dom.labelInput.value, state.customGestureMap)}]（${state.recordingSide}，${state.recordedFrames.length} 帧）`
          : `已检测到：${found.join(" + ")}（各 21 关键点）`;
      }
    }

    return {
      palmCenter,
      dist2D,
      handBoundingBox,
      palmAspectRatio,
      normalizeHandedEntry,
      remapLandmarksToFullFrame,
      roiIsEnabled,
      nextMpegTs,
      isHandInFaceRegion,
      resetHand,
      resetRoiState,
      runRoiCascade,
      onHandResults,
      getStats: () => ({ roiRefineCount, roiCandHitCount, roiTrackHits, roiTrackSideIdx }),
    };
  }

  return {
    HAND_CONFIRM_FRAMES,
    ROI_MIN_PALM_RATIO,
    palmCenter,
    dist2D,
    handBoundingBox,
    palmAspectRatio,
    normalizeHandedEntry,
    remapLandmarksToFullFrame,
    isPlausibleHand,
    resolveHandAssignments,
    create,
  };
});
