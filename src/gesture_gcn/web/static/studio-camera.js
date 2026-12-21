/**
 * studio-camera.js — Camera enumeration & selection, MediaPipe HandLandmarker &
 * BlazeFace lifecycle, adaptive dark/backlight enhancement, background timer worker,
 * MediaStreamTrackProcessor frame pump, Picture-in-Picture, and main frame loop.
 */
(function (root, factory) {
  const api = factory(root);
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.StudioCamera = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function (root) {
  "use strict";

  const FRAME_INTERVAL_MS = 33;    // ~30 FPS fallback timer aligned with 30fps cameras
  const FAST_YIELD_MS = 6;
  const HEAVY_YIELD_MS = 18;
  const MAX_PROC_WIDTH_FAST = 320;
  const MAX_PROC_WIDTH_HQ = 480;

  // Worker 每次只交付一帧。主线程处理完成后再拉取最新帧，避免推理慢时排队。
  const FRAME_PUMP_SRC = `
    let reader = null;
    self.onmessage = async (ev) => {
      const data = ev.data || {};
      try {
        if (data.cmd === "stop") {
          if (reader) await reader.cancel();
          return;
        }
        if (data.readable) reader = data.readable.getReader();
        if (!reader) return;
        const { value: frame, done } = await reader.read();
        if (done) {
          self.postMessage({ error: "帧读取已结束" });
          return;
        }
        const capturedAt = Date.now();
        try {
          const bitmap = await createImageBitmap(frame);
          self.postMessage({ bitmap, capturedAt }, [bitmap]);
        } finally {
          frame.close();
        }
      } catch (err) {
        self.postMessage({ error: String((err && err.message) || err) });
      }
    };
  `;

  function create(studio) {
    const { dom, state, labels } = studio;
    const { sleep, withTimeout } = studio;

    const procCanvas = document.createElement("canvas");
    const procCtx = procCanvas.getContext("2d", { willReadFrequently: false });
    const meterCanvas = document.createElement("canvas");
    meterCanvas.width = 32;
    meterCanvas.height = 24;
    const meterCtx = meterCanvas.getContext("2d", { willReadFrequently: true });

    let enhanceFrameCounter = 0;
    let smoothBrightness = 1.0;
    let smoothContrast = 1.0;
    let loopTimer = null;
    let bgTimerWorker = null;
    let bgTimerSeq = 0;
    let bgTimerCb = null;

    const framePump = {
      worker: null,
      track: null,
      capturedAt: null,
      bitmap: null,
      active: false,
      sessionId: 0,
      error: null,
      frames: 0,
    };

    function updateAdaptiveLighting() {
      if (!dom.autoEnhanceEl || !dom.autoEnhanceEl.checked) {
        smoothBrightness = 1.0;
        smoothContrast = 1.0;
        return;
      }
      enhanceFrameCounter = (enhanceFrameCounter + 1) % 6;
      if (enhanceFrameCounter !== 1) return;
      try {
        meterCtx.drawImage(state.video, 0, 0, 32, 24);
        const data = meterCtx.getImageData(0, 0, 32, 24).data;
        const next = root.StudioVision.computeAdaptiveLighting(
          data,
          32,
          24,
          smoothBrightness,
          smoothContrast
        );
        smoothBrightness = next.brightness;
        smoothContrast = next.contrast;
      } catch (_) {}
    }

    function applyHandOptions() {
      const hq = dom.hqModeEl.checked;
      if (state.handLandmarker) {
        try {
          state.handLandmarker.setOptions({
            numHands: 2,
            minHandDetectionConfidence: hq ? 0.82 : 0.78,
            minHandPresenceConfidence: hq ? 0.78 : 0.74,
            minTrackingConfidence: hq ? 0.66 : 0.60,
          });
        } catch (err) {
          console.warn("HandLandmarker.setOptions warning:", err);
        }
        return;
      }
      if (!state.hands) return;
      state.hands.setOptions({
        maxNumHands: 2,
        modelComplexity: hq ? 1 : 0,
        minDetectionConfidence: hq ? 0.78 : 0.72,
        minTrackingConfidence: hq ? 0.68 : 0.62,
      });
    }

    function stopFramePump() {
      if (framePump.worker) {
        try { framePump.worker.postMessage({ cmd: "stop" }); } catch (_) {}
        try { framePump.worker.terminate(); } catch (_) {}
      }
      if (framePump.bitmap) {
        try { framePump.bitmap.close(); } catch (_) {}
      }
      if (framePump.track) framePump.track.stop();
      framePump.track = null;
      framePump.worker = null;
      framePump.bitmap = null;
      framePump.active = false;
      framePump.frames = 0;
    }

    function stopMediaStream() {
      stopFramePump();
      if (state.stream) {
        state.stream.getTracks().forEach((t) => {
          try { t.stop(); } catch (_) {}
        });
        state.stream = null;
      }
      try {
        state.video.pause();
        state.video.srcObject = null;
      } catch (_) {}
    }

    async function waitForVideoFrame(timeoutMs = 6000) {
      const video = state.video;
      if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) return;
      await withTimeout(
        new Promise((resolve, reject) => {
          const onReady = () => {
            if (video.videoWidth > 0 && video.videoHeight > 0) {
              cleanup();
              resolve();
            }
          };
          const onError = () => {
            cleanup();
            reject(new Error("视频流加载失败"));
          };
          const cleanup = () => {
            video.removeEventListener("loadeddata", onReady);
            video.removeEventListener("canplay", onReady);
            video.removeEventListener("resize", onReady);
            video.removeEventListener("error", onError);
          };
          video.addEventListener("loadeddata", onReady);
          video.addEventListener("canplay", onReady);
          video.addEventListener("resize", onReady);
          video.addEventListener("error", onError);
          onReady();
        }),
        timeoutMs,
        "摄像头打开超时（该设备可能未输出画面，请从下拉框切换其他物理摄像头）"
      );
    }

    async function requestCameraStream(deviceId) {
      const hd = { width: { ideal: 1280 }, height: { ideal: 720 } };
      const candidates = deviceId
        ? [
            { deviceId: { exact: deviceId }, ...hd },
            { deviceId: { exact: deviceId }, width: { ideal: 960 }, height: { ideal: 540 } },
            { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } },
            { deviceId: { exact: deviceId } },
          ]
        : [
            hd,
            { width: { ideal: 960 }, height: { ideal: 540 } },
            { width: { ideal: 640 }, height: { ideal: 480 } },
            true,
          ];

      let lastErr = null;
      if (dom.classroomMode?.checked) {
        const fullHD = { width: { ideal: 1920 }, height: { ideal: 1080 } };
        candidates.unshift(deviceId ? { deviceId: { exact: deviceId }, ...fullHD } : fullHD);
      }
      for (const videoConstraint of candidates) {
        try {
          return await withTimeout(
            navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false }),
            10000,
            "请求摄像头超时（摄像头可能被其他程序占用，或虚拟摄像头未启动）"
          );
        } catch (err) {
          lastErr = err;
          if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError" || err.name === "NotFoundError") {
            throw err;
          }
          await sleep(150);
        }
      }
      throw lastErr || new Error("无法打开摄像头");
    }

    async function refreshCameraList(preferReal = true) {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoInputs = devices.filter((d) => d.kind === "videoinput");
        const prevVal = dom.cameraSelect.value;
        dom.cameraSelect.innerHTML = "";

        if (videoInputs.length === 0) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.textContent = "未检测到摄像头";
          dom.cameraSelect.appendChild(opt);
          return [];
        }

        let firstRealId = "";
        videoInputs.forEach((dev, idx) => {
          const opt = document.createElement("option");
          opt.value = dev.deviceId;
          const label = dev.label || `摄像头 #${idx + 1}`;
          const isVirtual = labels.VIRTUAL_CAM_RE.test(label);
          opt.textContent = isVirtual ? `[虚拟/特殊] ${label}` : label;
          if (!isVirtual && !firstRealId) firstRealId = dev.deviceId;
          dom.cameraSelect.appendChild(opt);
        });

        if (prevVal && videoInputs.some((d) => d.deviceId === prevVal)) {
          dom.cameraSelect.value = prevVal;
        } else if (preferReal && firstRealId) {
          dom.cameraSelect.value = firstRealId;
        }
        return videoInputs;
      } catch (_) {
        return [];
      }
    }

    async function openSelectedCamera(deviceId, sessionId = state.activeSessionId) {
      const hadStream = Boolean(state.stream);
      stopMediaStream();
      if (hadStream) await sleep(150);
      if (sessionId !== state.activeSessionId) return false;

      const nextStream = await requestCameraStream(deviceId);
      if (sessionId !== state.activeSessionId) {
        nextStream.getTracks().forEach((t) => t.stop());
        return false;
      }

      state.stream = nextStream;
      state.video.srcObject = state.stream;
      try {
        await withTimeout(state.video.play(), 6000, "视频播放启动超时");
        await waitForVideoFrame(6000);
      } catch (err) {
        stopMediaStream();
        throw err;
      }

      if (sessionId !== state.activeSessionId) {
        stopMediaStream();
        return false;
      }

      dom.canvas.width = state.video.videoWidth || 640;
      dom.canvas.height = state.video.videoHeight || 480;
      if (state.running) startFramePump(sessionId);
      return true;
    }

    async function openBestAvailableCamera(preferredId, sessionId) {
      const cams = await refreshCameraList(!preferredId);
      const triedLabels = [];
      const orderedIds = [];
      const pushUnique = (id) => {
        if (id && !orderedIds.includes(id)) orderedIds.push(id);
      };
      if (preferredId) pushUnique(preferredId);
      cams.filter((d) => d.deviceId && !labels.VIRTUAL_CAM_RE.test(d.label || "")).forEach((d) => pushUnique(d.deviceId));
      cams.filter((d) => d.deviceId && labels.VIRTUAL_CAM_RE.test(d.label || "")).forEach((d) => pushUnique(d.deviceId));

      if (orderedIds.length === 0) {
        const probeStream = await requestCameraStream("");
        if (sessionId !== state.activeSessionId) {
          probeStream.getTracks().forEach((t) => t.stop());
          return { ok: false, skipped: [] };
        }
        const refreshed = await refreshCameraList(true);
        const probeTrack = probeStream.getVideoTracks()[0];
        const probeLabel = probeTrack ? probeTrack.label : "";
        const probeId = probeTrack ? probeTrack.getSettings().deviceId : "";

        if (labels.VIRTUAL_CAM_RE.test(probeLabel) && dom.cameraSelect.value && dom.cameraSelect.value !== probeId) {
          probeStream.getTracks().forEach((t) => t.stop());
          await sleep(200);
          return await openBestAvailableCamera(dom.cameraSelect.value, sessionId);
        }

        state.stream = probeStream;
        state.video.srcObject = state.stream;
        try {
          await withTimeout(state.video.play(), 6000, "视频播放启动超时");
          await waitForVideoFrame(6000);
        } catch (err) {
          stopMediaStream();
          throw err;
        }
        if (sessionId !== state.activeSessionId) {
          stopMediaStream();
          return { ok: false, skipped: [] };
        }
        dom.canvas.width = state.video.videoWidth || 640;
        dom.canvas.height = state.video.videoHeight || 480;
        if (probeId) dom.cameraSelect.value = probeId;
        if (refreshed.length === 0) throw new Error("未检测到可用摄像头");
        return { ok: true, skipped: [] };
      }

      let lastErr = null;
      for (const devId of orderedIds) {
        if (sessionId !== state.activeSessionId) return { ok: false, skipped: triedLabels };
        const dev = cams.find((d) => d.deviceId === devId);
        const devLabel = dev?.label || devId.slice(0, 8);
        try {
          studio.logMsg(`步骤 1/3：正在尝试打开摄像头 [${devLabel}]...`);
          const ok = await openSelectedCamera(devId, sessionId);
          if (!ok) return { ok: false, skipped: triedLabels };
          await refreshCameraList(false);
          const activeTrack = state.stream.getVideoTracks()[0];
          const activeId = activeTrack?.getSettings()?.deviceId || devId;
          dom.cameraSelect.value = activeId;
          return { ok: true, skipped: triedLabels };
        } catch (err) {
          lastErr = err;
          if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") throw err;
          triedLabels.push(`${devLabel} (${err.message})`);
          await sleep(200);
        }
      }

      try {
        studio.logMsg("步骤 1/3：指定摄像头均打开失败，正在尝试浏览器默认摄像头...");
        const ok = await openSelectedCamera("", sessionId);
        if (ok) {
          await refreshCameraList(false);
          const activeId = state.stream.getVideoTracks()[0]?.getSettings()?.deviceId;
          if (activeId) dom.cameraSelect.value = activeId;
          return { ok: true, skipped: triedLabels };
        }
      } catch (err) {
        lastErr = err;
      }

      const detail = triedLabels.length > 0 ? `；已尝试：${triedLabels.join(" / ")}` : "";
      const hint = "。常见原因：1) 摄像头正被其他网页标签页、微信、腾讯会议或 OBS 占用（请先关闭）；2) 笔记本键盘相机开关/物理遮挡关闭；3) Windows 设置 -> 隐私和安全性 -> 相机 未允许桌面应用访问。";
      throw new Error((lastErr ? lastErr.message : "无法打开任何摄像头") + detail + hint);
    }

    async function createHandLandmarker(vision, HandLandmarker, purpose) {
      const hq = dom.hqModeEl && dom.hqModeEl.checked;
      const isRoi = purpose === "roi";
      const makeOpts = (delegate) => ({
        baseOptions: {
          modelAssetPath: "/static/mediapipe/tasks/hand_landmarker.task",
          delegate,
        },
        runningMode: isRoi ? "IMAGE" : "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: isRoi ? 0.35 : (hq ? 0.82 : 0.78),
        minHandPresenceConfidence: isRoi ? 0.30 : (hq ? 0.78 : 0.74),
        minTrackingConfidence: isRoi ? 0.30 : (hq ? 0.66 : 0.60),
      });

      const label = isRoi ? "ROI" : "主检测";
      try {
        const inst = await withTimeout(
          HandLandmarker.createFromOptions(vision, makeOpts("GPU")),
          20000,
          `HandLandmarker ${label} GPU 初始化超时`
        );
        if (!isRoi) state.trackerEngineName = "新版 HandLandmarker (GPU)";
        return inst;
      } catch (gpuErr) {
        console.warn(`HandLandmarker ${label} GPU delegate unavailable, falling back to CPU:`, gpuErr);
        const inst = await withTimeout(
          HandLandmarker.createFromOptions(vision, makeOpts("CPU")),
          20000,
          `HandLandmarker ${label} CPU 初始化超时`
        );
        if (!isRoi) state.trackerEngineName = "新版 HandLandmarker (CPU)";
        return inst;
      }
    }

    async function ensureHandsReady() {
      if (state.handLandmarker || (state.hands && state.handsReady)) return;

      try {
        const visionMod = await withTimeout(
          import("/static/mediapipe/tasks/vision_bundle.mjs"),
          10000,
          "新版 HandLandmarker 脚本加载超时"
        );
        const { FilesetResolver, HandLandmarker, FaceDetector } = visionMod;
        const vision = await withTimeout(
          FilesetResolver.forVisionTasks("/static/mediapipe/tasks/wasm"),
          15000,
          "新版 HandLandmarker WASM 初始化超时"
        );

        state.handLandmarker = await createHandLandmarker(vision, HandLandmarker, "main");
        state.mpVisionFileset = vision;
        state.mpHandLandmarkerClass = HandLandmarker;

        if (!state.roiLandmarker) {
          try {
            state.roiLandmarker = await createHandLandmarker(vision, HandLandmarker, "roi");
          } catch (roiInitErr) {
            console.warn("ROI HandLandmarker init failed (ROI 精修将不可用):", roiInitErr);
            state.roiLandmarker = null;
          }
        }

        if (FaceDetector && !state.faceDetector) {
          try {
            state.faceDetector = await withTimeout(
              FaceDetector.createFromOptions(vision, {
                baseOptions: {
                  modelAssetPath: "/static/mediapipe/tasks/blaze_face_short_range.tflite",
                  delegate: "CPU",
                },
                runningMode: "VIDEO",
                minDetectionConfidence: 0.50,
              }),
              10000,
              "FaceDetector 初始化超时"
            );
            state.trackerEngineName += " + 防人脸误检";
          } catch (faceErr) {
            console.warn("Optional FaceDetector unavailable (run download_assets.py to enable):", faceErr);
            state.faceDetector = null;
          }
        }
        state.handsReady = true;
        return;
      } catch (tasksErr) {
        console.warn("Modern HandLandmarker unavailable, falling back to legacy @mediapipe/hands:", tasksErr);
        state.handLandmarker = null;
      }

      if (typeof root.Hands === "undefined") {
        throw new Error("本地手部追踪脚本未能加载（请先运行 python scripts/download_assets.py）");
      }
      if (!state.hands) {
        state.hands = new root.Hands({
          locateFile: (file) => `/static/mediapipe/hands/${file}`,
        });
        applyHandOptions();
        // 旧版 @mediapipe/hands 的 handedness.txt (0=Left, 1=Right) 按自拍镜像假设输出，
        // 与新版 HandLandmarker (0=Right, 1=Left) 相反；此处统一翻转为未镜像帧上的真实左右手。
        state.hands.onResults((results) => {
          const rawHanded = results.multiHandedness || [];
          studio.roi.onHandResults({
            ...results,
            multiHandedness: rawHanded.map((h) => ({
              ...h,
              label: h && h.label === "Left" ? "Right" : "Left",
            })),
          });
        });
      }
      if (!state.handsReady && typeof state.hands.initialize === "function") {
        await withTimeout(state.hands.initialize(), 20000, "本地手部追踪模型初始化超时");
        state.trackerEngineName = "旧版 MediaPipe Hands";
        state.handsReady = true;
      }
    }

    function initBgTimerWorker() {
      if (bgTimerWorker || typeof Worker === "undefined" || typeof Blob === "undefined") return;
      try {
        const workerSrc = `
          let tid = null;
          self.onmessage = (e) => {
            const d = e.data || {};
            if (d.cmd === "clear") {
              if (tid !== null) { clearTimeout(tid); tid = null; }
              return;
            }
            if (d.cmd === "schedule") {
              if (tid !== null) clearTimeout(tid);
              tid = setTimeout(() => { tid = null; self.postMessage({ seq: d.seq }); }, Math.max(0, d.delay || 0));
            }
          };
        `;
        const blobUrl = URL.createObjectURL(new Blob([workerSrc], { type: "application/javascript" }));
        bgTimerWorker = new Worker(blobUrl);
        URL.revokeObjectURL(blobUrl);
        bgTimerWorker.onmessage = (e) => {
          if (e.data && e.data.seq === bgTimerSeq && typeof bgTimerCb === "function") {
            const fn = bgTimerCb;
            bgTimerCb = null;
            fn();
          }
        };
        bgTimerWorker.onerror = () => { bgTimerWorker = null; };
      } catch (_) {
        bgTimerWorker = null;
      }
    }

    function clearNextFrameTimer() {
      bgTimerSeq += 1;
      bgTimerCb = null;
      if (bgTimerWorker) {
        try { bgTimerWorker.postMessage({ cmd: "clear" }); } catch (_) {}
      }
      if (loopTimer) {
        clearTimeout(loopTimer);
        loopTimer = null;
      }
    }

    function startFramePump(sessionId) {
      stopFramePump();
      framePump.error = null;
      if (typeof root.MediaStreamTrackProcessor !== "function" || !state.stream) return false;
      const src = state.stream.getVideoTracks()[0];
      if (!src) return false;
      let worker = null;
      try {
        const clone = src.clone();
        framePump.track = clone;
        const processor = new root.MediaStreamTrackProcessor({ track: clone, maxBufferSize: 1 });
        const readable = processor.readable;
        const blob = new Blob([FRAME_PUMP_SRC], { type: "text/javascript" });
        const url = URL.createObjectURL(blob);
        try { worker = new Worker(url); } finally { URL.revokeObjectURL(url); }
        const fallback = (message) => {
          if (framePump.worker !== worker) return;
          framePump.error = message;
          stopFramePump();
          if (state.running && sessionId === state.activeSessionId) scheduleNextFrame(sessionId, FAST_YIELD_MS);
        };
        worker.onmessage = async (ev) => {
          const data = ev.data || {};
          if (framePump.worker !== worker) {
            if (data.bitmap) data.bitmap.close();
            return;
          }
          if (data.error) return fallback(data.error);
          if (!data.bitmap) return;
          if (framePump.bitmap) {
            try { framePump.bitmap.close(); } catch (_) {}
          }
          framePump.bitmap = data.bitmap;
          framePump.capturedAt = data.capturedAt;
          framePump.frames += 1;
          try {
            if (!state.isProcessing && state.running && sessionId === state.activeSessionId) {
              // 流水线预取：loopFrame 首行同步取走 bitmap 后，Worker 立即并行解码下一帧
              const p = loopFrame(sessionId);
              if (framePump.worker === worker) worker.postMessage({ cmd: "next" });
              await p;
            } else if (framePump.worker === worker) {
              worker.postMessage({ cmd: "next" });
            }
          } catch (err) {
            fallback(String(err));
          }
        };
        worker.onerror = (err) => fallback((err && err.message) || "frame pump worker error");
        worker.postMessage({ readable }, [readable]);
      } catch (err) {
        framePump.error = String((err && err.message) || err);
        if (worker) worker.terminate();
        stopFramePump();
        return false;
      }
      framePump.worker = worker;
      framePump.active = true;
      framePump.sessionId = sessionId;
      return true;
    }

    root.__framePumpStats = () => ({
      active: framePump.active,
      frames: framePump.frames,
      error: framePump.error,
      hidden: document.visibilityState,
    });

    function scheduleNextFrame(sessionId, delayMs) {
      if (state.replayMode) return;
      if (!state.running || sessionId !== state.activeSessionId) return;
      if (framePump.active && framePump.sessionId === sessionId) return;
      clearNextFrameTimer();
      const seq = bgTimerSeq;
      if (bgTimerWorker) {
        bgTimerCb = () => loopFrame(sessionId);
        try {
          bgTimerWorker.postMessage({ cmd: "schedule", seq, delay: Math.max(0, Math.round(delayMs)) });
          return;
        } catch (_) {
          bgTimerWorker = null;
          bgTimerCb = null;
        }
      }
      loopTimer = setTimeout(() => loopFrame(sessionId), delayMs);
    }

    function isPipActive() {
      const video = state.video;
      if (document.pictureInPictureElement === video) return true;
      if (typeof video.webkitPresentationMode === "string" && video.webkitPresentationMode === "picture-in-picture") {
        return true;
      }
      return false;
    }

    function updatePipButtonUI() {
      const video = state.video;
      const supported =
        (document.pictureInPictureEnabled && typeof video.requestPictureInPicture === "function") ||
        typeof video.webkitSetPresentationMode === "function";
      if (!supported) {
        dom.btnPip.disabled = true;
        dom.btnPip.textContent = "画中画不可用";
        return;
      }
      dom.btnPip.disabled = !state.running;
      dom.btnPip.textContent = isPipActive() ? "退出画中画" : "画中画后台保活";
    }

    async function exitPipIfActive() {
      const video = state.video;
      try {
        if (document.pictureInPictureElement) {
          await document.exitPictureInPicture();
        } else if (typeof video.webkitSetPresentationMode === "function" && video.webkitPresentationMode === "picture-in-picture") {
          video.webkitSetPresentationMode("inline");
        }
      } catch (_) {}
      updatePipButtonUI();
    }

    async function loopFrame(sessionId) {
      if (!state.running || sessionId !== state.activeSessionId) return;
      const video = state.video;
      if (video.paused && state.stream && !state.switchingCamera) {
        video.play().catch(() => {});
      }
      const pumpFrame = framePump.active && framePump.sessionId === sessionId ? framePump.bitmap : null;
      if (state.switchingCamera || state.isProcessing || (!state.handLandmarker && !state.hands)) {
        scheduleNextFrame(sessionId, 80);
        return;
      }
      if (!pumpFrame && (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0 || (!state.replayMode && (video.paused || video.ended)))) {
        scheduleNextFrame(sessionId, 80);
        return;
      }
      state.processingFrameTs = pumpFrame ? framePump.capturedAt : Date.now();
      if (pumpFrame) framePump.bitmap = null;

      const srcW = pumpFrame ? pumpFrame.width : video.videoWidth;
      const srcH = pumpFrame ? pumpFrame.height : video.videoHeight;
      if (dom.canvas.width !== srcW || dom.canvas.height !== srcH) {
        dom.canvas.width = srcW;
        dom.canvas.height = srcH;
      }

      const maxProcWidth = (dom.classroomMode?.checked || (dom.hqModeEl && dom.hqModeEl.checked))
        ? MAX_PROC_WIDTH_HQ
        : MAX_PROC_WIDTH_FAST;
      const scale = Math.min(1, maxProcWidth / srcW);
      const pw = Math.max(160, Math.round(srcW * scale));
      const ph = Math.max(120, Math.round(srcH * scale));
      if (procCanvas.width !== pw || procCanvas.height !== ph) {
        procCanvas.width = pw;
        procCanvas.height = ph;
      }

      updateAdaptiveLighting();
      if (dom.autoEnhanceEl && dom.autoEnhanceEl.checked && (smoothBrightness > 1.03 || smoothContrast > 1.02)) {
        procCtx.filter = `brightness(${smoothBrightness.toFixed(2)}) contrast(${smoothContrast.toFixed(2)})`;
      } else {
        procCtx.filter = "none";
      }
      procCtx.drawImage(pumpFrame || video, 0, 0, pw, ph);
      if (pumpFrame) {
        try { pumpFrame.close(); } catch (_) {}
      }
      procCtx.filter = "none";

      const t0 = performance.now();
      state.isProcessing = true;
      try {
        if (state.handLandmarkerNeedsRebuild && !state.handLandmarkerRebuilding) {
          state.handLandmarkerRebuilding = true;
          state.handLandmarkerNeedsRebuild = false;
          try {
            if (state.handLandmarker && typeof state.handLandmarker.close === "function") {
              try { state.handLandmarker.close(); } catch (_) {}
            }
            state.handLandmarker = await createHandLandmarker(state.mpVisionFileset, state.mpHandLandmarkerClass, "main");
            if (state.roiLandmarker) {
              try { if (typeof state.roiLandmarker.close === "function") state.roiLandmarker.close(); } catch (_) {}
              state.roiLandmarker = null;
            }
            try {
              state.roiLandmarker = await createHandLandmarker(state.mpVisionFileset, state.mpHandLandmarkerClass, "roi");
            } catch (roiRebuildErr) {
              console.warn("ROI HandLandmarker rebuild failed:", roiRebuildErr);
              state.roiLandmarker = null;
            }
            state.roiTsCounter = 0;
            state.lastVideoTs = 0;
            studio.logMsg("手部追踪模型已自动重建（ROI 精修异常恢复）。");
          } catch (rebuildErr) {
            console.warn("HandLandmarker rebuild failed:", rebuildErr);
            state.handLandmarkerNeedsRebuild = true;
          } finally {
            state.handLandmarkerRebuilding = false;
          }
        }

        if (state.faceDetector && dom.antiFaceEl && dom.antiFaceEl.checked) {
          state.faceFrameCounter = (state.faceFrameCounter + 1) % 8;
          if (state.faceFrameCounter === 1) {
            try {
              const fts = Math.max(state.lastFaceTs + 1, Math.round(studio.trackingTime()));
              state.lastFaceTs = fts;
              const fRes = state.faceDetector.detectForVideo(procCanvas, fts);
              const dets = (fRes && fRes.detections) || [];
              state.cachedFaceBoxes = dets
                .filter((det) => det && det.boundingBox && det.boundingBox.width > 0 && det.boundingBox.height > 0)
                .map((det) => {
                  const bb = det.boundingBox;
                  const x0 = bb.originX / pw;
                  const y0 = bb.originY / ph;
                  const bw = bb.width / pw;
                  const bh = bb.height / ph;
                  return {
                    x0: x0 - bw * 0.14,
                    y0: y0 - bh * 0.12,
                    x1: x0 + bw * 1.14,
                    y1: y0 + bh * 1.28,
                  };
                });
              state.cachedFaceTs = studio.trackingTime();
            } catch (_) {}
          }
        }

        if (state.handLandmarker) {
          const ts = studio.roi.nextMpegTs();
          let res = null;
          try {
            res = state.handLandmarker.detectForVideo(procCanvas, ts);
          } catch (err) {
            console.warn("HandLandmarker detect failed, scheduling rebuild:", err);
            state.handLandmarkerNeedsRebuild = true;
          }
          if (!res) {
            state.consecutiveErrors = 0;
            const elapsed = performance.now() - t0;
            const minYield = elapsed >= 28 ? HEAVY_YIELD_MS : FAST_YIELD_MS;
            scheduleNextFrame(sessionId, Math.max(minYield, FRAME_INTERVAL_MS - elapsed));
            return;
          }
          const rawHanded = res.handednesses || res.handedness || [];
          const frameLms = res.landmarks || [];
          const frameWorldLms = res.worldLandmarks || [];
          const roiFlags = studio.roi.runRoiCascade(frameLms, rawHanded, frameWorldLms);

          studio.roi.onHandResults({
            multiHandLandmarks: frameLms,
            multiWorldLandmarks: frameWorldLms,
            multiHandedness: rawHanded.map((h) => {
              const top = Array.isArray(h) ? (h[0] || {}) : (h || {});
              return {
                label: top.categoryName || top.displayName || top.label || "Right",
                score: typeof top.score === "number" ? top.score : 0.0,
              };
            }),
            roiFlags,
          });
        } else {
          await withTimeout(state.hands.send({ image: procCanvas }), 8000, "手部追踪处理超时");
        }
        state.consecutiveErrors = 0;
      } catch (err) {
        if (state.replayMode) throw err;
        state.consecutiveErrors += 1;
        console.error("MediaPipe frame error:", err);
        if (state.consecutiveErrors >= 3) {
          dom.camStatus.textContent = "手部追踪异常";
          studio.logMsg("手部追踪出错: " + err.message + "（可点击停止后重试或切换摄像头）");
          stopSession("已因手部追踪错误自动停止: " + err.message);
          return;
        }
      } finally {
        state.isProcessing = false;
      }

      const elapsed = performance.now() - t0;
      const minYield = elapsed >= 28 ? HEAVY_YIELD_MS : FAST_YIELD_MS;
      const delay = Math.max(minYield, FRAME_INTERVAL_MS - elapsed);
      scheduleNextFrame(sessionId, delay);
    }

    function stopSession(message = "已停止实时识别。") {
      state.activeSessionId += 1;
      state.running = false;
      state.switchingCamera = false;
      state.isProcessing = false;
      clearNextFrameTimer();
      exitPipIfActive();
      stopMediaStream();
      studio.ws.resetInferenceAll();
      studio.ws.closeSockets();
      state.cachedFaceBoxes = [];
      state.cachedFaceTs = 0;
      state.faceFrameCounter = 0;
      studio.roi.resetRoiState();
      studio.ws.resetAllHandPanels();
      dom.ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);
      dom.btnStart.disabled = false;
      dom.btnStop.disabled = true;
      if (studio.train) studio.train.setRecordBtnsDisabled(true);
      updatePipButtonUI();
      dom.camStatus.textContent = "摄像头已停止";
      studio.logMsg(message);
    }

    function bindEvents() {
      dom.video.addEventListener("enterpictureinpicture", () => {
        updatePipButtonUI();
        studio.logMsg("已开启画中画后台保活：现在可全屏播放 Keynote / PPT，摄像头将在后台持续识别。");
      });
      dom.video.addEventListener("leavepictureinpicture", updatePipButtonUI);
      dom.video.addEventListener("webkitpresentationmodechanged", updatePipButtonUI);

      document.addEventListener("visibilitychange", () => {
        if (!state.running) return;
        if (!document.hidden && state.video.paused && state.stream) {
          state.video.play().catch(() => {});
        }
      });

      dom.btnRefreshCams.onclick = async () => {
        await refreshCameraList(false);
        studio.logMsg("已刷新摄像头列表。");
      };

      dom.cameraSelect.onchange = async () => {
        if (!state.running) return;
        const sessionId = state.activeSessionId;
        state.switchingCamera = true;
        dom.camStatus.textContent = "正在切换摄像头...";
        studio.logMsg("正在切换摄像头...");
        try {
          const ok = await openSelectedCamera(dom.cameraSelect.value, sessionId);
          if (!ok || sessionId !== state.activeSessionId) return;
          const name = dom.cameraSelect.options[dom.cameraSelect.selectedIndex]?.textContent || "";
          dom.camStatus.textContent = "摄像头已切换";
          studio.logMsg(`已切换摄像头：${name}`);
        } catch (err) {
          dom.camStatus.textContent = "切换失败";
          studio.logMsg("切换摄像头失败: " + err.message);
        } finally {
          state.switchingCamera = false;
        }
      };

      dom.btnStart.onclick = async () => {
        const sessionId = ++state.activeSessionId;
        dom.btnStart.disabled = true;
        dom.btnStop.disabled = false;
        if (studio.train) studio.train.setRecordBtnsDisabled(true);
        state.consecutiveErrors = 0;

        try {
          if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            throw new Error("浏览器禁止当前地址访问摄像头，请务必使用 http://localhost:8000 打开页面（不要用局域网 IP）");
          }
          dom.camStatus.textContent = "正在开启摄像头...";
          studio.logMsg("步骤 1/3：正在请求摄像头权限并打开画面...");

          const openResult = await openBestAvailableCamera(dom.cameraSelect.value, sessionId);
          if (!openResult.ok || sessionId !== state.activeSessionId) return;

          dom.camStatus.textContent = "正在加载手部追踪模型...";
          studio.logMsg("步骤 2/3：摄像头已开启，正在加载手部追踪模型（首次约需数秒）...");
          await ensureHandsReady();
          if (sessionId !== state.activeSessionId) return;

          dom.camStatus.textContent = "正在连接后端推理...";
          studio.logMsg("步骤 3/3：正在连接后端推理模型...");
          studio.ws.connectWS();

          initBgTimerWorker();
          state.running = true;
          if (studio.train) studio.train.setRecordBtnsDisabled(false);
          updatePipButtonUI();
          const activeName = state.stream.getVideoTracks()[0]?.label || "默认摄像头";
          const camCount = dom.cameraSelect.options.length;
          const skipNote = openResult.skipped.length > 0 ? "（已自动跳过不可用设备）" : "";
          const engineNote = state.trackerEngineName ? ` | 引擎: ${state.trackerEngineName}` : "";
          const pumpOn = startFramePump(sessionId);
          const bgNote = pumpOn
            ? " | 已启用摄像头帧驱动"
            : (bgTimerWorker ? " | 后台防降频已启用" : "");
          dom.camStatus.textContent = "已启动，等待手部进入画面";
          studio.logMsg(`已启用 [${activeName}]${skipNote}${engineNote}${bgNote}，正在实时识别（共检测到 ${camCount} 个摄像头）...`);
          scheduleNextFrame(sessionId, FAST_YIELD_MS);
        } catch (err) {
          if (sessionId !== state.activeSessionId) return;
          stopSession("启动失败: " + err.message);
        }
      };

      dom.btnPip.onclick = async () => {
        if (!state.running || !state.stream) return;
        const video = state.video;
        try {
          if (isPipActive()) {
            await exitPipIfActive();
            studio.logMsg("已退出画中画悬浮窗。");
            return;
          }
          if (document.pictureInPictureEnabled && typeof video.requestPictureInPicture === "function") {
            await video.requestPictureInPicture();
          } else if (typeof video.webkitSetPresentationMode === "function") {
            video.webkitSetPresentationMode("picture-in-picture");
          } else {
            studio.logMsg("当前浏览器不支持画中画，请使用 Chrome / Edge 并保持窗口可见。");
          }
        } catch (err) {
          studio.logMsg("画中画切换失败: " + err.message);
        } finally {
          updatePipButtonUI();
        }
      };

      dom.btnStop.onclick = () => stopSession("已停止实时识别。");

      dom.btnReset.onclick = () => {
        if (state.ws && state.ws.readyState === WebSocket.OPEN) {
          studio.ws.resetInferenceAll();
          studio.ws.resetAllHandPanels();
          studio.logMsg("已重置后端滑动窗口与平滑状态。");
        }
      };
    }

    return {
      bindEvents,
      applyHandOptions,
      refreshCameraList,
      openSelectedCamera,
      openBestAvailableCamera,
      ensureHandsReady,
      initBgTimerWorker,
      clearNextFrameTimer,
      startFramePump,
      stopFramePump,
      scheduleNextFrame,
      isPipActive,
      updatePipButtonUI,
      exitPipIfActive,
      loopFrame,
      stopSession,
    };
  }

  return {
    FRAME_INTERVAL_MS,
    FRAME_PUMP_SRC,
    create,
  };
});
