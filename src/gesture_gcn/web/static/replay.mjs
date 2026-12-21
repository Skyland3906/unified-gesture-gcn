import {
  REPLAY_PRESETS,
  buildRealClips,
  comparePresets,
  score,
  stats,
  validate
} from "./replay-score.mjs";

const $ = id => document.getElementById(id);
const clip = $("clip");
const labels = new Map();
const sec = ms => (ms / 1000).toFixed(3);
let file, duration = 0, segments = [], report, recorder, controller;
let cachedKey = "", cachedBatches = null, cachedTracking = null, cachedExtractTimes = null;

for (const p of REPLAY_PRESETS) $("preset").add(new Option(p.title, p.id));

function status(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}
function lock(busy) {
  $("open").disabled = $("record").disabled = busy;
  for (const id of ["save", "back", "next", "run", "compare", "classroomReplay", "preset", "editor"])
    $(id).disabled = busy || !duration;
  $("export").disabled = busy || !report;
  const gatedCache = Boolean(cachedTracking?.classroom);
  $("exportClips").disabled = busy || !cachedBatches?.length || gatedCache;
  $("exportClips").title = gatedCache
    ? "课堂门控会过滤未唤醒片段并平滑关键点；如需导出原始实录集，请先取消勾选「课堂门控」再评测"
    : "";
  clip.controls = !busy && !!duration;
  clip.inert = busy;
}
function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
function saveJSON(data, suffix) {
  download(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}), file.name + suffix);
}
function clock() {
  $("clock").textContent = sec(Math.round(clip.currentTime * 1000)) + " / " + sec(duration) + " 秒";
}
clip.ontimeupdate = () => { if (!clip.srcObject) clock(); };
function frameTimestamp() {
  const frame = new VideoFrame(clip);
  const ms = Math.round(frame.timestamp / 1000);
  frame.close();
  return ms;
}
function wait(target, event, signal, timeout = 15000) {
  return new Promise((resolve, reject) => {
    const listeners = new AbortController();
    const finish = (fn, value) => {
      clearTimeout(timer);
      listeners.abort();
      fn(value);
    };
    const timer = setTimeout(() => finish(reject, Error("等待" + event + "超时")), timeout);
    const options = {signal: listeners.signal};
    target.addEventListener(event, e => finish(resolve, e), options);
    for (const name of ["error", "close"])
      target.addEventListener(name, () => finish(reject, Error("无法读取视频或连接评测服务")), options);
    signal?.addEventListener("abort", () => finish(reject, signal.reason), options);
  });
}
async function seek(time, signal) {
  if (clip.currentTime === time && !clip.seeking && clip.readyState >= 2) return;
  const ready = wait(clip, "seeked", signal);
  clip.currentTime = time;
  await ready;
}
function clearReport() {
  report = null;
  $("export").disabled = true;
  $("log").hidden = $("compareBox").hidden = true;
  $("metrics").replaceChildren();
  $("details").textContent = "";
  $("events").replaceChildren();
  $("compareRows").replaceChildren();
  drawRows();
}
async function loadVideo(source) {
  lock(true);
  if (clip.src) URL.revokeObjectURL(clip.src);
  file = source;
  duration = 0;
  segments = [];
  cachedKey = "";
  cachedBatches = null;
  cachedTracking = null;
  cachedExtractTimes = null;
  clearReport();
  $("empty").hidden = true;
  try {
    clip.src = URL.createObjectURL(file);
    await wait(clip, "loadeddata");
    // Some MediaRecorder WebM files omit the duration until the end is sought.
    if (!Number.isFinite(clip.duration)) await seek(1e8);
    if (!Number.isFinite(clip.duration) || !clip.videoWidth || clip.duration <= 0)
      throw Error("无法读取时长，请换用可定位的视频");
    await seek(0);
    duration = Math.ceil(clip.duration * 1000);
    $("start").value = 0;
    $("end").value = sec(duration);
    clock();
    status(file.name + " · 可标注动作、单跑评测或做 A/B 预设对比");
  } catch (e) {
    $("empty").hidden = false;
    status(e.message, true);
  } finally { lock(false); }
}
$("open").onclick = () => $("file").click();
$("file").onchange = e => {
  const source = e.target.files[0];
  e.target.value = "";
  if (source) loadVideo(source);
};
$("save").onclick = () => download(file, file.name);
$("stop").onclick = () => {
  if (recorder?.state === "recording") recorder.stop();
};
$("record").onclick = async () => {
  lock(true);
  clip.pause();
  let stream, timer;
  try {
    if (!navigator.mediaDevices || !window.MediaRecorder)
      throw Error("请使用 localhost 或 HTTPS 下的 Chrome 录制，也可以直接导入视频");
    status("正在请求摄像头权限…");
    stream = await navigator.mediaDevices.getUserMedia({
      video: {width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 30}}, audio: false
    });
    recorder = new MediaRecorder(stream);
    const chunks = [];
    recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    clip.srcObject = stream;
    $("empty").hidden = true;
    await clip.play();
    const start = performance.now();
    $("record").hidden = true;
    $("stop").hidden = false;
    status("正在录制 · 请依次做手势");
    timer = setInterval(() => {
      $("clock").textContent = "录制中 " + ((performance.now() - start) / 1000).toFixed(1) + " 秒";
    }, 100);
    await new Promise((resolve, reject) => {
      recorder.onstop = resolve;
      recorder.onerror = () => reject(Error("录制异常"));
      recorder.start();
    });
    if (!chunks.length) throw Error("未录到画面，请重试");
    const type = chunks[0].type || recorder.mimeType;
    const name = "gestures-" + Date.now() + (type.includes("mp4") ? ".mp4" : ".webm");
    stream.getTracks().forEach(track => track.stop());
    clip.srcObject = null;
    clearInterval(timer);
    await loadVideo(new File(chunks, name, {type}));
  } catch (e) {
    status("录制失败 · " + e.message, true);
    clip.srcObject = null;
    $("empty").hidden = !!duration;
  } finally {
    clearInterval(timer);
    stream?.getTracks().forEach(track => track.stop());
    $("record").hidden = false;
    $("stop").hidden = true;
    lock(false);
  }
};
window.addEventListener("pagehide", () => {
  controller?.abort();
  clip.srcObject?.getTracks().forEach(track => track.stop());
});
function jump(ms) {
  clip.pause();
  clip.currentTime = Math.max(0, Math.min(duration, ms)) / 1000;
}
$("back").onclick = () => jump(clip.currentTime * 1000 - 1000 / 30);
$("next").onclick = () => jump(clip.currentTime * 1000 + 1000 / 30);
for (const [id, field] of [["markStart", "start"], ["markEnd", "end"]]) {
  $(id).onclick = () => {
    clip.pause();
    if (clip.seeking || clip.readyState < 2) return status("请等待视频定位完成");
    $(field).value = clip.ended ? sec(duration) :
      (window.VideoFrame ? sec(frameTimestamp()) : clip.currentTime.toFixed(3));
  };
}

function row(table, ...cells) {
  const tr = $(table).insertRow();
  for (const cell of cells) {
    const td = tr.insertCell();
    if (cell instanceof Node) td.append(cell);
    else td.textContent = cell;
  }
  return tr;
}
function resultPill(res) {
  const span = document.createElement("span");
  const cls = res === "命中" ? "pill-hit" : (res === "重复" ? "pill-warn" : "pill-err");
  span.className = "pill " + cls;
  span.textContent = res || "未评分";
  return span;
}
function drawRows() {
  $("rows").replaceChildren();
  $("hint").hidden = !!segments.length;
  segments.forEach(({gesture, start, end}, i) => {
    const delay = report?.rows?.[i]?.delayMs;
    const delayNode = !report ? "—" : (delay === null ? resultPill("漏检") : delay + " ms");
    const tr = row("rows", labels.get(gesture) || gesture, sec(start) + " – " + sec(end), delayNode);
    tr.className = "seekable";
    tr.onclick = e => { if (e.target.tagName !== "BUTTON") jump(start); };
    const remove = document.createElement("button");
    remove.textContent = "移除";
    remove.onclick = () => {
      $("gesture").value = gesture;
      $("start").value = sec(start);
      $("end").value = sec(end);
      segments.splice(i, 1);
      clearReport();
      status("已移除，可在上方调整后重新添加");
    };
    tr.insertCell().append(remove);
  });
}
function setMarks(marks) {
  segments = validate(marks, duration, labels);
  clearReport();
  status("已标注 " + segments.length + " 个动作");
}
$("add").onclick = () => {
  try {
    setMarks([...segments, {gesture: $("gesture").value,
      start: Math.round($("start").valueAsNumber * 1000),
      end: Math.round($("end").valueAsNumber * 1000)}]);
  } catch (e) { status(e.message, true); }
};
function manifest() {
  return {video: file.name, bytes: file.size, durationMs: duration, segments};
}
$("saveMarks").onclick = () => saveJSON(manifest(), ".marks.json");
$("loadMarks").onclick = () => $("json").click();
$("json").onchange = async e => {
  const source = e.target.files[0];
  e.target.value = "";
  if (!source) return;
  try {
    const data = JSON.parse(await source.text());
    if (data.bytes !== file.size || Math.abs(data.durationMs - duration) > 2)
      throw Error("标注与当前视频的大小或时长不符");
    setMarks(data.segments);
  } catch (err) { status("标注读取失败 · " + err.message, true); }
};
$("export").onclick = () => saveJSON(report, ".report.json");
$("exportClips").onclick = () => {
  if (cachedTracking?.classroom) {
    status("请先取消勾选「课堂门控」重新提取原始骨架，再导出实录集。", true);
    return;
  }
  try {
    const dataset = buildRealClips(segments, cachedBatches, {durationMs: duration});
    const total = Object.values(dataset.clips).reduce((acc, arr) => acc + arr.length, 0);
    if (!total) throw Error("未提取到有效手部片段（至少需连续 4 帧检出手部）");
    saveJSON(dataset, ".clips.json");
    status("已导出 " + total + " 段实录骨架集，可直接传入 eval_benchmark.py --real-clips");
  } catch (err) { status("导出失败 · " + err.message, true); }
};

const pct = x => x === null ? "—" : (100 * x).toFixed(1) + "%";
const fmtMs = x => x === null ? "—" : x + " ms";

function showReport(comparisonRows = null) {
  const r = report;
  drawRows();
  $("metrics").replaceChildren();
  $("events").replaceChildren();
  $("compareRows").replaceChildren();
  const values = segments.length ? [
    ["动作命中率", pct(r.recall)], ["触发精确率", pct(r.precision)],
    ["平均触发延迟", fmtMs(r.delayMs.mean)], ["P95 触发延迟", fmtMs(r.delayMs.p95)],
    ["漏检", r.misses], ["额外触发", r.extra]
  ] : [["触发次数", r.triggers.length]];
  for (const [label, value] of values) {
    const box = document.createElement("div");
    const n = document.createElement("strong");
    n.textContent = value;
    box.append(label, n);
    $("metrics").append(box);
  }
  const cacheHint = r.reusedLandmarks ? "（复用已缓存关键点）" : "";
  $("details").textContent = "预设：" + (r.presetTitle || r.preset || "当前服务") +
    " · 共处理 " + r.frames + " 帧，推理输入含手 " + r.handFrames +
    " 帧" + cacheHint + (r.tracking?.classroom ? "（课堂门控开启）" : "") + "。单帧处理平均 " + fmtMs(r.processingMs.mean) + "，P95 " + fmtMs(r.processingMs.p95) +
    "（不含视频定位和控机执行）。";

  if (comparisonRows?.length) {
    $("compareBox").hidden = false;
    for (const c of comparisonRows) {
      row(
        "compareRows",
        c.title,
        pct(c.recall),
        pct(c.precision),
        fmtMs(c.meanDelayMs),
        fmtMs(c.p95DelayMs),
        String(c.misses),
        String(c.extra),
        String(c.triggerCount)
      );
    }
  } else {
    $("compareBox").hidden = true;
  }

  $("log").hidden = !r.triggers.length;
  for (const t of r.triggers) {
    const tr = row("events", sec(t.ms), labels.get(t.gesture) || t.gesture,
      {Left:"左手", Right:"右手", Both:"双手"}[t.hand] || t.hand,
      t.result ? resultPill(t.result) : "未评分");
    tr.className = "seekable";
    tr.onclick = () => jump(t.ms);
  }
  status(segments.length ? "评测完成 · 命中 " + r.hits + " / " + segments.length : "完成 · 添加标注后可评估准确性");
}

async function receive(socket, signal) {
  const {data} = await wait(socket, "message", signal);
  const response = JSON.parse(data);
  if (response.error || response.status) throw Error(response.error || "训练中，请稍后重试");
  return response;
}

$("classroomReplay").onchange = () => {
  cachedKey = "";
  cachedBatches = cachedTracking = cachedExtractTimes = null;
  clearReport();
  $("exportClips").disabled = true;
};

async function ensureLandmarks(signal) {
  const classroomEnabled = $("classroomReplay").checked;
  const videoKey = classroomEnabled + ":" + file.name + ":" + file.size + ":" + duration;
  if (cachedKey === videoKey && cachedBatches?.length) {
    return {
      batches: cachedBatches,
      tracking: cachedTracking,
      extractTimes: cachedExtractTimes,
      reused: true
    };
  }
  status("正在加载手部追踪模型并提取视频关键点…");
  const iframe = document.createElement("iframe");
  iframe.hidden = true;
  iframe.src = "/?replay";
  let tracker;
  try {
    const loaded = wait(iframe, "load", signal);
    document.body.append(iframe);
    await loaded;
    tracker = iframe.contentWindow.replayTracker;
    const tracking = await tracker.init(clip, classroomEnabled);
    signal.throwIfAborted();
    const batches = [], extractTimes = [];
    let last = -1;
    const samples = Math.ceil(duration * 30 / 1000);
    for (let i = 0; i <= samples; i++) {
      signal.throwIfAborted();
      const target = Math.min(duration - 1, Math.round(i * 1000 / 30));
      await seek(target / 1000, signal);
      const ms = frameTimestamp();
      if (ms === last) continue;
      if (!Number.isFinite(ms) || ms < 0 || ms < last || ms > duration)
        throw Error("视频时间戳异常，请换用从零开始的 MP4 或 WebM");
      last = ms;
      const before = performance.now();
      const batch = await tracker.detect(ms);
      extractTimes.push(performance.now() - before);
      signal.throwIfAborted();
      batches.push(batch);
      $("progress").value = (ms / duration) * 0.8;
      status("提取关键点 · " + sec(ms) + " / " + sec(duration) + " 秒");
    }
    if (!batches.length || (duration > 1000 && last < duration / 2))
      throw Error("视频定位失败，无法完成整段评测");
    cachedKey = videoKey;
    cachedBatches = batches;
    cachedTracking = tracking;
    cachedExtractTimes = extractTimes;
    return {batches, tracking, extractTimes, reused: false};
  } finally {
    try { tracker?.close(); } finally { iframe.remove(); }
  }
}

async function replayOverSocket(batches, presets, signal) {
  const url = new URL("/ws/replay", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  url.searchParams.set("preset", presets[0]);
  const socket = new WebSocket(url);
  try {
    let initResp = await receive(socket, signal);
    const out = {};
    for (let pIdx = 0; pIdx < presets.length; pIdx++) {
      const preset = presets[pIdx];
      if (pIdx > 0) {
        socket.send(JSON.stringify({action: "configure", preset}));
        initResp = await receive(socket, signal);
      }
      const events = [], wsTimes = [];
      for (let i = 0; i < batches.length; i++) {
        signal.throwIfAborted();
        const t0 = performance.now();
        socket.send(JSON.stringify(batches[i]));
        const reply = await receive(socket, signal);
        wsTimes.push(performance.now() - t0);
        events.push(...reply.events);
        const frac = (pIdx + (i + 1) / batches.length) / presets.length;
        $("progress").value = 0.8 + 0.2 * frac;
      }
      out[preset] = {events, control: initResp.control, wsTimes};
    }
    return out;
  } finally {
    socket.close();
  }
}

async function runEvaluation({abCompare = false} = {}) {
  clip.pause();
  clearReport();
  lock(true);
  $("cancel").hidden = $("progress").hidden = false;
  $("progress").value = 0;
  controller = new AbortController();
  const signal = controller.signal;
  try {
    if (!window.VideoFrame) throw Error("请使用支持 VideoFrame 的新版 Chrome 或 Edge");
    const {batches, tracking, extractTimes, reused} = await ensureLandmarks(signal);
    const handFrames = batches.filter(b => Object.keys(b.hands).length > 0).length;
    const primaryPreset = $("preset").value || "live";
    const presetList = abCompare
      ? ["responsive", "classic", "fixed_2frame"]
      : [primaryPreset];
    status(abCompare ? "正在对 3 套决策预设执行同片回放对比…" : "正在回放识别事件…");
    const runs = await replayOverSocket(batches, presetList, signal);

    const activePreset = abCompare ? "responsive" : primaryPreset;
    const chosen = runs[activePreset];
    const combinedTimes = batches.map((_, idx) =>
      (reused ? 0 : (extractTimes[idx] || 0)) + (chosen.wsTimes[idx] || 0)
    );
    const result = segments.length ? score(segments, chosen.events) : {triggers: chosen.events};
    const presetTitle = REPLAY_PRESETS.find(p => p.id === activePreset)?.title || activePreset;
    const comparison = abCompare
      ? comparePresets(
          segments,
          Object.fromEntries(presetList.map(k => [k, runs[k].events]))
        )
      : null;

    report = {
      ...manifest(),
      ...result,
      preset: activePreset,
      presetTitle,
      reusedLandmarks: reused,
      comparison,
      tracking,
      control: chosen.control,
      frames: batches.length,
      handFrames,
      processingMs: stats(combinedTimes),
      sampleHz: 30
    };
    showReport(comparison);
  } catch (e) {
    status(signal.aborted ? "本次评测已取消" : "评测中止 · " + e.message, true);
  } finally {
    controller = null;
    $("cancel").hidden = $("progress").hidden = true;
    lock(false);
    jump(0);
  }
}

$("cancel").onclick = () => controller?.abort();
$("run").onclick = () => runEvaluation({abCompare: false});
$("compare").onclick = () => runEvaluation({abCompare: true});

try {
  const data = await (await fetch("/api/gestures")).json();
  const names = new Map(data.presets.map(p => [p.id, p.zh]));
  for (const p of data.custom_gestures) names.set(p.id, p.name);
  for (const id of data.active_labels) if (id !== "static_idle") labels.set(id, names.get(id) || id);
  labels.set("combo_two_hand_zoom_in", "双手拉开");
  labels.set("combo_two_hand_zoom_out", "双手合拢");
  labels.set("combo_two_hand_fist_palm", "双手握拳张掌");
  for (const [id, name] of labels) $("gesture").add(new Option(name, id));
} catch { status("无法加载手势列表，请检查服务并刷新页面", true); }
