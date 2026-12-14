import {score, stats, validate} from "./replay-score.mjs";

const $ = id => document.getElementById(id);
const clip = $("clip");
const labels = new Map();
const sec = ms => (ms / 1000).toFixed(3);
let file, duration = 0, segments = [], report, recorder, controller;

function status(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}
function lock(busy) {
  $("open").disabled = $("record").disabled = busy;
  for (const id of ["save", "back", "next", "run", "editor"])
    $(id).disabled = busy || !duration;
  $("export").disabled = busy || !report;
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
  $("export").disabled = $("log").hidden = true;
  $("metrics").replaceChildren();
  $("details").textContent = "";
  $("events").replaceChildren();
  drawRows();
}
async function loadVideo(source) {
  lock(true);
  if (clip.src) URL.revokeObjectURL(clip.src);
  file = source;
  duration = 0;
  segments = [];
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
    status(file.name + " · 可标注动作或直接评测");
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
  for (const text of cells) tr.insertCell().textContent = text;
  return tr;
}
function drawRows() {
  $("rows").replaceChildren();
  $("hint").hidden = !!segments.length;
  segments.forEach(({gesture, start, end}, i) => {
    const delay = report?.rows[i].delayMs;
    const tr = row("rows", labels.get(gesture), sec(start) + " – " + sec(end),
      report ? (delay === null ? "漏检" : delay + " ms") : "—");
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

function showReport() {
  const r = report;
  drawRows();
  const pct = x => x === null ? "—" : (100 * x).toFixed(1) + "%";
  const ms = x => x === null ? "—" : x + " ms";
  const values = segments.length ? [
    ["动作命中率", pct(r.recall)], ["触发精确率", pct(r.precision)],
    ["平均触发延迟", ms(r.delayMs.mean)], ["P95 触发延迟", ms(r.delayMs.p95)],
    ["漏检", r.misses], ["额外触发", r.extra]
  ] : [["触发次数", r.triggers.length]];
  for (const [label, value] of values) {
    const box = document.createElement("div");
    const n = document.createElement("strong");
    n.textContent = value;
    box.append(label, n);
    $("metrics").append(box);
  }
  $("details").textContent = "共处理 " + r.frames + " 帧，检测到手 " + r.handFrames +
    " 帧。单帧处理平均 " + ms(r.processingMs.mean) + "，P95 " + ms(r.processingMs.p95) +
    "（含手部检测和识别往返，不含视频定位和控机执行）。";
  $("log").hidden = !r.triggers.length;
  for (const t of r.triggers)
    row("events", sec(t.ms), labels.get(t.gesture) || t.gesture,
      {Left:"左手", Right:"右手", Both:"双手"}[t.hand], t.result || "未评分");
  status(segments.length ? "评测完成 · 命中 " + r.hits + " / " + segments.length : "完成 · 添加标注后可评估准确性");
}

async function receive(socket, signal) {
  const {data} = await wait(socket, "message", signal);
  const response = JSON.parse(data);
  if (response.error || response.status) throw Error(response.error || "训练中，请稍后重试");
  return response;
}
async function evaluate(signal) {
  const iframe = document.createElement("iframe");
  iframe.hidden = true;
  iframe.src = "/?replay";
  let tracker, socket;
  try {
    const loaded = wait(iframe, "load", signal);
    document.body.append(iframe);
    await loaded;
    tracker = iframe.contentWindow.replayTracker;
    const tracking = await tracker.init(clip);
    signal.throwIfAborted();
    const url = new URL("/ws/replay", location.href);
    url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(url);
    const {control} = await receive(socket, signal);
    const times = [], events = [];
    let last = -1, handFrames = 0;
    const samples = Math.ceil(duration * 30 / 1000);
    for (let i = 0; i <= samples; i++) {
      signal.throwIfAborted();
      const target = Math.min(duration - 1, Math.round(i * 1000 / 30));
      await seek(target / 1000, signal);
      // Use the decoded frame's presentation timestamp, not the seek target.
      const ms = frameTimestamp();
      if (ms === last) continue;
      if (!Number.isFinite(ms) || ms < 0 || ms < last || ms > duration)
        throw Error("视频时间戳异常，请换用从零开始的 MP4 或 WebM");
      last = ms;
      const before = performance.now();
      const batch = await tracker.detect(ms);
      signal.throwIfAborted();
      if (Object.keys(batch.hands).length) handFrames++;
      socket.send(JSON.stringify(batch));
      const reply = await receive(socket, signal);
      events.push(...reply.events);
      times.push(performance.now() - before);
      $("progress").value = ms / duration;
      status("评测中 · " + sec(ms) + " / " + sec(duration) + " 秒");
    }
    if (!times.length || (duration > 1000 && last < duration / 2))
      throw Error("视频定位失败，无法完成整段评测");
    const result = segments.length ? score(segments, events) : {triggers: events};
    report = {...manifest(), ...result, tracking, control, frames: times.length,
      handFrames, processingMs: stats(times), sampleHz: 30};
    showReport();
  } finally {
    socket?.close();
    try { tracker?.close(); } finally { iframe.remove(); }
  }
}
$("cancel").onclick = () => controller?.abort();
$("run").onclick = async () => {
  clip.pause();
  clearReport();
  lock(true);
  $("cancel").hidden = $("progress").hidden = false;
  $("progress").value = 0;
  status("正在加载手部追踪模型…");
  controller = new AbortController();
  try {
    if (!window.VideoFrame) throw Error("请使用支持 VideoFrame 的新版 Chrome 或 Edge");
    await evaluate(controller.signal);
  } catch (e) {
    status(controller.signal.aborted ? "本次评测已取消" : "评测中止 · " + e.message, true);
  } finally {
    controller = null;
    $("cancel").hidden = $("progress").hidden = true;
    lock(false);
    jump(0);
  }
};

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
