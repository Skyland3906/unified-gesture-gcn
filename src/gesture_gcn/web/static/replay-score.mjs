// Each annotated interval [start, end) expects one event. Extra events count against precision.
export function validate(segments, duration, labels) {
  if (!Array.isArray(segments)) throw Error("找不到动作标注");
  const sorted = [...segments].sort((a, b) => a.start - b.start);
  let previous = 0;
  for (const {start, end, gesture} of sorted) {
    if (!labels.has(gesture)) throw Error("标注含有当前模型不支持的手势");
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end > duration || start >= end)
      throw Error("请检查起止时间，动作须在视频范围内且结束晚于开始");
    if (start < previous) throw Error("动作时间不能重叠");
    previous = end;
  }
  return sorted;
}

export function stats(values) {
  if (!values.length) return {mean: null, p95: null};
  const sorted = [...values].sort((a, b) => a - b);
  return {
    mean: Math.round(sorted.reduce((sum, x) => sum + x, 0) / sorted.length * 10) / 10,
    p95: Math.round(sorted[Math.ceil(sorted.length * .95) - 1] * 10) / 10
  };
}

export function score(segments, events) {
  const rows = segments.map(s => ({...s, delayMs: null}));
  const delays = [];
  let i = 0;
  const triggers = events.map(event => {
    while (rows[i] && rows[i].end <= event.ms) i++;
    const row = rows[i];
    let result = "区间外";
    if (row && event.ms >= row.start) {
      if (event.gesture !== row.gesture) result = "错识";
      else if (row.delayMs !== null) result = "重复";
      else {
        result = "命中";
        row.delayMs = event.ms - row.start;
        delays.push(row.delayMs);
      }
    }
    return {...event, result};
  });
  const hits = delays.length;
  return {
    rows, triggers, hits, misses: rows.length - hits, extra: triggers.length - hits,
    recall: rows.length ? hits / rows.length : null,
    precision: triggers.length ? hits / triggers.length : null,
    delayMs: stats(delays)
  };
}

export const REPLAY_PRESETS = [
  {id: "live", title: "当前服务配置"},
  {id: "responsive", title: "低延迟分档预设 (Responsive)"},
  {id: "classic", title: "经典 4 帧预设 (Classic)"},
  {id: "fixed_2frame", title: "固定 2 帧无分档 (Fixed-2F)"}
];

export function comparePresets(segments, eventsByPreset) {
  const titleMap = new Map(REPLAY_PRESETS.map(p => [p.id, p.title]));
  return Object.entries(eventsByPreset).map(([preset, events]) => {
    const scored = segments.length ? score(segments, events) : {
      hits: 0, misses: 0, extra: events.length, recall: null, precision: null,
      delayMs: {mean: null, p95: null}, triggers: events
    };
    return {
      preset,
      title: titleMap.get(preset) || preset,
      triggerCount: events.length,
      hits: scored.hits,
      misses: scored.misses,
      extra: scored.extra,
      recall: scored.recall,
      precision: scored.precision,
      meanDelayMs: scored.delayMs.mean,
      p95DelayMs: scored.delayMs.p95
    };
  });
}

/**
 * Export extracted landmark timeline + annotations into `eval_benchmark.py --real-clips` format:
 * `{ clips: { [gesture]: [ [[x,y,z]x21, ...], ... ], static_idle: [...] } }`.
 */
export function buildRealClips(segments, batches, {
  durationMs = 0,
  minFrames = 4,
  minIdleMs = 800,
  preferredHand = "Right"
} = {}) {
  if (!Array.isArray(batches) || !batches.length) throw Error("请先运行一次评测以提取手部关键点");
  const pickHand = hands => {
    if (!hands || typeof hands !== "object") return null;
    if (Array.isArray(hands[preferredHand]) && hands[preferredHand].length === 21)
      return hands[preferredHand];
    const other = preferredHand === "Right" ? "Left" : "Right";
    if (Array.isArray(hands[other]) && hands[other].length === 21)
      return hands[other];
    return null;
  };

  const clips = {};
  const pushClip = (label, startMs, endMs) => {
    const seq = [];
    for (const b of batches) {
      if (b.ms < startMs || b.ms >= endMs) continue;
      const pts = pickHand(b.hands);
      if (pts) seq.push(pts);
    }
    if (seq.length >= minFrames) {
      if (!clips[label]) clips[label] = [];
      clips[label].push(seq);
    }
  };

  const sorted = [...segments].sort((a, b) => a.start - b.start);
  let cursor = 0;
  for (const seg of sorted) {
    if (!seg.gesture.startsWith("combo_")) {
      pushClip(seg.gesture, seg.start, seg.end);
    }
    // Leave 200ms guard margin around active gestures when harvesting idle intervals
    const idleStart = cursor + (cursor > 0 ? 200 : 0);
    const idleEnd = seg.start - 200;
    if (idleEnd - idleStart >= minIdleMs) {
      pushClip("static_idle", idleStart, idleEnd);
    }
    cursor = seg.end;
  }
  const endBound = Math.max(durationMs, batches[batches.length - 1].ms + 1);
  const tailStart = sorted.length ? cursor + 200 : 0;
  if (endBound - tailStart >= minIdleMs) {
    pushClip("static_idle", tailStart, endBound);
  }
  return {
    schema: "gesture_gcn.real_clips.v1",
    sample_hz: 30,
    clips
  };
}
