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
