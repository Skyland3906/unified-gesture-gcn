// Coordinates use the original frame, including after ROI refinement.
class ClassroomGate {
  reset() {
    this.paused = this.readyBefore = false;
    this.pending = this.owner = this.peer = null;
    this.ready = false;
    this.until = 0;
    this.releaseAt = null;
    this.status = "中央保持 V 手势 0.6 秒";
  }

  constructor() { this.reset(); }

  step(batch, now) {
    const distance = (a,b) => Math.hypot(a[0]-b[0], a[1]-b[1]);
    const hands = Object.entries(batch).map(([side, points]) => {
      // 残缺或 null 的关键点直接丢弃，避免在 map 阶段抛 TypeError。
      if (!Array.isArray(points) || points.length < 21) return null;
      const p = points[9];
      if (!Array.isArray(p) || !Array.isArray(points[0])) return null;
      const size = distance(points[0], p);
      const extended = i => distance(points[i],points[0]) >
        distance(points[i-2],points[0]) + size * 0.23;
      const wake = extended(8) && extended(12) && !extended(16) && !extended(20)
        && distance(points[8],points[12]) > size * 0.38;
      return {side, points, p, size, wake, now};
    }).filter(h => h && h.size >= 0.014 && h.p.every(Number.isFinite));
    const similar = (a,b) => a.size / b.size > 0.55 && a.size / b.size < 1.8;
    const follows = (a,b) => b && a.side === b.side && similar(a,b)
      && now-b.now <= 350 && distance(a.p,b.p) < Math.max(0.10, 2.2*b.size);
    const old = this.owner;
    if (old && (now-old.now > 350 || now >= this.until)) {
      this.reset();
      return {reset:true};
    }
    if (!old) {
      const h = hands.filter(a => a.wake && Math.abs(a.p[0]-0.5)<0.32
        && Math.abs(a.p[1]-0.5)<0.34).sort((a,b)=>b.size-a.size)[0];
      if (!h) { this.reset(); return {}; }
      const prev = this.pending;
      if (!follows(h,prev) || distance(h.p,prev.anchor)>0.045) {
        this.pending = {...h, anchor:h.p, start:now};
      } else {
        prev.now = now;
        if (now-prev.start >= 600) {
          this.owner = h;
          this.until = now+2500;
          this.ready = false;
          this.releaseAt = null;
          this.status = "已锁定，请收起 V 手势";
          return {reset:true};
        }
      }
      this.status = "保持 V 手势…";
      return {};
    }
    const main = hands.find(a => follows(a,old));
    if (!main) {
      this.peer = null;
      this.status = "主手丢失，暂停";
      const reset = !this.paused;
      this.paused = true;
      this.readyBefore = false;
      return {reset};
    }
    this.paused = false;
    this.owner = main;
    if (!this.ready) {
      if (main.wake) {
        this.releaseAt = null;
        this.status = "已锁定，请收起 V 手势";
        return {};
      }
      // One noisy frame must not turn the wake pose into a command.
      if (this.releaseAt === null) this.releaseAt = now;
      if (now-this.releaseAt < 60) return {};
      this.ready = true;
      this.until = now+6000;
    }
    this.status = "主手已锁定 · " + Math.ceil((this.until-now)/1000) + " 秒";
    // Smooth small, stationary hands only. Fast swipes bypass the filter.
    function smooth(a,b) {
      if (b && a.size < 0.085 && distance(a.p,b.p)<0.22*a.size) {
        a.points = a.points.map((v,i)=>v.map((x,j)=>0.45*x+0.55*b.points[i][j]));
      }
      return a.points;
    }
    const output = {[main.side]:smooth(main,this.readyBefore ? old : null)};
    this.readyBefore = true;
    const peer = hands.find(a => a !== main && similar(a,main)
      && distance(a.p,main.p)<Math.min(0.68,12*main.size)
      && Math.abs(a.p[1]-main.p[1]) < 3*main.size);
    const last = this.peer;
    this.peer = peer;
    if (peer) {
      peer.start = follows(peer,last) ? last.start : now;
      if (now-peer.start>=150) {
        peer.active = true;
        output[peer.side] = smooth(peer,last);
      }
    }
    return {batch:output, clear: last?.active && !peer?.active ? last.side : null};
  }
}

/**
 * Studio 接线：按课堂模式开关决定一批关键点是否放行。
 * 返回应继续发送的批次；null 表示本帧不放行。
 * 需要清空后端缓冲时调用 clearInference(hand)，不传 hand 表示整体清空。
 */
function classroomBatch(gate, handsBatch, now, env, clearInference) {
  if (!env.classroomMode) return handsBatch;
  if (!env.controlEnabled || env.isRecordBusy || !env.wsOpen) {
    if (gate.owner) clearInference();
    gate.reset();
    return null;
  }
  const result = gate.step(handsBatch, now);
  if (result.reset || result.clear) clearInference(result.clear);
  return result.batch || null;
}

/** Studio 接线：勾选或取消「课堂防误触」时清空门控与后端缓冲。 */
function classroomToggle(gate, clearInference) {
  gate.reset();
  clearInference();
}

if (typeof module !== "undefined") {
  module.exports = ClassroomGate;
  module.exports.ClassroomGate = ClassroomGate;
  module.exports.classroomBatch = classroomBatch;
  module.exports.classroomToggle = classroomToggle;
}
