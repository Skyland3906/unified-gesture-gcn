// Coordinates use the original frame, including after ROI refinement.
class ClassroomGate {
  reset(clearTimers = false) {
    this.ready = false;
    this.until = 0;
    this.releaseAt = null;
    this.lastSearch = -Infinity;
    if (clearTimers) this.lastCold = -Infinity;
    this.presenter = null;
    this.paused = this.readyBefore = false;
    this.pending = this.owner = this.peer = null;
    this.status = "中央保持 V 手势 0.6 秒";
  }

  constructor() {
    this.lastCold = -Infinity;
    this.reset(true);
  }

  // MediaPipe normalizes x and y by different dimensions. Measure hand
  // geometry in frame-height units, leaving the original model input intact.
  static span(a,b,aspect) {
    return Math.hypot((a[0]-b[0])*aspect,a[1]-b[1]);
  }

  static valid(points) {
    if (!Array.isArray(points) || points.length !== 21) return false;
    for (let i=0; i<21; i++) {
      const p=points[i];
      if (!Array.isArray(p) || p.length!==3 || !Number.isFinite(p[0]) ||
          !Number.isFinite(p[1]) || !Number.isFinite(p[2])) return false;
    }
    return true;
  }

  static isPalm(points, aspect) {
    const radius=i=>ClassroomGate.span(points[0],points[i],aspect);
    return [8,12,16,20].every(i=>radius(i)>radius(i-2)+.18*radius(9));
  }

  static isWake(points, aspect=1) {
    const radius=i=>ClassroomGate.span(points[i],points[0],aspect);
    const size=radius(9);
    const extended=i=>radius(i)>radius(i-2)+size*.23;
    return size>=.014 && extended(8) && extended(12) && !extended(16) && !extended(20)
      && ClassroomGate.span(points[8],points[12],aspect)>size*.38;
  }

  // Meter a sparse central patch and its surroundings. Lift shadows without
  // multiplying bright backgrounds into saturation. Skip normal exposures.
  static liftShadows(ctx, w, h) {
    const image = ctx.getImageData(0,0,w,h), pixels = image.data;
    let inner=0, outer=0, n=0, m=0;
    for (let y=0; y<h; y+=8) for (let x=0; x<w; x+=8) {
      const i=4*(y*w+x);
      const luma=(77*pixels[i]+150*pixels[i+1]+29*pixels[i+2])/256;
      if (Math.abs(x/w-.5)<.22 && Math.abs(y/h-.5)<.22) {
        inner+=luma; n++;
      } else { outer+=luma; m++; }
    }
    if (!n || !m) return false;
    inner/=n; outer/=m;
    if (inner>=108 || (inner>=80 && outer-inner<30)) return false;
    const gamma=Math.max(.58, Math.log(112/255)/Math.log(Math.max(1,inner)/255));
    const lut=Uint8ClampedArray.from({length:256},(_,i)=>255*(i/255)**gamma);
    for (let i=0;i<pixels.length;i+=4) {
      pixels[i]=lut[pixels[i]];
      pixels[i+1]=lut[pixels[i+1]];
      pixels[i+2]=lut[pixels[i+2]];
    }
    ctx.putImageData(image,0,0);
    return true;
  }

  // Project only the crop center. Never synthesize landmarks for inference.
  recovery(lms, now, w, h) {
    const aspect = w / h || 1;
    const primary=this.owner || this.pending;
    if (!primary) {
      // Existing whole-frame recovery handles an empty scene. When a bystander
      // is visible, independently probe the central wake zone at most 4 Hz.
      if (now < this.lastCold) this.lastCold = -Infinity;
      if (!lms.length || now-this.lastCold<250) return null;
      this.lastCold=now;
      const side=Math.floor(Math.min(w,h)*.68);
      return {rect:[Math.floor((w-side)/2),Math.floor((h-side)/2),side,side],
        x:.5,y:.5,primary:true,cold:true,aspect,
        near:lm=>ClassroomGate.isWake(lm.map(p=>[p.x,p.y,p.z??0]),aspect)};
    }
    if (now < this.lastSearch) this.lastSearch = -Infinity;
    if (now-this.lastSearch<55) return null;
    for (const hand of [primary,this.peer]) {
      if (!hand || now-hand.now>350) continue;
      const near = lm => {
        const scale=Math.hypot((lm[0].x-lm[9].x)*aspect,lm[0].y-lm[9].y)/hand.size;
        return scale>.55 && scale<1.8 &&
          Math.hypot((lm[9].x-hand.p[0])*aspect,lm[9].y-hand.p[1])<Math.max(.055,1.25*hand.size);
      };
      if (lms.some(near)) continue;
      this.lastSearch=now;
      const dt=Math.min(100,now-hand.now);
      const x=hand.p[0]+dt*(hand.vx||0), y=hand.p[1]+dt*(hand.vy||0);
      const side=Math.round(Math.min(w,h,Math.max(96,hand.size*h*(5+dt*.018))));
      const start=(v,len)=>Math.max(0,Math.min(len-side,Math.round(v*len-side/2)));
      return {rect:[start(x,w),start(y,h),side,side],x,y,near,primary:hand===primary,aspect};
    }
    return null;
  }

  static recoverySlot(hunt,lms,lm,owner,aspect=hunt.aspect||1) {
    if (!hunt.near(lm) || lms.some(other=>
      Math.hypot((other[9].x-lm[9].x)*aspect,other[9].y-lm[9].y)<.025)) return -1;
    if (lms.length<2) return lms.length;
    const ref=hunt.primary ? [hunt.x,hunt.y] : owner.p;
    const dist=a=>Math.hypot((a[9].x-ref[0])*aspect,a[9].y-ref[1]);
    return dist(lms[0])>dist(lms[1]) ? 0 : 1;
  }

  static faceFor(hand, faces, aspect=1) {
    let best=null, score=Infinity;
    for (const box of faces) {
      const x=(box.x0+box.x1)/2, y=(box.y0+box.y1)/2, height=box.y1-box.y0;
      if (height <= 1e-4) continue;
      const dx=Math.abs(hand.p[0]-x)*aspect, dy=hand.p[1]-y;
      if (dx>2.4*height || dy < -1.5*height || dy>3*height) continue;
      const cost=Math.hypot(dx,dy*.5)/height;
      if (cost<score) { best={x,y,height}; score=cost; }
    }
    return best;
  }

  step(batch, now, faces=[], aspect=1) {
    const distance = (a,b) => ClassroomGate.span(a, b, aspect);
    const hands = Object.entries(batch || {}).filter(([side,p])=>
      (side==="Left" || side==="Right") && ClassroomGate.valid(p)).map(([side, points]) => {
      const p = points[9], size = ClassroomGate.span(points[0],p,aspect);
      const wake = ClassroomGate.isWake(points,aspect);
      return {side, points, p, size, wake, now};
    }).filter(h => h.size >= 0.014 && h.p.every(Number.isFinite));
    // Retain a spatial face anchor only, with a short grace for face misses.
    if (this.presenter && now-this.presenter.ts>750) this.presenter=null;
    const belongs = a => {
      if (!this.presenter || faces.length<2) return true;
      const f=ClassroomGate.faceFor(a,faces,aspect);
      if (!f) return true;
      const r=this.presenter;
      return Math.hypot((f.x-r.x)*aspect,f.y-r.y)<.85*r.height && f.height/r.height>.6 && f.height/r.height<1.65;
    };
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
      if (!h) {
        if (this.pending && now-this.pending.now<=120) return {};
        this.reset();
        this.status = !hands.length ? "未检测到有效手部，请将手放在画面中央"
          : hands.some(a => a.wake) ? "已识别 V，请移到画面中央"
          : "单手比 V，分开食指和中指，弯曲无名指和小指";
        return {};
      }
      const prev = this.pending;
      if (!follows(h,prev) || distance(h.p,prev.anchor)>0.045) {
        this.pending = {...h, anchor:h.p, start:now};
      } else {
        this.pending = {...h, anchor:prev.anchor, start:prev.start};
        if (now-prev.start >= 600) {
          this.owner = h;
          const face=ClassroomGate.faceFor(h,faces,aspect);
          if (face) this.presenter={...face,ts:now};
          this.until = now+2500;
          this.ready = false;
          this.releaseAt = null;
          this.status = "已锁定，请原地张掌";
          return {reset:true};
        }
      }
      this.status = "保持 V 手势 " + Math.floor((now-this.pending.start)/6) + "%";
      return {};
    }
    const main = hands.find(a => follows(a,old) && belongs(a));
    if (!main) {
      // Tolerate a single <65ms recovery-throttle gap so 55ms ROI recovery can confirm palm & accumulate frames.
      if (now - old.now < 65) return {};
      this.releaseAt = null;
      this.peer = null;
      this.status = "主手丢失，暂停";
      const reset = !this.paused;
      this.paused = true;
      this.readyBefore = false;
      return {reset};
    }
    this.paused = false;
    const face=ClassroomGate.faceFor(main,faces,aspect);
    if (face) {
      if (!this.presenter || Math.hypot((face.x-this.presenter.x)*aspect,face.y-this.presenter.y)<.85*this.presenter.height) {
        this.presenter={...face,ts:now};
      }
    }
    this.owner = main;
    if (!this.ready) {
      if (!ClassroomGate.isPalm(main.points,aspect)) {
        this.releaseAt = null;
        this.status = "已锁定，请原地张掌";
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
      if (!b) return a.points;
      const dt=Math.max(8,Math.min(150,a.now-b.now));
      a.vx=(a.p[0]-b.p[0])/dt;
      a.vy=(a.p[1]-b.p[1])/dt;
      // One Euro filter: low-pass speed controls the cutoff per joint.
      if (a.size < .16 && distance(a.p,b.p)<.22*a.size) {
        const alpha=hz=>1/(1+1000/(2*Math.PI*hz*dt));
        a.speed=[];
        a.points=a.points.map((v,i)=>{
          const speed=distance(v,b.points[i])*1000/(dt*a.size);
          const prior=b.speed?.[i] || 0;
          a.speed[i]=prior+alpha(1.5)*(speed-prior);
          const k=alpha(1.4+1.1*a.speed[i]);
          return v.map((x,j)=>b.points[i][j]+k*(x-b.points[i][j]));
        });
      }
      return a.points;
    }
    const output = {[main.side]:smooth(main,this.readyBefore ? old : null)};
    this.readyBefore = true;
    const peer = hands.find(a => a !== main && belongs(a) && similar(a,main)
      && distance(a.p,main.p)<Math.min(0.68*Math.max(1,aspect),12*main.size)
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
  const result = gate.step(handsBatch, now, env.faces || [], env.aspect || 1);
  if (result.reset || result.clear) clearInference(result.clear);
  return result.batch || null;
}

/** Studio 接线：勾选或取消「课堂防误触」时清空门控与后端缓冲。 */
function classroomToggle(gate, clearInference) {
  gate.reset(true);
  clearInference();
}

// Classic-script class declarations do not create window properties.
if (typeof module === "undefined") {
  Object.assign(globalThis, {ClassroomGate, classroomBatch, classroomToggle});
} else {
  module.exports = ClassroomGate;
  module.exports.ClassroomGate = ClassroomGate;
  module.exports.classroomBatch = classroomBatch;
  module.exports.classroomToggle = classroomToggle;
}
