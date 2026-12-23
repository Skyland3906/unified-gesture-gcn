const test = require("node:test");
const assert = require("node:assert/strict");
const Gate = require("../src/gesture_gcn/web/static/classroom.js");
const {classroomBatch, classroomToggle} = Gate;

function hand(x, v=false, size=0.04) {
  const p = Array.from({length:21},()=>[x,0.5,0]);
  p[0][1] += size;
  if (v) {
    p[8] = [x-size/3,0.5-size,0];
    p[12] = [x+size/3,0.5-size,0];
  }
  if (!v) for (const i of [8,12,16,20]) p[i][1]-=size;
  return p;
}
function activate() {
  const g = new Gate();
  for (let t=0;t<=800;t+=100)
    assert.equal(g.step({Right:hand(0.5,true)},t).batch,undefined);
  assert.equal(g.step({Right:hand(0.5)},830).batch,undefined);
  assert.ok(g.step({Right:hand(0.5)},900).batch.Right);
  return g;
}

test("five synthetic minutes: passes, edge V and short V bursts",()=>{
  const g = new Gate();
  for(let i=0;i<9000;i++) {
    const frame = {Right:hand(0.5+0.2*Math.sin(i/20),i%60<10),Left:hand(0.08,true)};
    assert.equal(g.step(frame,i*1000/30).batch,undefined);
  }
});
test("ignore distant replacement and require reactivation after loss",()=>{
  const g = activate();
  assert.equal(g.step({Right:hand(0.85)},1000).reset,true);
  assert.equal(g.step({Right:hand(0.5)},1300).batch,undefined);
  assert.equal(g.step({Right:hand(0.5)},1400).batch,undefined);
});
test("reject tiny peer, confirm zoom partner, clear stale peer",()=>{
  const g = activate();
  const pair = {Right:hand(0.5),Left:hand(0.7)};
  for (const t of [1000,1200])
    assert.ok(!g.step({...pair,Left:hand(0.7,false,0.016)},t).batch.Left);
  assert.ok(!g.step(pair,1300).batch.Left);
  assert.ok(g.step(pair,1500).batch.Left);
  assert.equal(g.step({Right:pair.Right},1600).clear,"Left");
});
test("attenuate small jitter without slowing a swipe or changing recording",()=>{
  const g = activate();
  const raw = hand(0.504);
  const x = g.step({Right:raw},1000).batch.Right[9][0];
  assert.ok(x>0.5 && x<0.504);
  assert.equal(raw[9][0],0.504);
  assert.equal(g.step({Right:hand(0.58)},1100).batch.Right[9][0],0.58);
});
test("expire even with continuous tracking",()=>{
  const g = activate();
  for(let t=1000;t<6900;t+=100) assert.ok(g.step({Right:hand(0.5)},t).batch);
  assert.equal(g.step({Right:hand(0.5)},6900).reset,true);
});

test("reset clears ready, until and releaseAt",()=>{
  const g = activate();
  assert.equal(g.ready,true);
  assert.equal(g.until,6900);
  assert.equal(g.releaseAt,830);
  g.reset();
  assert.equal(g.ready,false);
  assert.equal(g.until,0);
  assert.equal(g.releaseAt,null);
});
test("truncated or null keypoints are dropped instead of throwing",()=>{
  const g = new Gate();
  const short = hand(0.5,true).slice(0,9);
  assert.doesNotThrow(()=>g.step({Right:short,Left:null,Other:undefined},0));
  for (let t=100;t<=1000;t+=100)
    assert.equal(g.step({Right:short,Left:null},t).batch,undefined);
  assert.doesNotThrow(()=>g.step({Right:{0:[0.5,0.5,0],9:null}},1100));
  assert.equal(g.owner,null);
  assert.equal(g.pending,null);
  // 完整关键点仍可正常唤醒锁定
  const full = new Gate();
  for (let t=0;t<=600;t+=100) full.step({Right:hand(0.5,true),Left:null},t);
  assert.ok(full.owner);
});

test("Studio sends ordinary frames by default, resets on opt-in and suppresses recording",()=>{
  // 直接测 index.html 实际调用的接线函数，不依赖 index.html 的源码切片。
  const gate = new Gate();
  const sent = [];
  let clock = 0;
  const clearInference = hand => sent.push({action:"reset",hand,at:clock});
  const env = {classroomMode:false,controlEnabled:true,isRecordBusy:false,wsOpen:true};
  const send = (batch,now) => {
    clock = now;
    const out = classroomBatch(gate,batch,now,env,clearInference);
    if (out && Object.keys(out).length) sent.push({action:"frame",hands:out,at:now});
  };

  send({Right:hand(0.5)},0);
  assert.ok(sent.pop().hands.Right);

  env.classroomMode = true;
  classroomToggle(gate,clearInference);
  assert.equal(sent.pop().action,"reset");

  for(let t=0;t<=1000;t+=100) send({Right:hand(0.5,t<=700)},t);
  // 锁定前一律不放行；锁定瞬间清后端缓冲，收起 V 并停稳后才恢复放行。
  assert.deepEqual(sent.map(m=>`${m.action}@${m.at}`),
    ["reset@600","frame@900","frame@1000"]);

  env.isRecordBusy = true;
  const before = sent.length;
  send({Right:hand(0.5)},1100);
  assert.deepEqual(sent.pop(),{action:"reset",hand:undefined,at:1100});
  assert.equal(sent.length,before);
});
const landmarks = x=>hand(x).map(([x,y,z])=>({x,y,z}));

test("owner crop is requested despite two visible background hands",()=>{
  const g=activate();
  const hunt=g.recovery([landmarks(.15),landmarks(.8)],960,1920,1080);
  assert.ok(hunt.primary && hunt.near(landmarks(.52)));
  assert.ok(!hunt.near(landmarks(.8)));
  const [x,y,w,h]=hunt.rect;
  assert.ok(x>=0 && y>=0 && x+w<=1920 && y+h<=1080 && w===h);
  assert.equal(g.recovery([],975,1920,1080),null);
  assert.equal(g.recovery([landmarks(.5)],1050,1920,1080),null);
  assert.equal(g.recovery([],1300,1920,1080),null);
});
test("recover zoom partner without repeating a frozen pose",()=>{
  const g=activate();
  for(const t of [1000,1200]) g.step({Right:hand(.5),Left:hand(.7)},t);
  const hunt=g.recovery([landmarks(.5)],1260,1280,720);
  assert.ok(!hunt.primary && hunt.near(landmarks(.7)));
  assert.ok(!g.step({Right:hand(.5)},1260).batch.Left);
});
test("face proximity rejects student hand despite matching scale",()=>{
  const g=new Gate();
  const faces=[.46,.69].map(x=>({x0:x-.05,x1:x+.05,y0:.30,y1:.45}));
  for(let t=0;t<=800;t+=100) g.step({Right:hand(.5,true)},t,faces);
  for(let t=900;t<=1300;t+=100) {
    const result=g.step({Right:hand(.5),Left:hand(.7)},t,faces);
    if(t>=1000) assert.deepEqual(Object.keys(result.batch),["Right"]);
  }
  for(let t=1400;t<=1700;t+=100)
    g.step({Right:hand(.5),Left:hand(.38)},t,faces);
  assert.ok(g.peer.active);
});
test("backlight correction preserves white, black and alpha; skips normal light",()=>{
  const data=new Uint8ClampedArray(64*64*4).fill(255);
  const ctx={getImageData:()=>({data}),putImageData:()=>{}};
  assert.equal(Gate.liftShadows(ctx,64,64),false);
  for(let y=16;y<49;y++) for(let x=16;x<49;x++){
    const i=(y*64+x)*4;
    data.fill(45,i,i+3);
  }
  data[0]=0;
  assert.equal(Gate.liftShadows(ctx,64,64),true);
  const i=(32*64+32)*4;
  assert.ok(data[i]>70 && data[i+3]===255 && data[0]===0 && data[1]===255);
});
test("short detection gap tolerates wake jitter without emitting missing frames",()=>{
  const g=new Gate();
  for(let t=0;t<=700;t+=50)
    assert.ok(!g.step(t===300?{}:{Right:hand(.5,true)},t).batch);
  assert.ok(g.owner);
});
test("small hand filter reduces resting jitter at multiple frame rates",()=>{
  for (const fps of [15,30,60]) {
    const g=activate();
    let raw=0,filtered=0;
    for(let i=1;i<=fps*3;i++){
      const x=.5+.003*Math.sin(i*2.7);
      const out=g.step({Right:hand(x)},900+i*1000/fps);
      raw+=(x-.5)**2;
      filtered+=(out.batch.Right[9][0]-.5)**2;
    }
    assert.ok(filtered<raw*.5);
  }
});

test("cold start searches for a central V even with occupied slots",()=>{
  const g=new Gate(), crowd=[landmarks(.1),landmarks(.9)];
  const hunt=g.recovery(crowd,0,1920,1080);
  assert.ok(hunt.cold);
  assert.ok(hunt.near(hand(.5,true).map(([x,y,z])=>({x,y,z}))));
  assert.ok(!hunt.near(landmarks(.5)));
  g.step({},100);
  assert.equal(g.recovery(crowd,200,1920,1080),null);
  assert.ok(g.recovery(crowd,260,1920,1080));
});

function cameraHand(aspect, wake, mirror=false) {
  return hand(.5,wake).map(([x,y,z])=>[.5+(x-.5)*(mirror?-1:1)/aspect,y,z]);
}

for (const [w,h] of [[1920,1080],[1280,720],[640,480],[640,640],[720,1280]]) {
  for (const side of ["Left","Right"]) {
    test("single "+side+" wake and release at "+w+"x"+h,()=>{
      const g=new Gate(), aspect=w/h;
      const pose=cameraHand(aspect,true,side==="Left");
      const roi=g.recovery([landmarks(.9)],0,w,h);
      assert.ok(roi.near(pose.map(([x,y,z])=>({x,y,z}))));
      for(let t=0;t<=800;t+=50) {
        assert.ok(!g.step({[side]:pose},t,[],aspect).batch);
        if(t<600) assert.ok(!g.owner);
      }
      assert.equal(g.owner?.side,side);
      const released=cameraHand(aspect,false);
      assert.ok(!g.step({[side]:released},850,[],aspect).batch);
      assert.deepEqual(g.step({[side]:released},950,[],aspect).batch,{[side]:released});
      const narrow=pose.map(p=>p.slice());
      narrow[8][0]=.5-.005/aspect;
      narrow[12][0]=.5+.005/aspect;
      assert.equal(Gate.isWake(narrow,aspect),false);
    });
  }
}

test("show progress and distinguish missing hand, wrong pose and outside ROI",()=>{
  const g=new Gate();
  g.step({},0);
  assert.match(g.status,/未检测到/);
  g.step({Left:hand(.5)},100);
  assert.match(g.status,/单手比 V/);
  g.step({Left:hand(.1,true)},200);
  assert.match(g.status,/移到画面中央/);
  for(const t of [300,450,600]) g.step({Left:hand(.5,true)},t);
  assert.match(g.status,/50%/);
  g.step({Left:hand(.5,true)},900);
  assert.match(g.status,/原地张掌/);
});

test("closed fist cannot release the V lock; a palm must remain open",()=>{
  const g=new Gate();
  for(let i=0;i<=700;i+=100)g.step({Left: hand(.5,true)},i);
  const fist=hand(.5);
  for(const i of [8,12,16,20]) fist[i][1]=.5;
  for(let i=800;i<=1200;i+=100)assert.ok(!g.step({Left:fist},i).batch);
  assert.ok(!g.step({Left:hand(.5)},1300).batch);
  assert.ok(g.step({Left:hand(.5)},1400).batch.Left);
});
test("reject damaged finger joints and nonfinite coordinates",()=>{
  const g=new Gate();
  for(const bad of [null,[0,NaN,1],[0,0],[0,0,Infinity]]) {
    const h=hand(.5,true); h[8]=bad;
    assert.deepEqual(g.step({Left:h},0),{});
  }
});
test("recovered primary replaces the farthest hand and skips duplicates",()=>{
  const g=activate(), crowd=[landmarks(.11),landmarks(.8)];
  const hunt=g.recovery(crowd,980,1920,1080);
  assert.equal(Gate.recoverySlot(hunt,crowd,landmarks(.5),g.owner),0);
  assert.equal(Gate.recoverySlot(hunt,[landmarks(.5)],landmarks(.5),g.owner),-1);
});

test("Studio live and replay paths agree on a 16:9 V, palm, and reset",()=>{
  const vm=require("node:vm"), fs=require("node:fs");
  const ctx=vm.createContext({
    document:{hidden:true,createElement:()=>({getContext:()=>({})})},
    WebSocket:{OPEN:1},performance:{now:()=>0},console,
  });
  for (const name of ["classroom","studio-ws","studio-roi"]) {
    vm.runInContext(fs.readFileSync(require.resolve("../src/gesture_gcn/web/static/"+name+".js"),"utf8"),ctx);
  }
  function run(replay) {
    let time=0;
    const sent=[];
    const dom={ctx:{clearRect(){}},canvas:{width:1920,height:1080},
      classroomMode:{checked:true},antiFaceEl:{checked:true},camStatus:{}};
    const state={running:true,controlConfig:{enabled:true},cachedFaceBoxes:[],
      handTrack:{},handAppearStreak:{Left:0,Right:0},handMissFrames:{Left:0,Right:0},
      video:{videoWidth:1920,videoHeight:1080},lastPred:{},
      ws:replay?null:{readyState:1,send:s=>sent.push(JSON.parse(s))}};
    const studio={dom,state,trackingTime:()=>time};
    studio.ws=ctx.StudioWS.create(studio);
    studio.ws.resetHandPanel=()=>{};
    const roi=ctx.StudioROI.create(studio);
    const outputs=[];
    for(time=0;time<=1100;time+=100){
      const h=cameraHand(16/9,time<900);
      h[5][0]=.49;h[17][0]=.51;
      const lm=h.map(([x,y,z])=>({x,y,z}));
      if(replay)state.replayFrame={ms:time,reset:[]};
      sent.length=0;
      roi.onHandResults({multiHandLandmarks:[lm],multiHandedness:[{label:"Right",score:.99}],roiFlags:[true]});
      if (replay) {
        assert.equal(sent.length,0);
        if(state.replayFrame.hands.Right)outputs.push(time);
        if(state.replayFrame.reset.includes("Right"))outputs.push("reset");
      } else {
        if(sent.some(m=>m.hands?.Right))outputs.push(time);
        if(sent.some(m=>m.action==="reset"&&!m.hand))outputs.push("reset");
      }
    }
    return outputs;
  }
  assert.deepEqual(run(true),["reset",1000,1100]);
  assert.deepEqual(run(false),run(true));
});

test("bystander cold-start recovery picks teacher V hand and completes wake through StudioROI",()=>{
  const vm=require("node:vm"), fs=require("node:fs");
  const mockCtx={
    save(){}, restore(){}, drawImage(){}, clearRect(){},
    getImageData:()=>({data:new Uint8ClampedArray(64*64*4).fill(200)}),
    putImageData(){},
  };
  const ctx=vm.createContext({
    document:{hidden:true,createElement:()=>({width:0,height:0,getContext:()=>mockCtx})},
    WebSocket:{OPEN:1},performance:{now:()=>0},console,Uint8ClampedArray,
  });
  for (const name of ["classroom","studio-ws","studio-roi"]) {
    vm.runInContext(fs.readFileSync(require.resolve("../src/gesture_gcn/web/static/"+name+".js"),"utf8"),ctx);
  }

  // Convert full-frame landmarks into ROI-local coordinates for the mock roiLandmarker
  let lastCrop=null;
  mockCtx.drawImage=(_v,sx,sy,sw,sh)=>{ lastCrop={x0:sx/1920,y0:sy/1080,w:sw/1920,h:sh/1080}; };
  const toRoiLocal=(pts)=>pts.map(([x,y,z])=>({
    x:(x-lastCrop.x0)/lastCrop.w,
    y:(y-lastCrop.y0)/lastCrop.h,
    z:z/lastCrop.w,
  }));

  let time=0, teacherOpen=false;
  const sent=[];
  const bystanderFull=cameraHand(16/9,false).map(([x,y,z])=>[x-0.35,y,z]);
  const centerBystander=cameraHand(16/9,false); // non-V right at (0.5, 0.5)
  const makeTeacher=()=>{
    const h=cameraHand(16/9,!teacherOpen).map(([x,y,z])=>[x+0.06,y,z]);
    h[5][0]=h[0][0]-0.01; h[17][0]=h[0][0]+0.01;
    return h;
  };
  const dom={
    ctx:mockCtx, canvas:{width:1920,height:1080},
    classroomMode:{checked:true}, antiFaceEl:{checked:false},
    autoEnhanceEl:{checked:true}, roiZoomEl:{checked:true}, camStatus:{},
  };
  const state={
    running:true, controlConfig:{enabled:true}, cachedFaceBoxes:[],
    handTrack:{Left:null,Right:null}, handAppearStreak:{Left:0,Right:0}, handMissFrames:{Left:0,Right:0},
    video:{videoWidth:1920,videoHeight:1080}, lastPred:{Left:null,Right:null},
    lastVideoTs:0, roiTsCounter:0, recovered:0, lifted:0,
    ws:{readyState:1,send:s=>sent.push(JSON.parse(s))},
    roiLandmarker:{
      detect(){
        const teacherPts=makeTeacher();
        // Return closer non-V bystander FIRST, teacher V hand SECOND to verify matchFn selection!
        return {
          landmarks:[toRoiLocal(centerBystander), toRoiLocal(teacherPts)],
          handednesses:[[{categoryName:"Left",score:0.95}],[{categoryName:"Right",score:0.95}]],
        };
      },
    },
  };
  const studio={dom,state,trackingTime:()=>time};
  studio.ws=ctx.StudioWS.create(studio);
  studio.ws.resetHandPanel=()=>{};
  const roi=ctx.StudioROI.create(studio);

  let wokeAt=-1, unlockedAt=-1;
  for (time=0; time<=1200; time+=33) {
    if (wokeAt>=0 && time>=wokeAt+100) teacherOpen=true;
    const frameLms=[bystanderFull.map(([x,y,z])=>({x,y,z}))];
    const rawHanded=[[{categoryName:"Left",score:0.95}]];
    const frameWorldLms=[null];
    const roiFlags=roi.runRoiCascade(frameLms,rawHanded,frameWorldLms);
    sent.length=0;
    roi.onHandResults({
      multiHandLandmarks:frameLms,
      multiWorldLandmarks:frameWorldLms,
      multiHandedness:rawHanded.map(h=>{
        const top=Array.isArray(h)?(h[0]||{}):(h||{});
        return {label:top.categoryName||top.label||"Right",score:top.score??0};
      }),
      roiFlags,
    });
    if (wokeAt<0 && state.classroom.owner) wokeAt=time;
    if (unlockedAt<0 && sent.some(m=>m.hands?.Right)) unlockedAt=time;
  }
  assert.ok(wokeAt>=600 && wokeAt<=760, `teacher should wake despite bystander, got wokeAt=${wokeAt}`);
  assert.ok(unlockedAt>wokeAt, `teacher should unlock after opening palm, got unlockedAt=${unlockedAt}`);
});

test("16:9 faceFor uses aspect-scaled horizontal distance and presenter latches after delayed face",()=>{
  const aspect=16/9;
  // Adjacent student face is dx=0.22 in normalized width (= 0.391 in height units > 2.4 * 0.15 = 0.36)
  const studentFace={x0:0.67,x1:0.77,y0:0.30,y1:0.45}; // center x=0.72, height=0.15
  assert.equal(Gate.faceFor({p:[0.50,0.50]}, [studentFace], aspect), null);

  // Teacher wakes when BlazeFace has not yet run (faces=[]), then faces arrive later
  const g=new Gate();
  const vPose=cameraHand(aspect,true);
  const openPose=cameraHand(aspect,false);
  for (let t=0; t<=700; t+=100) g.step({Right:vPose}, t, [], aspect);
  assert.ok(g.owner && g.presenter===null);
  const teacherFace={x0:0.45,x1:0.55,y0:0.30,y1:0.45};
  const farStudentFace={x0:0.75,x1:0.85,y0:0.30,y1:0.45};
  // Late face frame latches teacherFace onto g.presenter
  g.step({Right:openPose}, 800, [teacherFace, farStudentFace], aspect);
  assert.ok(g.presenter && Math.abs(g.presenter.x-0.50)<0.01);
  // Once unlocked, bystander's hand near farStudentFace is rejected as zoom peer
  const studentHand=cameraHand(aspect,false).map(([x,y,z])=>[x+0.28,y,z]);
  let res;
  for (let t=900; t<=1300; t+=100) {
    res=g.step({Right:openPose, Left:studentHand}, t, [teacherFace, farStudentFace], aspect);
  }
  assert.deepEqual(Object.keys(res.batch), ["Right"]);
});

test("liftShadows guards tiny canvases and reset(true) clears cold-start throttle",()=>{
  const tinyCtx={getImageData:()=>({data:new Uint8ClampedArray(4*4*4)}), putImageData:()=>{}};
  assert.equal(Gate.liftShadows(tinyCtx, 4, 4), false);

  const g=new Gate(), crowd=[landmarks(.1)];
  assert.ok(g.recovery(crowd, 5000, 1920, 1080));
  assert.equal(g.recovery(crowd, 5100, 1920, 1080), null);
  g.reset(true);
  assert.ok(g.recovery(crowd, 5100, 1920, 1080));
  // Clock jump backward (e.g., replay restart) also clears throttle safely
  assert.ok(g.recovery(crowd, 100, 1920, 1080));
});

test("recoverySlot scales horizontal distances by aspect ratio on 16:9",()=>{
  const shift=(lm,dx,dy)=>lm.map(p=>({...p,x:p.x+dx,y:p.y+dy}));
  const g=activate();
  const base=landmarks(.5);
  const crowd=[shift(base,.06,0), shift(base,0,.09)];
  const hunt=g.recovery(crowd,980,1920,1080);
  // In 16:9, dx=0.06 spans 0.1067 frame-heights (> dy=0.09), so slot 0 is physically farther.
  assert.equal(Gate.recoverySlot(hunt,crowd,base,g.owner),0);
  // dx=0.02 spans 0.0356 frame-heights (>= 0.025), so it must not be dropped as a duplicate.
  assert.equal(Gate.recoverySlot(hunt,[shift(base,.02,0)],base,g.owner),1);
  // dx=0.01 spans 0.0178 frame-heights (< 0.025), so it is still skipped as a duplicate.
  assert.equal(Gate.recoverySlot(hunt,[shift(base,.01,0)],base,g.owner),-1);
});
