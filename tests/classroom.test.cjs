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
