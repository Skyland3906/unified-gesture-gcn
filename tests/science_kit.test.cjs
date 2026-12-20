const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const STATIC_DIR = path.resolve(__dirname, "../src/gesture_gcn/web/static");
const ScienceKit = require(path.join(STATIC_DIR, "science-kit.js"));

function makeClassList() {
  const set = new Set();
  return {
    add: (c) => set.add(c),
    remove: (c) => set.delete(c),
    contains: (c) => set.has(c),
    toggle: (c, force) => {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c);
        return true;
      }
      if (force) set.add(c);
      else set.delete(c);
      return Boolean(force);
    },
  };
}

test("all 6 official science labs load /static/science-kit.js", () => {
  const labs = [
    "science_lab.html",
    "microscope_lab.html",
    "optics_lab.html",
    "pendulum_lab.html",
    "lens_lab.html",
    "circuit_lab.html",
  ];
  for (const name of labs) {
    const html = fs.readFileSync(path.join(STATIC_DIR, name), "utf8");
    assert.ok(html.includes("/static/science-kit.js"), `${name} must load /static/science-kit.js`);
    assert.ok(html.includes("ScienceKit."), `${name} must use ScienceKit`);
  }
});

test("csvCell & buildCsv quote RFC-4180 characters and prepend UTF-8 BOM", () => {
  assert.equal(ScienceKit.csvCell('a,b'), '"a,b"');
  assert.equal(ScienceKit.csvCell('he said "hi"'), '"he said ""hi"""');
  assert.equal(ScienceKit.csvCell("line1\nline2"), '"line1\nline2"');
  assert.equal(ScienceKit.csvCell(null), "");

  const csv = ScienceKit.buildCsv(["序号", "备注"], [[1, '串联, "正常"']]);
  assert.ok(csv.startsWith("\uFEFF序号,备注\n"));
  assert.ok(csv.includes('1,"串联, ""正常"""'));
});

test("createToast updates DOM text & show class cleanly", () => {
  const rootEl = { classList: makeClassList() };
  const sourceEl = { textContent: "" };
  const messageEl = { textContent: "" };
  const toast = ScienceKit.createToast({
    rootEl,
    sourceEl,
    messageEl,
    defaultSource: "实验台",
    durationMs: 5000,
  });
  toast.show("", "记录成功");
  assert.equal(sourceEl.textContent, "实验台");
  assert.equal(messageEl.textContent, "记录成功");
  assert.equal(rootEl.classList.contains("show"), true);
  toast.hide();
  assert.equal(rootEl.classList.contains("show"), false);
});

test("createSoundFX respects enabled toggle and merges custom lab cues", () => {
  let tones = 0;
  const fx = ScienceKit.createSoundFX({
    tone() { tones += 1; },
    playCustomCue() { this.tone(440, 0.1); },
  });
  fx.playCustomCue();
  assert.equal(tones, 1);

  const btn = { classList: makeClassList(), textContent: "🔊 音效" };
  let toggledTo = null;
  ScienceKit.bindSoundToggle(btn, fx, {
    playOnEnable: true,
    onToggle: (en) => { toggledTo = en; },
  });
  btn.onclick();
  assert.equal(fx.enabled, false);
  assert.equal(toggledTo, false);
  assert.equal(btn.textContent, "🔇 静音");

  btn.onclick();
  assert.equal(fx.enabled, true);
  assert.equal(toggledTo, true);
  assert.equal(btn.textContent, "🔊 音效");
  assert.ok(tones >= 2);
});

test("createFallbackCtrl dispatches keyboard shortcuts and ignores editable inputs", () => {
  const listeners = new Map();
  const sandbox = {
    addEventListener: (ev, fn) => listeners.set(ev, fn),
    removeEventListener: (ev) => listeners.delete(ev),
    Date,
    Map,
    Set,
    Object,
  };
  const src = fs.readFileSync(path.join(STATIC_DIR, "science-kit.js"), "utf8");
  vm.runInNewContext(src, sandbox, { filename: "science-kit.js" });

  const kit = sandbox.ScienceKit;
  const ctrl = kit.createFallbackCtrl();
  const got = [];
  ctrl.on("navigate", (p) => got.push(["navigate", p.dir]));
  ctrl.on("fine_tune", (p) => got.push(["fine_tune", p.delta]));
  ctrl.connect();

  const onKey = listeners.get("keydown");
  assert.equal(typeof onKey, "function");

  let prevented = false;
  onKey({ key: "ArrowRight", preventDefault: () => { prevented = true; } });
  assert.equal(prevented, true);
  onKey({ key: "[", preventDefault: () => {} });
  // Editable input target must be ignored
  onKey({ key: "ArrowLeft", target: { tagName: "INPUT" }, preventDefault: () => {} });

  assert.deepEqual(got, [["navigate", 1], ["fine_tune", -1]]);
  ctrl.disconnect();
  assert.equal(listeners.has("keydown"), false);
});

test("createProjectionController toggles projection-mode class and F shortcut", () => {
  const listeners = new Map();
  const bodyClassList = makeClassList();
  const btn = { classList: makeClassList() };
  const exitBtn = {};
  const sandbox = {
    document: { body: { classList: bodyClassList } },
    addEventListener: (ev, fn) => listeners.set(ev, fn),
    removeEventListener: (ev) => listeners.delete(ev),
    setTimeout,
    clearTimeout,
  };
  const src = fs.readFileSync(path.join(STATIC_DIR, "science-kit.js"), "utf8");
  vm.runInNewContext(src, sandbox, { filename: "science-kit.js" });

  let states = [];
  const proj = sandbox.ScienceKit.createProjectionController({
    buttonEl: btn,
    exitButtonEl: exitBtn,
    onToggle: (active) => states.push(active),
  });
  assert.equal(proj.isActive(), false);
  btn.onclick();
  assert.equal(proj.isActive(), true);
  assert.equal(bodyClassList.contains("projection-mode"), true);
  assert.equal(btn.classList.contains("active"), true);

  exitBtn.onclick();
  assert.equal(proj.isActive(), false);
  assert.equal(bodyClassList.contains("projection-mode"), false);

  listeners.get("keydown")({ key: "f", preventDefault: () => {} });
  assert.equal(proj.isActive(), true);
  assert.deepEqual(states, [true, false, true]);
  proj.destroy();
});

test("Canvas particle systems enforce hard cap and expire cleanly", () => {
  const burst = ScienceKit.Canvas.createBurstSystem({ maxCount: 20 });
  burst.spawn(100, 100, { count: 35 });
  assert.equal(burst.items.length, 20);
  burst.update(0.1);
  assert.equal(burst.items.length, 20);
  burst.update(2.0);
  assert.equal(burst.items.length, 0);

  const confetti = ScienceKit.Canvas.createConfettiSystem({ maxCount: 25 });
  confetti.spawn(200, 150, { count: 40 });
  assert.equal(confetti.items.length, 25);
  confetti.update(3.0);
  assert.equal(confetti.items.length, 0);
});
