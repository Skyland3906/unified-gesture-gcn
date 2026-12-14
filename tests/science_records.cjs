/**
 * 实验记录面板的容量与画布标记一致性回归测试。
 *
 * `state.records` 是**跨场景共享**的 24 条上限，而面板、清空按钮和画布旗标都按场景分。
 * 挤出时若不回收对应旗标，就会出现「面板 0 条、画布仍有旗标」——这正是页面自己在
 * reset 分支注释里写明要避免的状态（「记录列表与画布标记必须同步清（双清）」）。
 *
 * 这里用花括号配对从 science_lab.html 里取出真实函数体再执行，不依赖源码切片位置。
 */
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const HTML = path.join(__dirname, "..", "src", "gesture_gcn", "web", "static", "science_lab.html");
const source = fs.readFileSync(HTML, "utf8");

/** 按花括号配对取出 `function name(...) { ... }` 的完整源码。 */
function extractFunction(name, { optional = false } = {}) {
  const start = source.indexOf(`function ${name}(`);
  if (start === -1) {
    if (optional) return `function ${name}() {}`;
    assert.notStrictEqual(start, -1, `science_lab.html 里找不到 function ${name}`);
  }
  const open = source.indexOf("{", start);
  let depth = 0;
  for (let i = open; i < source.length; i++) {
    const ch = source[i];
    if (ch === "{") depth += 1;
    else if (ch === "}") {
      depth -= 1;
      if (depth === 0) return source.slice(start, i + 1);
    }
  }
  throw new Error(`function ${name} 的花括号不配对`);
}

const limitMatch = source.match(/const RECORD_LIMIT = (\d+);/);
assert.ok(limitMatch, "找不到 RECORD_LIMIT");
const RECORD_LIMIT = Number(limitMatch[1]);

function load() {
  const state = { recSeq: 0, records: [] };
  const solar = { marks: [], markSeq: 0 };
  const water = { marks: [], markSeq: 0 };
  const sandbox = { state, solar, water, Date };
  vm.createContext(sandbox);
  const code = [
    `const RECORD_LIMIT = ${RECORD_LIMIT};`,
    extractFunction("pruneMark", { optional: true }),
    extractFunction("pushRecord"),
    "globalThis.__api = { pushRecord, pruneMark };",
  ].join("\n");
  vm.runInContext(code, sandbox);
  return { api: sandbox.__api, state, solar, water };
}

/** 复刻页面 ctrl.on("confirm") 里的写入顺序：先 pushRecord，再按 rec.no 落画布标记。 */
function record(ctx, scene, label) {
  const { rec } = ctx.api.pushRecord({ scene, label, sub: "", tone: "info" });
  const target = scene === "solar" ? ctx.solar : ctx.water;
  target.marks.push({ seq: rec.no, label });
  return rec;
}

test("未超限时既不挤出记录也不动画布标记", () => {
  const ctx = load();
  for (let i = 0; i < RECORD_LIMIT; i++) record(ctx, "solar", `s${i}`);
  assert.strictEqual(ctx.state.records.length, RECORD_LIMIT);
  assert.strictEqual(ctx.solar.marks.length, RECORD_LIMIT);
});

test("跨场景挤出后，另一场景的画布旗标必须一并回收", () => {
  const ctx = load();
  for (let i = 0; i < 3; i++) record(ctx, "solar", `s${i}`);
  assert.strictEqual(ctx.solar.marks.length, 3);

  // 水的三态灌满 24 条 → 太阳系的 3 条记录会被全局挤出
  for (let i = 0; i < RECORD_LIMIT - 3 + 3; i++) record(ctx, "water", `w${i}`);

  assert.strictEqual(ctx.state.records.length, RECORD_LIMIT);
  assert.strictEqual(
    ctx.state.records.filter((r) => r.scene === "solar").length,
    0,
    "太阳系记录应已被全部挤出",
  );
  assert.strictEqual(
    ctx.solar.marks.length,
    0,
    "面板已无太阳系记录，画布上也不应残留节气旗标",
  );
});

test("被挤出的那一条要能告诉调用方它属于哪个场景", () => {
  const ctx = load();
  for (let i = 0; i < RECORD_LIMIT; i++) record(ctx, "water", `w${i}`);
  const { rec, evicted } = ctx.api.pushRecord({ scene: "solar", label: "x", sub: "", tone: "info" });
  assert.strictEqual(rec.no, RECORD_LIMIT + 1);
  assert.ok(evicted, "超限必须回报被挤出的记录");
  assert.strictEqual(evicted.no, 1);
  assert.strictEqual(evicted.scene, "water");
});

test("序号与时间戳不能被调用方传入的同名字段覆盖", () => {
  const ctx = load();
  const { rec } = ctx.api.pushRecord({ scene: "solar", no: 999, t: 0, label: "x", sub: "", tone: "info" });
  assert.strictEqual(rec.no, 1, "序号必须由 recSeq 决定");
  assert.notStrictEqual(rec.t, 0, "时间戳必须由 pushRecord 生成");
});
