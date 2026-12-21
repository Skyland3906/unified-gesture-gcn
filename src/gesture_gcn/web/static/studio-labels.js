/**
 * studio-labels.js — Pure constants, gesture label i18n, action formatters,
 * and recorded-clip quality inspection for Unified Gesture GCN Web Studio.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.StudioLabels = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  const PRESETS = [
    "static_open_palm", "static_fist", "static_ok_pinch", "static_peace",
    "dynamic_swipe_right", "dynamic_swipe_left", "dynamic_swipe_up", "dynamic_swipe_down",
    "dynamic_push", "dynamic_pull",
    "dynamic_grab_close", "static_idle",
  ];

  // ===== 手势类别「内部名 → 中文显示名」对照表 =====
  // 内部名是后端训练/存样本用的标识，不要改；想改页面显示的文字只改右边的中文。
  // 录新类别时在输入框里直接填中文即可，后端会把中文当内部名保存，也能正常训练。
  const LABEL_ZH = {
    static_open_palm: "张开手掌",
    static_fist: "握拳",
    static_ok_pinch: "拇指食指捏合",
    static_peace: "剪刀手",
    static_thumb_up: "大拇指向上",
    static_thumb_down: "大拇指向下",
    dynamic_swipe_right: "向右划",
    dynamic_swipe_left: "向左划",
    dynamic_swipe_up: "向上划",
    dynamic_swipe_down: "向下划",
    dynamic_push: "前推",
    dynamic_pull: "后拉",
    dynamic_grab_close: "抓握",
    dynamic_circle_wave: "画圈挥动",
    combo_fist_palm_x2: "握拳张掌×2(重置缩放)",
    combo_two_hand_fist_palm: "双手握拳张掌(重置缩放)",
    combo_two_hand_peace: "双手剪刀手(特写视角)",
    combo_two_hand_ok: "双手OK(自由跟手)",
    combo_two_hand_zoom_in: "双手拉开(放大)",
    combo_two_hand_zoom_out: "双手合拢(缩小)",
    static_idle: "无动作",
    fist: "握拳",
    palm: "手掌",
    like: "点赞",
    peace: "剪刀手",
    push: "前推",
    pull: "后拉",
    grab: "抓握",
    release: "松开",
    none: "无动作",
  };

  const HAND_COLORS = {
    Left: { line: "#22d3ee", joint: "#0891b2", text: "#22d3ee" },
    Right: { line: "#fb923c", joint: "#d97706", text: "#fb923c" },
  };

  const FALLBACK_HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
  ];

  const VIRTUAL_CAM_RE = /virtual|obs|vcam|wecam|ivcam|manycam|snap|droidcam|iriun|epoccam|youcam|e2esoft|splitcam|camo|nvidia broadcast|xsplit|mmhmm|虚拟|直播|美颜|\bir\b|infrared|depth|hello/i;

  function zhLabel(name, customGestureMap) {
    if (!name) return "";
    if (customGestureMap && customGestureMap[name] && customGestureMap[name].name) {
      return customGestureMap[name].name;
    }
    if (LABEL_ZH[name]) return LABEL_ZH[name];
    return String(name)
      .replace(/^static_/, "")
      .replace(/^dynamic_/, "")
      .replace(/_/g, " ");
  }

  function toInternalLabel(zh) {
    for (const [en, cn] of Object.entries(LABEL_ZH)) {
      if (cn === zh) return en;
    }
    return zh;
  }

  function zhDevice(dev) {
    const d = String(dev || "").toLowerCase();
    if (d.includes("cuda") || d.includes("gpu")) return "显卡加速";
    if (d.includes("mps")) return "苹果芯片加速";
    return "处理器";
  }

  function zhSkeleton(sk) {
    const m = String(sk || "").match(/(\d+)\s*$/);
    return m ? `${m[1]} 点手部骨架` : "手部骨架";
  }

  function isDynamicBuiltinLabel(label) {
    return String(label || "").startsWith("dynamic_");
  }

  function handOpen4Ratio(lm) {
    const wx = lm[0].x;
    const wy = lm[0].y;
    const palm = Math.max(Math.hypot(lm[9].x - wx, lm[9].y - wy), 1e-3);
    let s = 0;
    for (const tip of [8, 12, 16, 20]) {
      s += Math.hypot(lm[tip].x - wx, lm[tip].y - wy) / palm;
    }
    return s / 4;
  }

  function inspectRecordedClip(label, frames) {
    if (!frames || frames.length < 2) return "";
    const first = frames[0];
    const last = frames[frames.length - 1];
    // Mirrored display: screen-right = -(last.x - first.x), screen-down = (last.y - first.y)
    const screenDx = -(last[0][0] - first[0][0]);
    const screenDy = last[0][1] - first[0][1];
    const d2 = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
    const s0 = d2(first[0], first[9]);
    const s1 = d2(last[0], last[9]);
    const ds = (s1 - s0) / Math.max(s0, 0.05);

    const warns = [];
    if (label === "dynamic_swipe_right" && screenDx < 0.08) warns.push("未检测到明显向右位移");
    if (label === "dynamic_swipe_left" && screenDx > -0.08) warns.push("未检测到明显向左位移");
    if (label === "dynamic_swipe_down" && screenDy < 0.08) warns.push("未检测到明显向下位移");
    if (label === "dynamic_swipe_up" && screenDy > -0.08) warns.push("未检测到明显向上位移");
    if (label === "dynamic_push" && ds < 0.06) warns.push("手掌未明显靠近放大");
    if (label === "dynamic_pull" && ds > -0.06) warns.push("手掌未明显远离缩小");

    const dirInfo = `画面位移(${screenDx >= 0 ? "右" : "左"}${Math.abs(screenDx).toFixed(2)}, ${screenDy >= 0 ? "下" : "上"}${Math.abs(screenDy).toFixed(2)})`;
    return warns.length > 0 ? `${dirInfo} ⚠ ${warns.join("，")}，建议清空当前类别重录` : dirInfo;
  }

  function formatPcActionLabel(pc, pcActionPresets) {
    if (!pc || !pc.action) return "";
    if (pc.action === "hotkey" && Array.isArray(pc.keys)) {
      return `热键: ${pc.keys.join("+")}`;
    }
    const p = (pcActionPresets || []).find((x) => x.action === pc.action);
    return p ? p.short_zh || p.zh : pc.action;
  }

  function formatSemActionLabel(sem, semanticActionPresets) {
    if (!sem || !sem.action) return "";
    const p = (semanticActionPresets || []).find(
      (x) => x.action === sem.action &&
        JSON.stringify(x.params || {}) === JSON.stringify(sem.params || {})
    );
    return p ? p.short_zh || p.zh : sem.action;
  }

  return {
    PRESETS,
    LABEL_ZH,
    HAND_COLORS,
    FALLBACK_HAND_CONNECTIONS,
    VIRTUAL_CAM_RE,
    zhLabel,
    toInternalLabel,
    zhDevice,
    zhSkeleton,
    isDynamicBuiltinLabel,
    handOpen4Ratio,
    inspectRecordedClip,
    formatPcActionLabel,
    formatSemActionLabel,
  };
});
