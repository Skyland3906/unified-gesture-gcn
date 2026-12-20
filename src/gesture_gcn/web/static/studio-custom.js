/**
 * studio-custom.js — Custom gesture drawer tabs, CRUD form, dual-target action
 * binding (PC hotkeys + Science semantic actions), guided multi-angle recording,
 * prototype list, and incremental finetuning for Web Studio.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.StudioCustom = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  function create(studio) {
    const { dom, state, labels, sleep } = studio;

    const tabBtnCustom = document.getElementById("tabBtnCustom");
    const tabBtnBuiltin = document.getElementById("tabBtnBuiltin");
    const tabPaneCustom = document.getElementById("tabPaneCustom");
    const tabPaneBuiltin = document.getElementById("tabPaneBuiltin");

    const btnCgNew = document.getElementById("btnCgNew");
    const btnCgFinetune = document.getElementById("btnCgFinetune");
    const cgForm = document.getElementById("cgForm");
    const cgFormTitle = document.getElementById("cgFormTitle");
    const btnCgFormClose = document.getElementById("btnCgFormClose");
    const cgNameInput = document.getElementById("cgNameInput");
    const cgKindSelect = document.getElementById("cgKindSelect");
    const cgPcActionSelect = document.getElementById("cgPcActionSelect");
    const cgPcHandSelect = document.getElementById("cgPcHandSelect");
    const cgHotkeyWrap = document.getElementById("cgHotkeyWrap");
    const cgHotkeyInput = document.getElementById("cgHotkeyInput");
    const cgSemActionSelect = document.getElementById("cgSemActionSelect");
    const cgThresholdRange = document.getElementById("cgThresholdRange");
    const cgThresholdVal = document.getElementById("cgThresholdVal");
    const cgMirrorCheck = document.getElementById("cgMirrorCheck");
    const btnCgSaveAndRec = document.getElementById("btnCgSaveAndRec");
    const btnCgSaveOnly = document.getElementById("btnCgSaveOnly");
    const cgList = document.getElementById("cgList");

    let cgEditingId = null;

    function updateCgRecBtnLabel() {
      const isStatic = cgKindSelect.value === "static";
      if (cgEditingId) {
        btnCgSaveAndRec.textContent = isStatic ? "保存并补录视角 (4s)" : "保存并补录 2 条";
      } else {
        btnCgSaveAndRec.textContent = isStatic ? "保存并 6 秒多角度录制" : "保存并快速连录 3 条";
      }
    }

    function switchDrawerTab(which) {
      const isCustom = which === "custom";
      tabBtnCustom.classList.toggle("active", isCustom);
      tabBtnBuiltin.classList.toggle("active", !isCustom);
      tabPaneCustom.classList.toggle("active", isCustom);
      tabPaneBuiltin.classList.toggle("active", !isCustom);
    }

    function populateActionSelects() {
      if (state.pcActionPresets.length && cgPcActionSelect.options.length === 0) {
        state.pcActionPresets.forEach((item) => {
          const opt = document.createElement("option");
          opt.value = item.action;
          opt.textContent = item.zh;
          cgPcActionSelect.appendChild(opt);
        });
      }
      if (state.semanticActionPresets.length && cgSemActionSelect.options.length === 0) {
        state.semanticActionPresets.forEach((item) => {
          const opt = document.createElement("option");
          opt.value = item.id;
          opt.textContent = item.zh;
          cgSemActionSelect.appendChild(opt);
        });
      }
    }

    function openCgForm(entry = null) {
      populateActionSelects();
      cgEditingId = entry ? entry.id : null;
      cgFormTitle.textContent = entry ? `编辑手势：${entry.name}` : "新建自定义手势";
      cgNameInput.value = entry ? entry.name : "";
      cgKindSelect.value = entry ? entry.kind : "static";
      cgThresholdRange.value = entry ? String(entry.threshold) : "0.78";
      cgThresholdVal.textContent = Number(cgThresholdRange.value).toFixed(2);
      cgMirrorCheck.checked = entry ? Boolean(entry.mirror_hands) : true;

      const pc = entry && entry.pc_action ? entry.pc_action : null;
      cgPcActionSelect.value = pc ? pc.action : "";
      cgPcHandSelect.value = pc && pc.hand ? pc.hand : "Any";
      cgHotkeyInput.value = pc && Array.isArray(pc.keys) ? pc.keys.join("+") : "";
      cgHotkeyWrap.style.display = cgPcActionSelect.value === "hotkey" ? "block" : "none";

      let semId = "";
      if (entry && entry.semantic_action) {
        const matched = state.semanticActionPresets.find(
          (p) => p.action === entry.semantic_action.action &&
            JSON.stringify(p.params || {}) === JSON.stringify(entry.semantic_action.params || {})
        );
        if (matched) semId = matched.id;
      }
      cgSemActionSelect.value = semId;
      updateCgRecBtnLabel();
      cgForm.classList.add("open");
      cgNameInput.focus();
    }

    function closeCgForm() {
      cgForm.classList.remove("open");
      cgEditingId = null;
    }

    function buildCgFormPayload() {
      const name = cgNameInput.value.trim();
      if (!name) {
        studio.logMsg("请先输入自定义手势名称！");
        return null;
      }
      const kind = cgKindSelect.value;
      const threshold = Number(cgThresholdRange.value) || 0.78;

      let pc_action = null;
      const pcAct = cgPcActionSelect.value;
      if (pcAct) {
        pc_action = { action: pcAct, hand: cgPcHandSelect.value || "Any" };
        if (pcAct === "hotkey") {
          const keys = cgHotkeyInput.value
            .split("+")
            .map((s) => s.trim().toLowerCase())
            .filter(Boolean);
          if (keys.length === 0) {
            studio.logMsg("选择自定义快捷键时，请输入按键组合（例如 cmd+shift+4）。");
            return null;
          }
          pc_action.keys = keys;
        }
      }

      let semantic_action = null;
      const semId = cgSemActionSelect.value;
      if (semId) {
        const preset = state.semanticActionPresets.find((p) => p.id === semId);
        if (preset && preset.action) {
          semantic_action = { action: preset.action, params: preset.params || {} };
        }
      }

      return {
        name,
        kind,
        threshold,
        mirror_hands: Boolean(cgMirrorCheck.checked),
        pc_action,
        semantic_action,
      };
    }

    async function saveCgForm() {
      const payload = buildCgFormPayload();
      if (!payload) return null;
      let res;
      if (cgEditingId) {
        res = await fetch(`/api/custom-gestures/${encodeURIComponent(cgEditingId)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: payload.name,
            kind: payload.kind,
            threshold: payload.threshold,
            mirror_hands: payload.mirror_hands,
            pc_action: payload.pc_action,
            clear_pc_action: payload.pc_action === null,
            semantic_action: payload.semantic_action,
            clear_semantic_action: payload.semantic_action === null,
          }),
        });
      } else {
        res = await fetch("/api/custom-gestures", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }
      const data = await res.json();
      if (!res.ok) {
        studio.logMsg("保存自定义手势失败: " + (data.detail || `HTTP ${res.status}`));
        return null;
      }
      await fetchCustomGestures();
      await studio.ws.fetchStatus();
      studio.logMsg(`已保存自定义手势【${data.gesture.name}】配置。`);
      return data.gesture;
    }

    async function recordCustomGestureClips(gestureId, gestureName, kind = "static", isSupplement = false) {
      if (state.isRecordBusy) return;
      if (!state.running) {
        studio.logMsg("请先点击左下角「开启摄像头实时识别」，再开始多角度录制！");
        return;
      }
      state.isRecordBusy = true;
      studio.train.setRecordBtnsDisabled(true);
      btnCgSaveAndRec.disabled = true;
      let recTickTimer = null;

      try {
        if (kind === "static") {
          studio.train.clearRecordVisuals();
          dom.videoStage.classList.add("rec-prep");
          for (const n of ["2", "1"]) {
            if (!state.running) return;
            studio.train.showRecordHud(n, `【${gestureName}】保持姿势，录制时轻轻左右转手腕（如需背面可顺手翻转）`);
            studio.logMsg(`准备多角度录制【${gestureName}】：倒计时 ${n}...`);
            await sleep(550);
          }
          if (!state.running) return;

          dom.videoStage.classList.remove("rec-prep");
          dom.videoStage.classList.add("rec-live");
          dom.recHud.classList.remove("show");
          dom.recPill.classList.add("show");
          dom.recBarWrap.classList.add("show");

          const durationMs = isSupplement ? 4000 : 6000;
          const numSlices = isSupplement ? 2 : 4;
          const recStart = performance.now();
          state.recordedFrames = [];
          state.recording = true;

          const stepLabels = isSupplement
            ? ["① 补充视角", "② 微转保持"]
            : ["① 正面", "② 向左转", "③ 向右转", "④ 微倾/翻背"];
          const stageInfo = (ratio) => {
            if (isSupplement) {
              return ratio < 0.5
                ? { idx: 0, text: "🔄 ① 请摆出补充角度（如手背 / 远距）" }
                : { idx: 1, text: "↔️ ② 慢慢微转手腕保持" };
            }
            if (ratio < 0.25) return { idx: 0, text: "✋ ① 正面保持姿势" };
            if (ratio < 0.50) return { idx: 1, text: "⬅️ ② 慢慢向左转动手腕" };
            if (ratio < 0.75) return { idx: 2, text: "➡️ ③ 慢慢向右转动手腕" };
            return { idx: 3, text: "🔄 ④ 微倾 / 如需背面顺手翻转" };
          };

          const updateRecProgress = () => {
            const elapsed = Math.min(durationMs, performance.now() - recStart);
            const ratio = elapsed / durationMs;
            const remain = Math.max(0, (durationMs - elapsed) / 1000);
            const st = stageInfo(ratio);
            studio.train.updateLiveGuideBanner(st.text, stepLabels, st.idx);
            dom.recPillText.textContent = `REC ${remain.toFixed(1)}s · ${state.recordedFrames.length}帧`;
            dom.recBarFill.style.width = `${ratio * 100}%`;
          };
          updateRecProgress();
          recTickTimer = setInterval(updateRecProgress, 50);

          await sleep(durationMs);
          state.recording = false;
          if (recTickTimer) { clearInterval(recTickTimer); recTickTimer = null; }
          studio.train.clearRecordVisuals();

          if (!state.running) return;
          if (state.recordedFrames.length < 10) {
            dom.videoStage.classList.add("rec-prep");
            studio.train.showRecordHud("⚠ 帧数不足", `仅捕获 ${state.recordedFrames.length} 帧，请确保手部在画面中`, "warn");
            studio.logMsg(`多角度录制失败：仅捕获 ${state.recordedFrames.length} 帧，请确保手部清晰入镜。`);
            await sleep(900);
            return;
          }

          const res = await fetch(`/api/custom-gestures/${encodeURIComponent(gestureId)}/samples`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ frames: state.recordedFrames, num_slices: numSlices }),
          });
          const data = await res.json();
          if (!res.ok) {
            studio.logMsg("保存样本失败: " + (data.detail || `HTTP ${res.status}`));
          } else {
            const slices = data.added_slices || 1;
            dom.videoStage.classList.add("rec-done");
            studio.train.showRecordHud(
              `✓ 已切出 ${slices} 个视角`,
              `【${gestureName}】累计 ${data.count} 条 · 多视角原型已即时激活`,
              "done"
            );
            studio.logMsg(`【${gestureName}】1 次连续录制自动切出 ${slices} 个视角（共 ${state.recordedFrames.length} 帧，累计 ${data.count} 条），可直接对着摄像头试测！`);
            await fetchCustomGestures();
            await studio.ws.fetchStatus();
            await sleep(950);
          }
          return;
        }

        const cues = isSupplement
          ? ["补录视角 1：换个侧角度做 1 次", "补录视角 2：离镜头稍远做 1 次"]
          : [
              "第 1/3 条 · 正面自然做 1 次",
              "第 2/3 条 · 略偏左换角度做 1 次",
              "第 3/3 条 · 略偏右或稍远做 1 次",
            ];
        let savedCount = 0;
        for (let idx = 0; idx < cues.length; idx++) {
          if (!state.running) break;
          const cue = cues[idx];
          studio.train.clearRecordVisuals();
          dom.videoStage.classList.add("rec-prep");
          for (const n of ["2", "1"]) {
            if (!state.running) break;
            studio.train.showRecordHud(n, `【${gestureName}】${cue}`);
            studio.logMsg(`引导录制【${gestureName}】${cue}：倒计时 ${n}...`);
            await sleep(500);
          }
          if (!state.running) break;

          dom.videoStage.classList.remove("rec-prep");
          dom.videoStage.classList.add("rec-live");
          dom.recHud.classList.remove("show");
          dom.recPill.classList.add("show");
          dom.recBarWrap.classList.add("show");

          const durationMs = 1000;
          const recStart = performance.now();
          state.recordedFrames = [];
          state.recording = true;

          const updateRecProgress = () => {
            const elapsed = Math.min(durationMs, performance.now() - recStart);
            const remain = Math.max(0, (durationMs - elapsed) / 1000);
            studio.train.updateLiveGuideBanner(`🎬 ${cue}`, cues.map((_, i) => `第 ${i + 1} 条`), idx);
            dom.recPillText.textContent = `REC (${idx + 1}/${cues.length}) ${remain.toFixed(1)}s · ${state.recordedFrames.length}帧`;
            dom.recBarFill.style.width = `${(elapsed / durationMs) * 100}%`;
          };
          updateRecProgress();
          recTickTimer = setInterval(updateRecProgress, 50);

          await sleep(durationMs);
          state.recording = false;
          if (recTickTimer) { clearInterval(recTickTimer); recTickTimer = null; }
          studio.train.clearRecordVisuals();

          if (!state.running) break;
          if (state.recordedFrames.length < 6) {
            dom.videoStage.classList.add("rec-prep");
            studio.train.showRecordHud("⚠ 帧数不足", `第 ${idx + 1} 条仅捕获 ${state.recordedFrames.length} 帧，已跳过`, "warn");
            studio.logMsg(`第 ${idx + 1} 条仅捕获 ${state.recordedFrames.length} 帧，未保存，请确保手部在画面中。`);
            await sleep(800);
            continue;
          }

          const res = await fetch(`/api/custom-gestures/${encodeURIComponent(gestureId)}/samples`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ frames: state.recordedFrames, num_slices: 1 }),
          });
          const data = await res.json();
          if (!res.ok) {
            studio.logMsg("保存样本失败: " + (data.detail || `HTTP ${res.status}`));
          } else {
            savedCount++;
            dom.videoStage.classList.add("rec-done");
            studio.train.showRecordHud(`✓ 第 ${idx + 1}/${cues.length} 条完成`, `【${gestureName}】累计 ${data.count} 条 · 已即时激活`, "done");
            studio.logMsg(`【${gestureName}】已保存第 ${data.count} 条动态样本（${state.recordedFrames.length} 帧）。`);
            if (data.quality && Array.isArray(data.quality.warnings) && data.quality.warnings.length) {
              studio.logMsg(`⚠ 样本质量提醒：${data.quality.warnings.join(" ")}`);
            }
            await fetchCustomGestures();
            await sleep(650);
          }
        }
        if (savedCount > 0) {
          await studio.ws.fetchStatus();
          studio.logMsg(`完成【${gestureName}】多角度录制（新增 ${savedCount} 条），可立即试测或点击「🎯 高精度融合训练」开启 3D 视角增强训练！`);
        }
      } finally {
        if (recTickTimer) clearInterval(recTickTimer);
        state.recording = false;
        state.isRecordBusy = false;
        studio.train.clearRecordVisuals();
        studio.train.setRecordBtnsDisabled(!state.running);
        btnCgSaveAndRec.disabled = false;
      }
    }

    function renderCustomGestureList() {
      cgList.innerHTML = "";
      if (!state.customGestures.length) {
        cgList.innerHTML = `<div class="cg-empty">暂未录入自定义手势。<br/>点击上方 <b>「＋ 录入新手势」</b> 开始引导录制，原有 11 类内置手势会自动保留。</div>`;
        return;
      }
      state.customGestures.forEach((g) => {
        const card = document.createElement("div");
        card.className = "cg-card" + (g.enabled ? "" : " disabled");

        const modeBadge =
          g.mode === "finetuned"
            ? `<span class="cg-badge tuned">🎯 已融合微调</span>`
            : g.mode === "prototype"
              ? `<span class="cg-badge proto">⚡ 秒级原型</span>`
              : g.mode === "disabled"
                ? `<span class="cg-badge kind">已暂停</span>`
                : `<span class="cg-badge need">待录制</span>`;

        const kindText = g.kind === "dynamic" ? "动态" : "静态";
        const mirrorBadge = g.mirror_hands ? `<span class="cg-badge kind">🪞 双手镜像</span>` : "";
        const recBtnText =
          g.kind === "static"
            ? (g.clip_count > 0 ? "● 补录视角 (4s)" : "● 6 秒多角度录制")
            : (g.clip_count > 0 ? "● 补录 2 条" : "● 快速连录 3 条");
        const pcLabel = labels.formatPcActionLabel(g.pc_action, state.pcActionPresets);
        const semLabel = labels.formatSemActionLabel(g.semantic_action, state.semanticActionPresets);

        let bindHtml = "";
        if (pcLabel) bindHtml += `<span class="cg-bind-pill">💻 ${pcLabel}</span>`;
        if (semLabel) bindHtml += `<span class="cg-bind-pill sci">🔬 ${semLabel}</span>`;
        if (!bindHtml) bindHtml = `<span style="color:var(--muted);">未绑定控制动作（仅识别展示）</span>`;

        card.innerHTML = `
          <div class="cg-card-head">
            <div class="cg-card-name">
              <span>${g.name}</span>
              <span class="cg-badge kind">${kindText} · ${g.clip_count} 视角</span>
              ${mirrorBadge}
              ${modeBadge}
            </div>
          </div>
          <div class="cg-bindings">${bindHtml}</div>
          <div class="cg-card-actions">
            <button type="button" class="cg-act-rec">${recBtnText}</button>
            <button type="button" class="secondary cg-act-edit">编辑绑定</button>
            <button type="button" class="secondary cg-act-toggle">${g.enabled ? "暂停" : "启用"}</button>
            <button type="button" class="danger cg-act-del">删除</button>
          </div>
        `;

        card.querySelector(".cg-act-rec").onclick = () =>
          recordCustomGestureClips(g.id, g.name, g.kind, g.clip_count > 0);
        card.querySelector(".cg-act-edit").onclick = () => openCgForm(g);
        card.querySelector(".cg-act-toggle").onclick = async () => {
          await fetch(`/api/custom-gestures/${encodeURIComponent(g.id)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: !g.enabled }),
          });
          await fetchCustomGestures();
          await studio.ws.fetchStatus();
        };
        card.querySelector(".cg-act-del").onclick = async () => {
          if (!window.confirm(`确定删除自定义手势【${g.name}】及其录制的样本吗？（不会影响内置 11 类手势）`)) return;
          await fetch(`/api/custom-gestures/${encodeURIComponent(g.id)}`, { method: "DELETE" });
          await fetchCustomGestures();
          await studio.ws.fetchStatus();
          studio.logMsg(`已删除自定义手势【${g.name}】。`);
        };
        cgList.appendChild(card);
      });
    }

    async function fetchCustomGestures() {
      try {
        const res = await fetch("/api/custom-gestures");
        if (!res.ok) return;
        const data = await res.json();
        state.customGestures = data.gestures || [];
        state.customGestureMap = {};
        state.customGestures.forEach((g) => { state.customGestureMap[g.id] = g; });
        state.pcActionPresets = data.pc_action_presets || [];
        state.semanticActionPresets = data.semantic_action_presets || [];
        populateActionSelects();
        renderCustomGestureList();
      } catch (_) {}
    }

    function bindEvents() {
      cgKindSelect.onchange = () => {
        if (!cgEditingId) cgMirrorCheck.checked = cgKindSelect.value === "static";
        updateCgRecBtnLabel();
      };
      tabBtnCustom.onclick = () => {
        switchDrawerTab("custom");
        if (studio.train.shouldAutoShowRecTips()) studio.train.openRecTipsModal();
      };
      tabBtnBuiltin.onclick = () => {
        switchDrawerTab("builtin");
        if (studio.train.shouldAutoShowRecTips()) studio.train.openRecTipsModal();
      };
      cgPcActionSelect.onchange = () => {
        cgHotkeyWrap.style.display = cgPcActionSelect.value === "hotkey" ? "block" : "none";
      };
      cgThresholdRange.oninput = () => {
        cgThresholdVal.textContent = Number(cgThresholdRange.value).toFixed(2);
      };
      btnCgNew.onclick = () => openCgForm(null);
      btnCgFormClose.onclick = closeCgForm;

      btnCgSaveOnly.onclick = async () => {
        const g = await saveCgForm();
        if (g) closeCgForm();
      };
      btnCgSaveAndRec.onclick = async () => {
        const isEdit = Boolean(cgEditingId);
        const g = await saveCgForm();
        if (!g) return;
        closeCgForm();
        await recordCustomGestureClips(g.id, g.name, g.kind, isEdit);
      };

      btnCgFinetune.onclick = async () => {
        const wantShapeBranch = Boolean(dom.useShapeBranchEl.checked);
        const totalEpochs = 16;
        btnCgFinetune.disabled = true;
        dom.btnTrain.disabled = true;
        const tStart = performance.now();
        studio.train.setTrainProgressUI(2, "正在启动增量融合训练（保留内置 11 类手势）...", "running");
        studio.logMsg("正在执行增量融合训练：保留全部内置 11 类手势，并将自定义手势微调入主模型...");

        const pollTimer = studio.train.startProgressPoller(tStart, "融合训练中...");
        try {
          const res = await fetch("/api/custom-gestures/finetune", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ epochs: totalEpochs, use_shape_branch: wantShapeBranch }),
          });
          const data = await res.json();
          const elapsedSec = ((performance.now() - tStart) / 1000).toFixed(1);
          if (!res.ok) {
            const errDetail = data.detail || `HTTP ${res.status}`;
            studio.train.setTrainProgressUI(100, `融合训练失败（${elapsedSec}s）：${errDetail}`, "err");
            studio.logMsg("融合训练失败: " + errDetail);
          } else {
            await fetchCustomGestures();
            await studio.ws.fetchStatus();
            const valPct = typeof data.val_acc === "number" ? ` · 验证 ${(data.val_acc * 100).toFixed(1)}%` : "";
            studio.train.setTrainProgressUI(
              100,
              `增量融合训练完成（内置 ${data.builtin_count} 类 + 自定义 ${data.custom_count} 类 · 训练 ${(data.train_acc * 100).toFixed(1)}%${valPct} · ${elapsedSec}s）`,
              "done"
            );
            studio.logMsg(`增量融合训练完成！已保留全部 ${data.builtin_count} 类内置手势并融合 ${data.custom_count} 类自定义手势${valPct}。`);
          }
        } catch (err) {
          const elapsedSec = ((performance.now() - tStart) / 1000).toFixed(1);
          studio.train.setTrainProgressUI(100, `融合训练异常（${elapsedSec}s）：${err.message}`, "err");
          studio.logMsg("融合训练异常: " + err.message);
        } finally {
          clearInterval(pollTimer);
          btnCgFinetune.disabled = false;
          dom.btnTrain.disabled = false;
        }
      };
    }

    return {
      bindEvents,
      switchDrawerTab,
      openCgForm,
      closeCgForm,
      fetchCustomGestures,
      renderCustomGestureList,
      recordCustomGestureClips,
    };
  }

  return { create };
});
