/**
 * studio-train.js — Built-in gesture timed & multi-angle recording HUD,
 * recording tips modal, preset chips, full retrain + progress polling,
 * sample clearing, and previous-checkpoint restore for Web Studio.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.StudioTrain = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  const REC_TIPS_STORAGE_KEY = "showRecTipsOnTabClickV1";

  function create(studio) {
    const { dom, state, labels, sleep } = studio;

    const recGuideBanner = document.getElementById("recGuideBanner");
    const recGuideMain = document.getElementById("recGuideMain");
    const recGuideSteps = document.getElementById("recGuideSteps");
    const btnRecordMulti = document.getElementById("btnRecordMulti");
    const btnRestoreCkpt = document.getElementById("btnRestoreCkpt");

    const recTipsModal = document.getElementById("recTipsModal");
    const btnCloseRecTips = document.getElementById("btnCloseRecTips");
    const btnConfirmRecTips = document.getElementById("btnConfirmRecTips");
    const chkRecTipsMute = document.getElementById("chkRecTipsMute");
    const advShowRecTips = document.getElementById("advShowRecTips");
    const btnOpenRecTipsFromAdv = document.getElementById("btnOpenRecTipsFromAdv");

    let recTipsAutoShow = true;
    try {
      const saved = localStorage.getItem(REC_TIPS_STORAGE_KEY);
      if (saved === "0" || saved === "false") recTipsAutoShow = false;
    } catch (_) {}

    function zhLabel(name) {
      return labels.zhLabel(name, state.customGestureMap);
    }

    function updateBuiltinMultiBtnLabel() {
      if (!btnRecordMulti) return;
      const lbl = labels.toInternalLabel(dom.labelInput.value.trim());
      if (labels.isDynamicBuiltinLabel(lbl)) {
        btnRecordMulti.textContent = "🎬 3 条多角度快速连录（动态防回手）";
        btnRecordMulti.title = "分 3 次独立录制（每次 1 秒），中间自动停顿以便回手，避免把回手动作混入训练样本";
      } else {
        btnRecordMulti.textContent = "🌀 6 秒多角度录制 (4 视角)";
        btnRecordMulti.title = "1 次 6 秒慢转手腕（每个角度 1.5 秒），自动切出 4 个视角（适合静态手势）";
      }
    }

    function renderChips() {
      const names = Array.from(new Set([...labels.PRESETS, ...Object.keys(state.recordedCounts)]));
      dom.presetChips.innerHTML = "";
      names.forEach((name) => {
        const el = document.createElement("span");
        const cnt = state.recordedCounts[name] || 0;
        el.className = "chip" + (labels.toInternalLabel(dom.labelInput.value) === name ? " active" : "");
        el.textContent = cnt > 0 ? `${zhLabel(name)}（${cnt}）` : zhLabel(name);
        el.onclick = () => {
          dom.labelInput.value = zhLabel(name);
          renderChips();
        };
        dom.presetChips.appendChild(el);
      });
      updateBuiltinMultiBtnLabel();
    }

    function setRecordBtnsDisabled(disabled) {
      dom.btnRecord.disabled = disabled;
      if (btnRecordMulti) btnRecordMulti.disabled = disabled;
    }

    function updateLiveGuideBanner(mainText, stepLabels = [], activeIdx = -1) {
      if (!recGuideBanner) return;
      recGuideMain.textContent = mainText;
      if (stepLabels.length) {
        recGuideSteps.innerHTML = stepLabels
          .map((lbl, idx) => {
            const cls = idx < activeIdx ? "done" : (idx === activeIdx ? "active" : "");
            return `<span class="rec-guide-step ${cls}">${lbl}</span>`;
          })
          .join("");
        recGuideSteps.style.display = "flex";
      } else {
        recGuideSteps.style.display = "none";
      }
      recGuideBanner.classList.add("show");
    }

    function clearRecordVisuals() {
      dom.videoStage.classList.remove("rec-prep", "rec-live", "rec-done");
      dom.recHud.classList.remove("show");
      if (recGuideBanner) recGuideBanner.classList.remove("show");
      dom.recBig.className = "rec-big";
      dom.recPill.classList.remove("show");
      dom.recBarWrap.classList.remove("show");
      dom.recBarFill.style.width = "0%";
    }

    function showRecordHud(bigText, subText, bigClass = "") {
      dom.recBig.className = "rec-big" + (bigClass ? " " + bigClass : "");
      dom.recBig.style.animation = "none";
      void dom.recBig.offsetWidth;
      dom.recBig.style.animation = "";
      dom.recBig.textContent = bigText;
      dom.recSub.textContent = subText;
      dom.recHud.classList.add("show");
    }

    function setTrainProgressUI(pct, text, stateClass = "running") {
      const clamped = Math.max(0, Math.min(100, Math.round(pct)));
      dom.trainProgressWrap.classList.add("show");
      dom.trainProgressWrap.classList.remove("running", "done", "err");
      if (stateClass) dom.trainProgressWrap.classList.add(stateClass);
      dom.trainProgressFill.style.width = `${clamped}%`;
      dom.trainProgressPct.textContent = `${clamped}%`;
      dom.trainProgressText.textContent = text;
    }

    function startProgressPoller(tStart, fallbackMsg = "训练中...") {
      let pollInFlight = false;
      return setInterval(async () => {
        if (pollInFlight) return;
        pollInFlight = true;
        try {
          const pr = await fetch("/api/train/progress");
          if (pr.ok) {
            const p = await pr.json();
            const elapsedSec = ((performance.now() - tStart) / 1000).toFixed(1);
            const pct = Math.max(2, Math.min(99, (Number(p.progress) || 0) * 100));
            if (p.running || p.stage === "training" || p.stage === "preparing" || p.stage === "compiling") {
              setTrainProgressUI(pct, `${p.message || fallbackMsg} · 已用 ${elapsedSec}s`, "running");
            }
          }
        } catch (_) {
        } finally {
          pollInFlight = false;
        }
      }, 250);
    }

    // ---- Recording Tips Modal ----
    function syncRecTipsPrefUI() {
      if (chkRecTipsMute) chkRecTipsMute.checked = !recTipsAutoShow;
      if (advShowRecTips) advShowRecTips.checked = recTipsAutoShow;
    }

    function setRecTipsAutoShow(enabled) {
      recTipsAutoShow = Boolean(enabled);
      try {
        localStorage.setItem(REC_TIPS_STORAGE_KEY, recTipsAutoShow ? "1" : "0");
      } catch (_) {}
      syncRecTipsPrefUI();
    }

    function openRecTipsModal() {
      syncRecTipsPrefUI();
      if (recTipsModal) recTipsModal.classList.add("open");
    }

    function closeRecTipsModal() {
      if (recTipsModal) recTipsModal.classList.remove("open");
    }

    // ---- Built-in Timed & Multi-Angle Recording ----
    async function startTimedRecord() {
      if (state.isRecordBusy || !state.running) return;
      const raw = dom.labelInput.value.trim();
      if (!raw) { studio.logMsg("请先输入手势名称！"); return; }
      const label = labels.toInternalLabel(raw);
      state.isRecordBusy = true;
      setRecordBtnsDisabled(true);

      let recTickTimer = null;
      try {
        clearRecordVisuals();
        dom.videoStage.classList.add("rec-prep");
        for (const n of ["3", "2", "1"]) {
          if (!state.running) return;
          showRecordHud(n, `准备录制【${raw}】— 请先把手指摆到起始位置`);
          studio.logMsg(`准备录制 [${raw}]：倒计时 ${n}... 请先将手摆到起始位置`);
          await sleep(550);
        }
        if (!state.running) return;

        dom.videoStage.classList.remove("rec-prep");
        dom.videoStage.classList.add("rec-live");
        dom.recHud.classList.remove("show");
        dom.recPill.classList.add("show");
        dom.recBarWrap.classList.add("show");

        const durationMs = 1000;
        const recStart = performance.now();
        state.recordedFrames = [];
        state.recording = true;
        studio.logMsg(`● 正在录制 [${raw}]（1.0 秒），请一次性做完该动作，不要中途回手！`);

        const updateRecProgress = () => {
          const elapsed = Math.min(durationMs, performance.now() - recStart);
          const remain = Math.max(0, (durationMs - elapsed) / 1000);
          dom.recPillText.textContent = `REC  ${remain.toFixed(1)}s · ${state.recordedFrames.length} 帧`;
          dom.recBarFill.style.width = `${(elapsed / durationMs) * 100}%`;
        };
        updateRecProgress();
        recTickTimer = setInterval(updateRecProgress, 50);

        await sleep(durationMs);
        state.recording = false;
        if (recTickTimer) { clearInterval(recTickTimer); recTickTimer = null; }
        dom.recPill.classList.remove("show");
        dom.recBarWrap.classList.remove("show");
        dom.videoStage.classList.remove("rec-live");

        if (!state.running) return;
        if (state.recordedFrames.length < 6) {
          dom.videoStage.classList.add("rec-prep");
          showRecordHud("⚠ 帧数不足", `仅捕获 ${state.recordedFrames.length} 帧，请确保手在画面中`, "warn");
          studio.logMsg(`录制失败：仅捕获到 ${state.recordedFrames.length} 帧，请确保手部在画面中。`);
          await sleep(900);
          return;
        }

        const checkMsg = labels.inspectRecordedClip(label, state.recordedFrames);
        const hasWarn = checkMsg.includes("⚠");
        const res = await fetch("/api/samples", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ label, frames: state.recordedFrames }),
        });
        const data = await res.json();
        if (!res.ok) {
          studio.logMsg("保存失败: " + data.detail);
        } else {
          state.recordedCounts = data.recorded_counts;
          renderChips();
          studio.logMsg(`已保存 [${raw}] 第 ${data.count} 条（${state.recordedFrames.length} 帧，${checkMsg}）。`);
          dom.videoStage.classList.add(hasWarn ? "rec-prep" : "rec-done");
          showRecordHud(
            hasWarn ? "⚠ 已保存(注意方向)" : `✓ 已保存 #${data.count}`,
            `【${raw}】捕获 ${state.recordedFrames.length} 帧`,
            hasWarn ? "warn" : "done"
          );
          await sleep(850);
        }
      } finally {
        if (recTickTimer) clearInterval(recTickTimer);
        state.recording = false;
        state.isRecordBusy = false;
        clearRecordVisuals();
        setRecordBtnsDisabled(!state.running);
      }
    }

    async function startBuiltinMultiAngleRecord() {
      if (state.isRecordBusy || !state.running) return;
      const raw = dom.labelInput.value.trim();
      if (!raw) { studio.logMsg("请先选择或输入手势名称！"); return; }
      const label = labels.toInternalLabel(raw);
      state.isRecordBusy = true;
      setRecordBtnsDisabled(true);
      let recTickTimer = null;
      try {
        if (labels.isDynamicBuiltinLabel(label)) {
          const cues = [
            "第 1/3 条 · 正面自然做 1 次（勿回手）",
            "第 2/3 条 · 略偏左换角度做 1 次",
            "第 3/3 条 · 略偏右或稍远做 1 次",
          ];
          let savedCount = 0;
          for (let idx = 0; idx < cues.length; idx++) {
            if (!state.running) break;
            const cue = cues[idx];
            clearRecordVisuals();
            dom.videoStage.classList.add("rec-prep");
            for (const n of ["2", "1"]) {
              if (!state.running) break;
              showRecordHud(n, `【${raw}】${cue} — 先把手放回起始位`);
              await sleep(550);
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
              updateLiveGuideBanner(`🎬 ${cue}`, ["第 1 条", "第 2 条", "第 3 条"], idx);
              dom.recPillText.textContent = `REC (${idx + 1}/3) ${remain.toFixed(1)}s · ${state.recordedFrames.length}帧`;
              dom.recBarFill.style.width = `${(elapsed / durationMs) * 100}%`;
            };
            updateRecProgress();
            recTickTimer = setInterval(updateRecProgress, 50);

            await sleep(durationMs);
            state.recording = false;
            if (recTickTimer) { clearInterval(recTickTimer); recTickTimer = null; }
            clearRecordVisuals();

            if (!state.running) break;
            if (state.recordedFrames.length < 6) {
              dom.videoStage.classList.add("rec-prep");
              showRecordHud("⚠ 帧数不足", `第 ${idx + 1} 条仅捕获 ${state.recordedFrames.length} 帧，已跳过`, "warn");
              await sleep(800);
              continue;
            }
            const checkMsg = labels.inspectRecordedClip(label, state.recordedFrames);
            const hasWarn = checkMsg.includes("⚠");
            const res = await fetch("/api/samples", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ label, frames: state.recordedFrames, num_slices: 1 }),
            });
            const data = await res.json();
            if (!res.ok) {
              studio.logMsg("保存失败: " + (data.detail || `HTTP ${res.status}`));
            } else {
              savedCount++;
              state.recordedCounts = data.recorded_counts || state.recordedCounts;
              renderChips();
              dom.videoStage.classList.add(hasWarn ? "rec-prep" : "rec-done");
              showRecordHud(
                hasWarn ? "⚠ 已保存(注意方向)" : `✓ 第 ${idx + 1}/3 条完成`,
                `【${raw}】累计 ${data.count} 条`,
                hasWarn ? "warn" : "done"
              );
              studio.logMsg(`已保存【${raw}】第 ${data.count} 条（${state.recordedFrames.length} 帧，${checkMsg}）。`);
              await sleep(750);
            }
          }
          if (savedCount > 0) {
            studio.logMsg(`完成【${raw}】3 条动态多角度录制（新增 ${savedCount} 条），点击「全量重训并热加载」生效。`);
          }
          return;
        }

        // Static built-in gestures: 1-shot 6s slow wrist turn -> auto-sliced into 4 viewpoints
        clearRecordVisuals();
        dom.videoStage.classList.add("rec-prep");
        for (const n of ["2", "1"]) {
          if (!state.running) return;
          showRecordHud(n, `【${raw}】保持姿势，录制时跟着上方提示慢慢转动手腕`);
          await sleep(550);
        }
        if (!state.running) return;

        dom.videoStage.classList.remove("rec-prep");
        dom.videoStage.classList.add("rec-live");
        dom.recHud.classList.remove("show");
        dom.recPill.classList.add("show");
        dom.recBarWrap.classList.add("show");

        const durationMs = 6000;
        const recStart = performance.now();
        state.recordedFrames = [];
        state.recording = true;
        const steps = ["① 正面", "② 向左转", "③ 向右转", "④ 微倾/翻背"];
        const stageInfo = (ratio) => {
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
          updateLiveGuideBanner(st.text, steps, st.idx);
          dom.recPillText.textContent = `REC ${remain.toFixed(1)}s · ${state.recordedFrames.length}帧`;
          dom.recBarFill.style.width = `${ratio * 100}%`;
        };
        updateRecProgress();
        recTickTimer = setInterval(updateRecProgress, 50);

        await sleep(durationMs);
        state.recording = false;
        if (recTickTimer) { clearInterval(recTickTimer); recTickTimer = null; }
        clearRecordVisuals();

        if (!state.running) return;
        if (state.recordedFrames.length < 10) {
          dom.videoStage.classList.add("rec-prep");
          showRecordHud("⚠ 帧数不足", `仅捕获 ${state.recordedFrames.length} 帧，请确保手部在画面中`, "warn");
          await sleep(900);
          return;
        }

        const res = await fetch("/api/samples", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ label, frames: state.recordedFrames, num_slices: 4 }),
        });
        const data = await res.json();
        if (!res.ok) {
          studio.logMsg("保存失败: " + (data.detail || `HTTP ${res.status}`));
        } else {
          state.recordedCounts = data.recorded_counts || state.recordedCounts;
          renderChips();
          const slices = data.added_slices || 1;
          dom.videoStage.classList.add("rec-done");
          showRecordHud(`✓ 已切出 ${slices} 个视角`, `【${raw}】累计 ${data.count} 条`, "done");
          studio.logMsg(`已为【${raw}】多角度切出 ${slices} 条样本（累计 ${data.count} 条），点击「全量重训并热加载」生效。`);
          await sleep(900);
        }
      } finally {
        if (recTickTimer) clearInterval(recTickTimer);
        state.recording = false;
        state.isRecordBusy = false;
        clearRecordVisuals();
        setRecordBtnsDisabled(!state.running);
      }
    }

    function bindEvents() {
      dom.btnRecord.onclick = startTimedRecord;
      if (btnRecordMulti) btnRecordMulti.onclick = startBuiltinMultiAngleRecord;
      dom.labelInput.addEventListener("input", updateBuiltinMultiBtnLabel);

      window.addEventListener("keydown", (e) => {
        const tag = document.activeElement ? document.activeElement.tagName : "";
        const isTyping =
          document.activeElement === dom.labelInput ||
          (tag === "INPUT" && document.activeElement.type === "text") ||
          tag === "TEXTAREA";
        if (isTyping || e.metaKey || e.ctrlKey || e.altKey) return;
        if (e.code === "Space" && state.running && !state.isRecordBusy) {
          e.preventDefault();
          startTimedRecord();
        } else if (e.code === "KeyG" && !e.repeat) {
          e.preventDefault();
          studio.ws.setControlEnabled(!state.controlConfig.enabled, true);
        } else if (e.code === "KeyO" && !e.repeat) {
          e.preventDefault();
          studio.ws.toggleDesktopOverlay();
        }
      });

      dom.btnTrain.onclick = async () => {
        const wantShapeBranch = Boolean(dom.useShapeBranchEl.checked);
        const totalEpochs = 22;
        dom.btnTrain.disabled = true;
        dom.useShapeBranchEl.disabled = true;
        const modeDesc = wantShapeBranch ? "骨架 GCN + 相对形状分支" : "纯骨架 GCN";
        const tStart = performance.now();
        setTrainProgressUI(2, `正在启动训练（${modeDesc}，共 ${totalEpochs} 轮）...`, "running");
        studio.logMsg(`正在使用真实录制样本训练手势模型（${modeDesc}，含速度特征与类别均衡增强）...`);

        const pollTimer = startProgressPoller(tStart, "训练中...");
        try {
          const res = await fetch("/api/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ epochs: totalEpochs, use_shape_branch: wantShapeBranch }),
          });
          const rawText = await res.text();
          let data = {};
          try {
            data = rawText ? JSON.parse(rawText) : {};
          } catch (_) {
            data = { detail: rawText.slice(0, 240) || `HTTP ${res.status}` };
          }
          const elapsedSec = ((performance.now() - tStart) / 1000).toFixed(1);
          if (!res.ok) {
            const errDetail = data.detail || rawText.slice(0, 240) || `HTTP ${res.status}`;
            setTrainProgressUI(100, `训练失败（${elapsedSec}s）：${errDetail}`, "err");
            studio.logMsg("训练失败: " + errDetail);
          } else {
            studio.ws.resetShapeBranchSync();
            await studio.ws.fetchStatus();
            const zhNames = data.labels.map(zhLabel).join("、");
            const branchStatus = data.use_shape_branch ? "已启用相对形状分支检测" : "纯骨架 GCN";
            setTrainProgressUI(
              100,
              `训练完成并已热加载（${branchStatus} · 准确率 ${(data.train_acc * 100).toFixed(1)}% · 用时 ${elapsedSec}s）`,
              "done"
            );
            studio.logMsg(`训练完成并已热加载（${branchStatus}，${data.params_m}M）！类别: ${zhNames} | 训练集准确率: ${(data.train_acc * 100).toFixed(1)}%`);
          }
        } catch (err) {
          const elapsedSec = ((performance.now() - tStart) / 1000).toFixed(1);
          setTrainProgressUI(100, `训练请求异常（${elapsedSec}s）：${err.message}`, "err");
          studio.logMsg("训练异常: " + err.message);
        } finally {
          clearInterval(pollTimer);
          dom.btnTrain.disabled = false;
          dom.useShapeBranchEl.disabled = false;
        }
      };

      dom.btnClearOne.onclick = async () => {
        const raw = dom.labelInput.value.trim();
        if (!raw) { studio.logMsg("请先选择或输入要清空的手势类别。"); return; }
        const label = labels.toInternalLabel(raw);
        const res = await fetch(`/api/samples/${encodeURIComponent(label)}`, { method: "DELETE" });
        const data = await res.json();
        state.recordedCounts = data.recorded_counts || {};
        renderChips();
        studio.logMsg(`已清空 [${raw}] 的录制样本，可直接重新录制。`);
      };

      dom.btnClear.onclick = async () => {
        if (!window.confirm("确定要清空全部录制样本（含内置 11 类样本）吗？此操作不可撤销。")) return;
        await fetch("/api/samples", { method: "DELETE" });
        state.recordedCounts = {};
        renderChips();
        if (studio.custom) await studio.custom.fetchCustomGestures();
        studio.logMsg("已清空所有录制样本。");
      };

      if (btnRestoreCkpt) {
        btnRestoreCkpt.onclick = async () => {
          if (!window.confirm("确定回滚到上一次训练/微调之前的模型权重吗？")) return;
          btnRestoreCkpt.disabled = true;
          try {
            const res = await fetch("/api/train/restore", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ target: "previous" }),
            });
            const data = await res.json();
            if (!res.ok) {
              studio.logMsg("恢复权重失败: " + (data.detail || `HTTP ${res.status}`));
            } else {
              if (studio.custom) await studio.custom.fetchCustomGestures();
              await studio.ws.fetchStatus();
              setTrainProgressUI(100, `已恢复上一版模型权重（共 ${(data.labels || []).length} 类）`, "done");
              studio.logMsg(`已恢复上一版模型权重（共 ${(data.labels || []).length} 类）。`);
            }
          } catch (err) {
            studio.logMsg("恢复权重异常: " + err.message);
          } finally {
            btnRestoreCkpt.disabled = false;
          }
        };
      }

      syncRecTipsPrefUI();
      if (chkRecTipsMute) chkRecTipsMute.onchange = () => setRecTipsAutoShow(!chkRecTipsMute.checked);
      if (advShowRecTips) advShowRecTips.onchange = () => setRecTipsAutoShow(advShowRecTips.checked);
      if (btnCloseRecTips) btnCloseRecTips.onclick = closeRecTipsModal;
      if (btnConfirmRecTips) btnConfirmRecTips.onclick = closeRecTipsModal;
      if (btnOpenRecTipsFromAdv) {
        btnOpenRecTipsFromAdv.onclick = () => {
          if (typeof studio.closeAdvModal === "function") studio.closeAdvModal();
          openRecTipsModal();
        };
      }
      if (recTipsModal) {
        recTipsModal.addEventListener("click", (e) => {
          if (e.target === recTipsModal) closeRecTipsModal();
        });
        window.addEventListener("keydown", (e) => {
          if (e.key === "Escape" && recTipsModal.classList.contains("open")) closeRecTipsModal();
        });
      }
    }

    return {
      bindEvents,
      renderChips,
      updateBuiltinMultiBtnLabel,
      setRecordBtnsDisabled,
      updateLiveGuideBanner,
      clearRecordVisuals,
      showRecordHud,
      setTrainProgressUI,
      startProgressPoller,
      startTimedRecord,
      startBuiltinMultiAngleRecord,
      openRecTipsModal,
      closeRecTipsModal,
      shouldAutoShowRecTips: () => recTipsAutoShow,
    };
  }

  return { create };
});
