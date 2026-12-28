const STOCK_META = {
  "80gsm_newsprint": {
    id: "80gsm_newsprint",
    surface: "01_newsprint_crisp",
    label: "80GSM NEWSPRINT",
  },
  "115gsm_blueback": {
    id: "115gsm_blueback",
    surface: "04_blueback_broad_domes",
    label: "115GSM BLUEBACK",
  },
};

const TOOL_LABELS = {
  tear: "Tear",
  heal: "Heal",
  move: "Move",
  blister: "Blister",
  paste: "Paste",
  crease: "Crease",
  orbit: "Orbit",
};

const TOOL_SHORTCUTS = {
  t: "tear",
  h: "heal",
  v: "move",
  b: "blister",
  p: "paste",
  c: "crease",
};

const SLIDER_SPECS = [
  { id: "layerScale", valId: "layerScaleVal", key: "layerScale", unit: "%", scale: 0.01, decimals: 0 },
  { id: "wetGlaze", valId: "wetGlazeVal", key: "wetGlaze", unit: "%", scale: 0.01, decimals: 0 },
  { id: "blisters", valId: "blistersVal", key: "blisters", unit: "%", scale: 0.01, decimals: 0 },
  { id: "creaseDepth", valId: "creaseDepthVal", key: "creaseDepth", unit: "%", scale: 0.01, decimals: 0 },
  { id: "ageing", valId: "ageingVal", key: "ageing", unit: "%", scale: 0.01, decimals: 0 },
  { id: "tearBevel", valId: "tearBevelVal", key: "tearBevel", unit: "mm", scale: 1, decimals: 2 },
  { id: "brushSize", valId: "brushSizeVal", key: "brushSize", unit: "mm", scale: 1, decimals: 0 },
  { id: "aiPolishMix", valId: "aiPolishMixVal", key: "aiPolishMix", unit: "%", scale: 0.01, decimals: 0 },
];

function isTypingTarget(target) {
  if (!target) return false;
  const tag = target.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable) return true;
  if (tag === "INPUT") {
    return (
      target.type !== "range" &&
      target.type !== "button" &&
      target.type !== "checkbox" &&
      target.type !== "radio" &&
      target.type !== "file"
    );
  }
  return false;
}

function formatSliderValue(raw, spec) {
  const num = Number(raw);
  const text = spec.decimals > 0 ? num.toFixed(spec.decimals) : String(Math.round(num));
  return `${text} ${spec.unit}`;
}

function updateSliderTrackFill(inputEl) {
  const min = Number(inputEl.min || 0);
  const max = Number(inputEl.max || 100);
  const val = Number(inputEl.value || 0);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  inputEl.style.setProperty("--pct", `${Math.max(0, Math.min(100, pct)).toFixed(2)}%`);
}

function formatMMSS(totalSeconds) {
  const sec = Math.max(0, Math.floor(Number(totalSeconds) || 0));
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

/**
 * Initialize studio controls, sliders, orbital gimbal, HUD, and keyboard shortcuts.
 */
export function initUI(callbacks = {}) {
  const cb = callbacks || {};

  const stage = document.getElementById("stage");
  const brushCursor = document.getElementById("brushCursor");
  let lastCursorSize = -1;
  let cursorVisible = false;
  if (brushCursor) {
    brushCursor.style.left = "0px";
    brushCursor.style.top = "0px";
    brushCursor.style.willChange = "transform";
  }

  const gimbalRing = document.getElementById("gimbalRing");
  const gimbalPuck = document.getElementById("gimbalPuck");
  const gimbalRay = document.getElementById("gimbalRay");
  const gimbalReadout = document.getElementById("gimbalReadout");

  const topUndoBtn = document.getElementById("topUndoBtn");
  const topRedoBtn = document.getElementById("topRedoBtn");
  const mobileRailToggleBtn = document.getElementById("mobileRailToggleBtn");
  const rail = document.getElementById("rail");

  const exportMenuBtn = document.getElementById("exportMenuBtn");
  const exportMenu = document.getElementById("exportMenu");
  const export4kBtn = document.getElementById("export4kBtn");
  const recordBtn = document.getElementById("recordBtn");
  const recordLabel = document.getElementById("recordLabel");
  const recordingPill = document.getElementById("recordingPill");
  const recordingTimer = document.getElementById("recordingTimer");
  const recordingStopBtn = document.getElementById("recordingStopBtn");

  const shortcutsBtn = document.getElementById("shortcutsBtn");
  const shortcutsPop = document.getElementById("shortcutsPop");
  const shortcutsCloseBtn = document.getElementById("shortcutsCloseBtn");

  const studioToasts = document.getElementById("studioToasts");
  const stageModeHud = document.getElementById("stageModeHud");
  const aiStageBadge = document.getElementById("aiStageBadge");
  const aiStageExitBtn = document.getElementById("aiStageExitBtn");

  const presetRipBtn = document.getElementById("presetRipBtn");
  const clearRipBtn = document.getElementById("clearRipBtn");

  const state = {
    stock: "80gsm_newsprint",
    surface: "01_newsprint_crisp",
    zoom: "fit",
    viewMode: "3d",
    viewIndex: 4,
    tool: "tear",
    seamMode: 0,
    azimuthDeg: 35,
    elevationDeg: 24,
    recording: false,
    chromeHidden: false,
    panning: false,
    mobileRailOpen: false,
    params: {
      layerScale: 1.0,
      wetGlaze: 0.25,
      blisters: 0.25,
      creaseDepth: 0.62,
      ageing: 0.25,
      tearBevel: 0.95,
      brushSize: 28,
    },
  };

  const toolHudState = {
    toolLabel: TOOL_LABELS[state.tool] || "Tear",
    layerName: "Layer 2",
    layerVisible: true,
    brushMm: state.params.brushSize,
    viewMode: state.viewMode,
  };

  /* ── Stage HUD, Toasts & Status ──────────────────────────── */

  function renderStageModeHud() {
    if (!stageModeHud) return;
    const isHidden = toolHudState.layerVisible === false;
    const toolName = toolHudState.toolLabel || TOOL_LABELS[state.tool] || "Tear";
    const layer = toolHudState.layerName || "";
    const isNoBrush = state.tool === "move" || state.tool === "orbit" || toolName === "Move" || toolName === "Crease";

    if (isHidden) {
      stageModeHud.textContent = `⚠ ${toolName}${layer ? ` · ${layer}` : ""} (Hidden)`;
    } else if (isNoBrush) {
      stageModeHud.textContent = layer ? `${toolName} · ${layer}` : toolName;
    } else {
      const mm = Math.round(Number(toolHudState.brushMm ?? state.params.brushSize));
      stageModeHud.textContent = layer ? `${toolName} · ${mm} mm · ${layer}` : `${toolName} · ${mm} mm`;
    }
    stageModeHud.classList.toggle("is-warning", isHidden);
  }

  function setActiveToolInfo(info = {}) {
    if (info.toolLabel !== undefined) toolHudState.toolLabel = info.toolLabel;
    if (info.layerName !== undefined) toolHudState.layerName = info.layerName;
    if (info.layerVisible !== undefined) toolHudState.layerVisible = info.layerVisible;
    if (info.brushMm !== undefined) toolHudState.brushMm = info.brushMm;
    if (info.viewMode !== undefined) toolHudState.viewMode = info.viewMode;
    renderStageModeHud();
  }

  function setStatusBadge() {}

  function setUndoRedoState(canUndo, canRedo, counts = null) {
    const uDisabled = !canUndo;
    const rDisabled = !canRedo;
    if (topUndoBtn) topUndoBtn.disabled = uDisabled;
    if (topRedoBtn) topRedoBtn.disabled = rDisabled;

    const uTitle = counts && Number.isFinite(counts.undo) ? `Undo (⌘Z) · ${counts.undo}` : "Undo (⌘Z)";
    const rTitle = counts && Number.isFinite(counts.redo) ? `Redo (⌘⇧Z) · ${counts.redo}` : "Redo (⌘⇧Z)";
    if (topUndoBtn) topUndoBtn.title = uTitle;
    if (topRedoBtn) topRedoBtn.title = rTitle;
  }

  function toast(message, opts = {}) {
    if (!studioToasts || !message) return;
    const {
      type = "info",
      actionLabel = "",
      onAction = null,
      durationMs,
    } = opts;

    while (studioToasts.childElementCount >= 3) {
      studioToasts.firstElementChild?.remove();
    }

    const item = document.createElement("div");
    item.className = `studio-toast studio-toast--${type}`;
    item.setAttribute("role", type === "error" || type === "warn" ? "alert" : "status");

    const msgEl = document.createElement("span");
    msgEl.className = "studio-toast-msg";
    msgEl.textContent = String(message);
    item.appendChild(msgEl);

    let timerId = null;
    const dismiss = () => {
      if (timerId) {
        clearTimeout(timerId);
        timerId = null;
      }
      item.remove();
    };

    if (actionLabel && typeof onAction === "function") {
      const actionBtn = document.createElement("button");
      actionBtn.type = "button";
      actionBtn.className = "studio-toast-action";
      actionBtn.textContent = actionLabel;
      actionBtn.addEventListener("click", () => {
        dismiss();
        onAction();
      });
      item.appendChild(actionBtn);
    }

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "studio-toast-close";
    closeBtn.setAttribute("aria-label", "Dismiss notification");
    closeBtn.textContent = "×";
    closeBtn.addEventListener("click", dismiss);
    item.appendChild(closeBtn);

    studioToasts.appendChild(item);

    const ttl =
      durationMs !== undefined
        ? Number(durationMs)
        : type === "error"
          ? 6500
          : type === "warn"
            ? 4500
            : 3200;
    if (ttl > 0) {
      timerId = setTimeout(dismiss, ttl);
    }
  }

  /* ── Stock ───────────────────────────────────────────────── */

  function setStock(stockId, notify = false) {
    const meta = STOCK_META[stockId] || STOCK_META["80gsm_newsprint"];
    state.stock = meta.id;
    state.surface = meta.surface;
    document.querySelectorAll("#stockToggle .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.stock === meta.id);
    });
    if (notify) {
      cb.onStockChange?.(meta.id, meta);
    }
  }

  document.querySelectorAll("#stockToggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setStock(btn.dataset.stock, true));
  });

  /* ── Zoom Pills & Topbar Actions ─────────────────────────── */

  function setZoom(zoomValue, notify = false) {
    const key = String(zoomValue).toLowerCase() === "fit" ? "fit" : String(zoomValue).replace("%", "");
    const normalized = key === "100" ? "1" : key === "400" ? "4" : key;
    state.zoom = normalized === "fit" ? "fit" : Number(normalized);

    document.querySelectorAll("#zoomPills .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.zoom === normalized);
    });

    if (notify) {
      const scale = state.zoom === "fit" ? null : state.zoom;
      const preset = state.zoom === "fit" ? "fit" : `${state.zoom * 100}%`;
      cb.onZoom?.(state.zoom, { preset, scale });
      cb.onZoomChange?.(state.zoom, { preset, scale });
    }
  }

  document.querySelectorAll("#zoomPills .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setZoom(btn.dataset.zoom, true));
  });

  topUndoBtn?.addEventListener("click", () => cb.onUndo?.());
  topRedoBtn?.addEventListener("click", () => cb.onRedo?.());

  if (export4kBtn) {
    export4kBtn.addEventListener("click", () => {
      cb.onExport4K?.();
      cb.onExport?.();
    });
  }

  function setRecording(active) {
    state.recording = Boolean(active);
    if (recordBtn) recordBtn.classList.toggle("recording", state.recording);
    if (recordLabel) recordLabel.textContent = state.recording ? "Stop" : "Record Clip";
    if (recordingPill) recordingPill.classList.toggle("hidden", !state.recording);
  }

  function setRecordingState(active, elapsedSec = 0) {
    setRecording(active);
    if (recordingTimer) {
      recordingTimer.textContent = formatMMSS(elapsedSec);
    }
  }

  if (recordBtn) {
    recordBtn.addEventListener("click", () => {
      const next = !state.recording;
      const result = cb.onRecordToggle ? cb.onRecordToggle(next) : cb.onRecord?.(next);
      if (typeof result === "boolean") {
        setRecording(result);
      } else {
        setRecording(next);
      }
    });
  }

  if (recordingStopBtn) {
    recordingStopBtn.addEventListener("click", () => {
      const result = cb.onRecordToggle ? cb.onRecordToggle(false) : cb.onRecord?.(false);
      setRecordingState(typeof result === "boolean" ? result : false, 0);
    });
  }

  /* ── Mobile Drawer & Popover Controls ────────────────────── */

  function setMobileRailOpen(open) {
    state.mobileRailOpen = Boolean(open);
    rail?.classList.toggle("is-mobile-open", state.mobileRailOpen);
    document.body.classList.toggle("mobile-rail-open", state.mobileRailOpen);
    if (mobileRailToggleBtn) {
      mobileRailToggleBtn.setAttribute("aria-expanded", String(state.mobileRailOpen));
      mobileRailToggleBtn.classList.toggle("is-active", state.mobileRailOpen);
    }
  }

  mobileRailToggleBtn?.addEventListener("click", (e) => {
    e.stopPropagation();
    setMobileRailOpen(!state.mobileRailOpen);
  });

  function closeGuideAndMenus() {
    exportMenu?.classList.add("hidden");
    exportMenuBtn?.setAttribute("aria-expanded", "false");
    shortcutsPop?.classList.add("hidden");
    shortcutsBtn?.setAttribute("aria-expanded", "false");
  }

  shortcutsPop?.addEventListener("click", (e) => {
    e.stopPropagation();
  });

  shortcutsCloseBtn?.addEventListener("click", (e) => {
    e.stopPropagation();
    shortcutsPop?.classList.add("hidden");
    shortcutsBtn?.setAttribute("aria-expanded", "false");
    shortcutsBtn?.focus();
  });

  document.querySelectorAll(".upload-btn").forEach((label) => {
    label.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        label.click();
      }
    });
  });

  /* ── View Mode Pill ──────────────────────────────────────── */

  function setViewMode(modeOrIndex, notify = false) {
    const btnList = Array.from(document.querySelectorAll("#viewPill .pill-btn"));
    const match = btnList.find(
      (b) => b.dataset.view === String(modeOrIndex) || b.dataset.mode === String(modeOrIndex),
    );
    if (!match) return;

    state.viewMode = match.dataset.view;
    state.viewIndex = Number(match.dataset.mode);
    document.body.dataset.view = state.viewMode;
    stage?.setAttribute("data-view", state.viewMode);

    btnList.forEach((b) => {
      const active = b === match;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });

    setActiveToolInfo({ viewMode: state.viewMode });

    if (notify) {
      cb.onViewChange?.(state.viewMode, state.viewIndex);
    }
  }

  document.querySelectorAll("#viewPill .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view, true));
  });

  /* ── Seams & Tools ───────────────────────────────────────── */

  function setSeamMode(seamMode, notify = false) {
    state.seamMode = Number(seamMode);
    let label = "Off";
    document.querySelectorAll("#seamRow .seg-btn").forEach((btn) => {
      const active = Number(btn.dataset.seam) === state.seamMode;
      btn.classList.toggle("active", active);
      if (active) label = btn.dataset.seamLabel || btn.textContent;
    });
    if (notify) {
      cb.onSeamChange?.(state.seamMode, label);
    }
  }

  document.querySelectorAll("#seamRow .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setSeamMode(btn.dataset.seam, true));
  });

  function setTool(toolId, notify = false) {
    state.tool = toolId;
    document.querySelectorAll("#toolRow .tool-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tool === toolId);
    });
    if (brushCursor) {
      brushCursor.dataset.tool = toolId;
    }
    if ((toolId === "orbit" || toolId === "move") && brushCursor) {
      brushCursor.classList.add("hidden");
      cursorVisible = false;
    }
    setActiveToolInfo({ toolLabel: TOOL_LABELS[toolId] || toolId });
    if (notify) {
      cb.onToolChange?.(toolId);
    }
  }

  document.querySelectorAll("#toolRow .tool-btn").forEach((btn) => {
    btn.addEventListener("click", () => setTool(btn.dataset.tool, true));
  });

  if (presetRipBtn) {
    presetRipBtn.addEventListener("click", () => {
      cb.onPresetRip?.();
      cb.onPreset?.();
    });
  }

  if (clearRipBtn) {
    clearRipBtn.addEventListener("click", () => {
      cb.onClear?.();
      cb.onClearRips?.();
    });
  }

  /* ── Sliders ─────────────────────────────────────────────── */

  const sliderMap = new Map();

  function setParam(key, rawValue, notify = false) {
    const spec = sliderMap.get(key);
    if (!spec) return;
    const clamped = Math.min(Number(spec.input.max), Math.max(Number(spec.input.min), Number(rawValue)));
    spec.input.value = String(clamped);
    updateSliderTrackFill(spec.input);
    if (spec.out) spec.out.textContent = formatSliderValue(clamped, spec);

    const normalized = clamped * spec.scale;
    state.params[key] = normalized;

    if (key === "brushSize") {
      setActiveToolInfo({ brushMm: clamped });
    }

    if (notify) {
      cb.onParamChange?.(key, normalized, clamped);
      cb.onParamsChange?.({ ...state.params });
    }
  }

  SLIDER_SPECS.forEach((spec) => {
    const input = document.getElementById(spec.id);
    const out = document.getElementById(spec.valId);
    if (!input) return;

    const entry = { ...spec, input, out };
    sliderMap.set(spec.key, entry);
    updateSliderTrackFill(input);
    if (out) out.textContent = formatSliderValue(input.value, entry);
    state.params[spec.key] = Number(input.value) * spec.scale;

    input.addEventListener("input", () => {
      updateSliderTrackFill(input);
      setParam(spec.key, input.value, true);
    });
  });

  /* ── Orbital Radial Gimbal (116px) ───────────────────────── */

  function updateGimbalDOM() {
    if (!gimbalRing || !gimbalPuck || !gimbalRay || !gimbalReadout) return;
    const rect = gimbalRing.getBoundingClientRect();
    const size = rect.width || 116;
    const R = size / 2;
    const azRad = (state.azimuthDeg * Math.PI) / 180;
    const rNorm = 1 - Math.min(Math.max(state.elevationDeg / 85, 0), 1);
    const puckRadius = R - 10;

    gimbalPuck.style.left = `${(R + Math.cos(azRad) * rNorm * puckRadius).toFixed(1)}px`;
    gimbalPuck.style.top = `${(R - Math.sin(azRad) * rNorm * puckRadius).toFixed(1)}px`;

    // SVG viewBox is 0 0 116 116 (center 58,58)
    gimbalRay.setAttribute("x2", (58 + Math.cos(azRad) * rNorm * 48).toFixed(1));
    gimbalRay.setAttribute("y2", (58 - Math.sin(azRad) * rNorm * 48).toFixed(1));
    const dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"];
    const dirIdx = Math.round(((state.azimuthDeg % 360) + 360) % 360 / 45) % 8;
    const elDeg = Math.round(state.elevationDeg);
    const band = elDeg < 28 ? "Low" : elDeg <= 58 ? "Mid" : "Top";
    gimbalReadout.textContent = `${dirs[dirIdx].padEnd(2, " ")} · ${String(elDeg).padStart(2, "0")}° ${band}`;
    gimbalRing.setAttribute("aria-valuenow", String(elDeg));
  }

  function setGimbal(azimuthDeg, elevationDeg, notify = false) {
    let az = Number(azimuthDeg) % 360;
    if (az < 0) az += 360;
    const el = Math.min(85, Math.max(6, Number(elevationDeg)));
    state.azimuthDeg = az;
    state.elevationDeg = el;
    updateGimbalDOM();
    if (notify) {
      const payload = { azimuthDeg: az, elevationDeg: el };
      cb.onLightChange?.(payload);
      cb.onGimbalChange?.(payload);
    }
  }

  let draggingGimbal = false;
  function updateLightFromPointer(clientX, clientY) {
    if (!gimbalRing) return;
    const rect = gimbalRing.getBoundingClientRect();
    const dx = clientX - (rect.left + rect.width / 2);
    const dy = -(clientY - (rect.top + rect.height / 2));
    const maxR = Math.max(1, rect.width / 2 - 8);
    const rNorm = Math.min(Math.hypot(dx, dy) / maxR, 1);
    let deg = (Math.atan2(dy, dx) * 180) / Math.PI;
    if (deg < 0) deg += 360;
    const el = Math.max(6, (1 - rNorm) * 85);
    setGimbal(deg, el, true);
  }

  if (gimbalRing) {
    gimbalRing.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      draggingGimbal = true;
      gimbalRing.focus();
      gimbalRing.setPointerCapture(e.pointerId);
      updateLightFromPointer(e.clientX, e.clientY);
    });
    gimbalRing.addEventListener("pointermove", (e) => {
      if (draggingGimbal) updateLightFromPointer(e.clientX, e.clientY);
    });
    const endGimbalDrag = () => {
      draggingGimbal = false;
    };
    gimbalRing.addEventListener("pointerup", endGimbalDrag);
    gimbalRing.addEventListener("pointercancel", endGimbalDrag);

    gimbalRing.addEventListener("dblclick", (e) => {
      e.preventDefault();
      setGimbal(35, 24, true);
    });

    gimbalRing.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setGimbal(state.azimuthDeg - 5, state.elevationDeg, true);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setGimbal(state.azimuthDeg + 5, state.elevationDeg, true);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setGimbal(state.azimuthDeg, state.elevationDeg + 4, true);
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setGimbal(state.azimuthDeg, state.elevationDeg - 4, true);
      }
    });
  }

  updateGimbalDOM();
  window.addEventListener("resize", updateGimbalDOM);

  /* ── Chrome & Pan State + Keyboard Shortcuts ─────────────── */

  function setChromeHidden(hidden, notify = false) {
    state.chromeHidden = Boolean(hidden);
    document.body.classList.toggle("chrome-hidden", state.chromeHidden);
    if (notify) {
      cb.onChromeToggle?.(state.chromeHidden);
    }
  }

  function setPanning(active, notify = false) {
    const next = Boolean(active);
    if (state.panning === next) return;
    state.panning = next;
    if (stage) stage.classList.toggle("is-panning", next);
    if (next && brushCursor) {
      brushCursor.classList.add("hidden");
      cursorVisible = false;
    }
    if (notify) {
      cb.onPanModeChange?.(next);
    }
  }

  window.addEventListener("keydown", (e) => {
    if (isTypingTarget(e.target)) return;

    const mod = e.metaKey || e.ctrlKey;
    const key = e.key.toLowerCase();

    if (mod && key === "z") {
      e.preventDefault();
      if (e.shiftKey) {
        cb.onRedo?.();
      } else {
        cb.onUndo?.();
      }
      return;
    }

    if (mod && key === "y") {
      e.preventDefault();
      cb.onRedo?.();
      return;
    }

    if (e.code === "Space") {
      e.preventDefault();
      if (!e.repeat) setPanning(true, true);
      return;
    }

    if (e.key === "Escape") {
      const exportOpen = exportMenu && !exportMenu.classList.contains("hidden");
      const guideOpen = shortcutsPop && !shortcutsPop.classList.contains("hidden");
      if (exportOpen || guideOpen) {
        e.preventDefault();
        closeGuideAndMenus();
        return;
      }
      const aiBusy = aiStageBadge?.classList.contains("is-busy");
      const aiOverlayActive = aiStageExitBtn && !aiStageExitBtn.classList.contains("hidden");
      if (aiBusy) {
        e.preventDefault();
        cb.onCancelAI?.();
        return;
      }
      if (aiOverlayActive) {
        e.preventDefault();
        cb.onCancelAI?.();
        aiStageExitBtn.click();
        return;
      }
      if (state.chromeHidden) {
        e.preventDefault();
        setChromeHidden(false, true);
        return;
      }
      if (state.mobileRailOpen) {
        e.preventDefault();
        setMobileRailOpen(false);
        return;
      }
      return;
    }

    if (e.key === "Tab" && !e.shiftKey && !mod && !e.altKey) {
      e.preventDefault();
      setChromeHidden(!state.chromeHidden, true);
      return;
    }

    if ((e.key === "?" || (e.key === "/" && e.shiftKey)) && !mod && !e.altKey) {
      e.preventDefault();
      if (shortcutsPop) {
        const willOpen = shortcutsPop.classList.contains("hidden");
        closeGuideAndMenus();
        if (willOpen) {
          shortcutsPop.classList.remove("hidden");
          shortcutsBtn?.setAttribute("aria-expanded", "true");
        }
      }
      return;
    }

    if (mod || e.altKey) return;

    if (TOOL_SHORTCUTS[key]) {
      e.preventDefault();
      setTool(TOOL_SHORTCUTS[key], true);
      return;
    }

    if (e.key === "1") {
      e.preventDefault();
      cb.onNavPreset?.("front");
      return;
    }

    if (e.key === "3") {
      e.preventDefault();
      cb.onNavPreset?.("angle");
      return;
    }

    if (e.key === "5") {
      e.preventDefault();
      cb.onNavPreset?.("toggleProj");
      return;
    }

    if (e.key === "0") {
      e.preventDefault();
      setZoom("fit", true);
      return;
    }

    if (e.key === "[" || e.key === "]") {
      e.preventDefault();
      const delta = e.key === "]" ? 4 : -4;
      setParam("brushSize", state.params.brushSize + delta, true);
      return;
    }

    if (e.key === "Backspace" || e.key === "Delete") {
      e.preventDefault();
      cb.onDeleteSelectedRip?.();
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") {
      setPanning(false, true);
    }
  });

  window.addEventListener("blur", () => {
    setPanning(false, true);
    draggingGimbal = false;
  });

  /* ── Brush Cursor Helper ─────────────────────────────────── */

  function updateBrushCursor(clientX, clientY, visible = true, diameterPx = null, toolId = state.tool) {
    if (!brushCursor) return;
    const activeTool = toolId || state.tool;
    brushCursor.dataset.tool = activeTool;

    const show = Boolean(visible && activeTool !== "orbit" && activeTool !== "move" && !state.panning);
    if (show !== cursorVisible) {
      cursorVisible = show;
      brushCursor.classList.toggle("hidden", !show);
    }
    if (!show) return;

    const size =
      activeTool === "crease"
        ? 22
        : Math.max(8, Math.round(Number.isFinite(diameterPx) ? diameterPx : state.params.brushSize * 2.2));
    if (size !== lastCursorSize) {
      lastCursorSize = size;
      brushCursor.style.width = `${size}px`;
      brushCursor.style.height = `${size}px`;
    }
    brushCursor.style.transform = `translate3d(${clientX}px, ${clientY}px, 0) translate(-50%, -50%)`;
  }

  /* ── Controller API ──────────────────────────────────────── */

  function getState() {
    return {
      ...state,
      params: { ...state.params },
    };
  }

  function setState(patch = {}) {
    if (patch.stock) setStock(patch.stock, false);
    if (patch.zoom !== undefined) setZoom(patch.zoom, false);
    if (patch.viewMode !== undefined) setViewMode(patch.viewMode, false);
    if (patch.tool) setTool(patch.tool, false);
    if (patch.seamMode !== undefined) setSeamMode(patch.seamMode, false);
    if (patch.azimuthDeg !== undefined || patch.elevationDeg !== undefined) {
      setGimbal(
        patch.azimuthDeg ?? state.azimuthDeg,
        patch.elevationDeg ?? state.elevationDeg,
        false,
      );
    }
    if (patch.recording !== undefined) setRecording(patch.recording);
    if (patch.chromeHidden !== undefined) setChromeHidden(patch.chromeHidden, false);
    if (patch.params) {
      for (const [k, v] of Object.entries(patch.params)) {
        const spec = sliderMap.get(k);
        if (!spec) continue;
        const raw = spec.scale === 0.01 && v <= Number(spec.input.max) * spec.scale ? v * 100 : v;
        setParam(k, raw, false);
      }
    }
  }

  renderStageModeHud();

  return {
    getState,
    setState,
    setStock,
    setZoom,
    setViewMode,
    setTool,
    setSeamMode,
    setGimbal,
    setRecording,
    setRecordingState,
    setChromeHidden,
    setParam,
    updateBrushCursor,
    toast,
    setUndoRedoState,
    setActiveToolInfo,
    setStatusBadge,
    setMobileRailOpen,
    elements: {
      stage,
      glCanvas: document.getElementById("glCanvas"),
      brushCursor,
      gimbalRing,
      rail,
      studioToasts,
      stageModeHud,
    },
  };
}
