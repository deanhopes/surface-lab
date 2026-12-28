import { exportCompositePng, exportLayeredPsd, resolveExportDimensions } from "./exporter.js";
import { createGpuSheetState } from "./gpu_state.js?v=15";
import { computeFitDistance, createMesh3DRenderer, DEFAULT_CAM3D, isOrthoCamera } from "./mesh3d.js?v=23";
import { ASPECT_RATIOS, POSTER_LIBRARY, WEATHERING_PRESETS, randomisePreset } from "./presets.js?v=3";
import { FRAG_SRC, VERT_SRC } from "./shaders/compose.js?v=23";
import { Camera, DOC_WIDTH_MM, SHEET_ASPECT } from "./state.js";
import { initUI } from "./ui.js?v=5";

const ART_WIDTH = 1024;
const ART_HEIGHT = 1365;
const MAX_LAYERS = 5;
const MAX_HISTORY = 40;

const STOCK_LABELS = {
  "80gsm_newsprint": "80gsm Newsprint",
  "115gsm_blueback": "115gsm Blueback",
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

const canvas = document.getElementById("glCanvas");

const gl = canvas.getContext("webgl2", {
  antialias: true,
  preserveDrawingBuffer: false,
  powerPreference: "high-performance",
});
if (!gl) throw new Error("WebGL2 is required for Surface Lab Studio.");

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s) || "Shader compile error";
    console.error(log);
    throw new Error(log);
  }
  return s;
}

let program = null;
let quadVAO = null;
let U = {};
let anisoExt = null;
let maxAniso = 0;

let artArrayTex = null;
let backdropTex = null;
let normalTex = null;
let noiseTex = null;
let heightTex = null;
let fibreStripTex = null;
let glazeNormalTex = null;
let glazeHeightTex = null;
let cache = null;
let mesh3d = null;
let contextLost = false;
let savedSnapshotOnLoss = null;

function makeArtArrayTex(unit) {
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  if (anisoExt && maxAniso > 1) {
    gl.texParameterf(gl.TEXTURE_2D_ARRAY, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
  }
  gl.texImage3D(
    gl.TEXTURE_2D_ARRAY,
    0,
    gl.SRGB8_ALPHA8,
    ART_WIDTH,
    ART_HEIGHT,
    MAX_LAYERS,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    null,
  );
  gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
  return tex;
}

function makeTex(unit, wrap = gl.CLAMP_TO_EDGE, srgb = false) {
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    srgb ? gl.SRGB8_ALPHA8 : gl.RGBA,
    1,
    1,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    new Uint8Array([220, 220, 220, 255]),
  );
  return tex;
}

function makeNoiseTex(unit, size = 256) {
  const data = new Uint8Array(size * size * 4);
  let seed = 0x1337beef;
  for (let i = 0; i < size * size * 4; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    data[i] = seed >>> 24;
  }
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  return tex;
}

function initGlResources() {
  anisoExt = gl.getExtension("EXT_texture_filter_anisotropic");
  maxAniso = anisoExt ? Math.min(4, gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) : 0;

  program = gl.createProgram();
  gl.attachShader(program, compile(gl.VERTEX_SHADER, VERT_SRC));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAG_SRC));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program) || "Program link error";
    console.error(log);
    throw new Error(log);
  }

  quadVAO = gl.createVertexArray();
  gl.bindVertexArray(quadVAO);
  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const aPos = gl.getAttribLocation(program, "a_pos");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  U = {
    res: gl.getUniformLocation(program, "u_res"),
    pan: gl.getUniformLocation(program, "u_pan"),
    zoom: gl.getUniformLocation(program, "u_zoom"),
    sheetAspect: gl.getUniformLocation(program, "u_sheetAspect"),
    artArray: gl.getUniformLocation(program, "u_artArray"),
    backdropTex: gl.getUniformLocation(program, "u_backdropTex"),
    blisterTex: gl.getUniformLocation(program, "u_blisterTex"),
    normalTex: gl.getUniformLocation(program, "u_normalTex"),
    tearArray: gl.getUniformLocation(program, "u_tearArray"),
    pasteTex: gl.getUniformLocation(program, "u_pasteTex"),
    creaseTex: gl.getUniformLocation(program, "u_creaseTex"),
    tideTex: gl.getUniformLocation(program, "u_tideTex"),
    noiseTex: gl.getUniformLocation(program, "u_noiseTex"),
    heightTex: gl.getUniformLocation(program, "u_heightTex"),
    fibreStripTex: gl.getUniformLocation(program, "u_fibreStripTex"),
    glazeNormalTex: gl.getUniformLocation(program, "u_glazeNormalTex"),
    glazeHeightTex: gl.getUniformLocation(program, "u_glazeHeightTex"),
    backdropMode: gl.getUniformLocation(program, "u_backdropMode"),
    backdropAspect: gl.getUniformLocation(program, "u_backdropAspect"),
    layerCount: gl.getUniformLocation(program, "u_layerCount"),
    order: gl.getUniformLocation(program, "u_order"),
    imgAspects: gl.getUniformLocation(program, "u_imgAspects"),
    fits: gl.getUniformLocation(program, "u_fits"),
    halftones: gl.getUniformLocation(program, "u_halftones"),
    vis: gl.getUniformLocation(program, "u_vis"),
    transforms: gl.getUniformLocation(program, "u_transforms"),
    isBlueback: gl.getUniformLocation(program, "u_isBlueback"),
    caliperUm: gl.getUniformLocation(program, "u_caliperUm"),
    seamMode: gl.getUniformLocation(program, "u_seamMode"),
    lapMm: gl.getUniformLocation(program, "u_lapMm"),
    bristleSpacingMm: gl.getUniformLocation(program, "u_bristleSpacingMm"),
    fibreBevelMm: gl.getUniformLocation(program, "u_fibreBevelMm"),
    tearShadow: gl.getUniformLocation(program, "u_tearShadow"),
    creaseDepth: gl.getUniformLocation(program, "u_creaseDepth"),
    inkChafe: gl.getUniformLocation(program, "u_inkChafe"),
    paperGrain: gl.getUniformLocation(program, "u_paperGrain"),
    dampness: gl.getUniformLocation(program, "u_dampness"),
    wetGlaze: gl.getUniformLocation(program, "u_wetGlaze"),
    blisters: gl.getUniformLocation(program, "u_blisters"),
    ageing: gl.getUniformLocation(program, "u_ageing"),
    seed: gl.getUniformLocation(program, "u_seed"),
    lightMood: gl.getUniformLocation(program, "u_lightMood"),
    lightDir: gl.getUniformLocation(program, "u_lightDir"),
    viewMode: gl.getUniformLocation(program, "u_viewMode"),
    isolateLayer: gl.getUniformLocation(program, "u_isolateLayer"),
  };

  artArrayTex = makeArtArrayTex(0);
  backdropTex = makeTex(1, gl.CLAMP_TO_EDGE, true);
  normalTex = makeTex(3, gl.REPEAT, false);
  noiseTex = makeNoiseTex(8, 256);
  heightTex = makeTex(9, gl.REPEAT, false);
  fibreStripTex = makeTex(10, gl.REPEAT, false);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  glazeNormalTex = makeTex(12, gl.REPEAT, false);
  glazeHeightTex = makeTex(13, gl.REPEAT, false);
  cache = createGpuSheetState(gl, 1024);
  mesh3d = createMesh3DRenderer(gl);

  gl.useProgram(program);
  gl.uniform1i(U.artArray, 0);
  gl.uniform1i(U.backdropTex, 1);
  gl.uniform1i(U.normalTex, 3);
  gl.uniform1i(U.tearArray, 4);
  gl.uniform1i(U.pasteTex, 5);
  gl.uniform1i(U.creaseTex, 6);
  gl.uniform1i(U.tideTex, 7);
  gl.uniform1i(U.noiseTex, 8);
  gl.uniform1i(U.heightTex, 9);
  gl.uniform1i(U.fibreStripTex, 10);
  gl.uniform1i(U.blisterTex, 11);
  gl.uniform1i(U.glazeNormalTex, 12);
  gl.uniform1i(U.glazeHeightTex, 13);
}

initGlResources();

const defaultWeathering = WEATHERING_PRESETS.settled;

const state = {
  stock: "80gsm_newsprint",
  weatheringPreset: "settled",
  customSurface: null,
  sheetAspect: SHEET_ASPECT,
  backdrop: "poster",
  backdropAspect: 1.0,
  seed: 0x51a7e3,
  activeLayerId: 2,
  layers: [
    {
      id: 1,
      slot: 0,
      name: "Layer 1",
      url: POSTER_LIBRARY[1].url,
      objectUrl: null,
      fit: "cover",
      visible: true,
      aspect: 0.75,
      transform: { x: 0, y: 0, scale: 1.0, rot: 0.0 },
    },
    {
      id: 2,
      slot: 1,
      name: "Layer 2",
      url: POSTER_LIBRARY[0].url,
      objectUrl: null,
      fit: "cover",
      visible: true,
      aspect: 0.75,
      transform: { x: 0, y: 0, scale: 1.0, rot: 0.0 },
    },
  ],
  creases: [],
  tides: [],
  seams: { mode: 0, lapMm: 16 },
  pasteLoad: 0.65,
  bristleSpacingMm: 0.8,
  fibreBevelMm: defaultWeathering.params.tearBevel,
  tearShadow: 0.75,
  creaseDepth: defaultWeathering.params.creaseDepth,
  inkChafe: 0.45,
  paperGrain: 0.55,
  dampness: 0.38,
  wetGlaze: defaultWeathering.params.wetGlaze,
  blisters: defaultWeathering.params.blisters,
  ageing: defaultWeathering.params.ageing,
  lightAz: 35,
  lightEl: 24,
  lightMood: 0,
  viewMode: 4,
  tool: "tear",
  brushMm: 28,
};

let nextLayerId = 3;

const camera = new Camera();
const cam3d = { ...DEFAULT_CAM3D };
cache.rebuildFromState(state);
cache.applyWeatheringTears(state.layers.map((l) => l.slot), "settled", state.seed);
cache.applyWeatheringBlisters("settled", state.seed);

let rafPending = false;
let materialDirty = true;
let recording = null;
let recChunks = [];
let recTimerId = null;
let recStartMs = 0;
let spaceHeld = false;

const orderBuf = new Int32Array(MAX_LAYERS);
const aspectsBuf = new Float32Array(MAX_LAYERS);
const fitsBuf = new Int32Array(MAX_LAYERS);
const halftonesBuf = new Float32Array(MAX_LAYERS);
const visBuf = new Float32Array(MAX_LAYERS);
const transformsBuf = new Float32Array(MAX_LAYERS * 4);

const offscreenCanvas = document.createElement("canvas");
offscreenCanvas.width = ART_WIDTH;
offscreenCanvas.height = ART_HEIGHT;
const offscreenCtx = offscreenCanvas.getContext("2d");
const slotLoadSeq = new Int32Array(MAX_LAYERS);
const uploadedSlotUrl = new Array(MAX_LAYERS).fill(null);

/* ── Unified History & Safe Blob URL Lifecycle ───────────────── */

const undoHistory = [];
const redoHistory = [];
const trackedBlobUrls = new Set();
let activeDrag = null;
let dragBeforeSnapshot = null;
const sliderBeforeSnapshots = new Map();

function trackBlobUrl(url) {
  if (typeof url === "string" && url.startsWith("blob:")) {
    trackedBlobUrls.add(url);
  }
}

function collectBlobUrlsFromSnapshot(snap, out) {
  if (!snap || !Array.isArray(snap.layers)) return;
  for (const l of snap.layers) {
    if (l?.objectUrl) out.add(l.objectUrl);
    if (typeof l?.url === "string" && l.url.startsWith("blob:")) out.add(l.url);
  }
}

function pruneUnusedBlobUrls() {
  if (trackedBlobUrls.size === 0) return;
  const referenced = new Set();
  for (const l of state.layers) {
    if (l.objectUrl) referenced.add(l.objectUrl);
    if (typeof l.url === "string" && l.url.startsWith("blob:")) referenced.add(l.url);
  }
  for (const s of undoHistory) collectBlobUrlsFromSnapshot(s, referenced);
  for (const s of redoHistory) collectBlobUrlsFromSnapshot(s, referenced);
  if (dragBeforeSnapshot) collectBlobUrlsFromSnapshot(dragBeforeSnapshot, referenced);
  if (savedSnapshotOnLoss) collectBlobUrlsFromSnapshot(savedSnapshotOnLoss, referenced);
  for (const s of sliderBeforeSnapshots.values()) collectBlobUrlsFromSnapshot(s, referenced);

  for (const url of trackedBlobUrls) {
    if (!referenced.has(url)) {
      URL.revokeObjectURL(url);
      trackedBlobUrls.delete(url);
    }
  }
}

window.addEventListener("beforeunload", () => {
  for (const url of trackedBlobUrls) {
    URL.revokeObjectURL(url);
  }
  trackedBlobUrls.clear();
});

function cloneLayersMeta(layers) {
  return layers.map((l) => ({
    id: l.id,
    slot: l.slot,
    name: l.name,
    url: l.url,
    objectUrl: l.objectUrl || null,
    fit: l.fit || "cover",
    visible: l.visible !== false,
    aspect: l.aspect > 0 ? l.aspect : 0.75,
    transform: {
      x: l.transform?.x || 0,
      y: l.transform?.y || 0,
      scale: l.transform?.scale ?? 1.0,
      rot: l.transform?.rot || 0,
    },
  }));
}

function captureSnapshot() {
  return {
    gpuSnapshot: cache.exportSnapshot(),
    layers: cloneLayersMeta(state.layers),
    activeLayerId: state.activeLayerId,
    nextLayerId,
    stock: state.stock,
    weatheringPreset: state.weatheringPreset,
    customSurface: state.customSurface ? { ...state.customSurface } : null,
    seed: state.seed,
    sheetAspect: state.sheetAspect,
    backdrop: state.backdrop,
    backdropAspect: state.backdropAspect,
    lightMood: state.lightMood,
    seams: { mode: Number(state.seams.mode) || 0, lapMm: Number(state.seams.lapMm) || 16 },
    params: {
      wetGlaze: state.wetGlaze,
      blisters: state.blisters,
      creaseDepth: state.creaseDepth,
      ageing: state.ageing,
      tearBevel: state.fibreBevelMm,
    },
  };
}

function snapshotsEqual(a, b) {
  if (!a || !b) return false;
  return JSON.stringify(a) === JSON.stringify(b);
}

function syncUndoRedoUI() {
  if (typeof ui === "undefined") return;
  ui.setUndoRedoState(undoHistory.length > 0, redoHistory.length > 0, {
    undo: undoHistory.length,
    redo: redoHistory.length,
  });
}

function pushUndoSnapshot(beforeSnap) {
  if (!beforeSnap) return;
  const currentSnap = captureSnapshot();
  if (snapshotsEqual(beforeSnap, currentSnap)) return;
  undoHistory.push(beforeSnap);
  while (undoHistory.length > MAX_HISTORY) {
    undoHistory.shift();
  }
  redoHistory.length = 0;
  pruneUnusedBlobUrls();
  syncUndoRedoUI();
}

function getActiveLayer() {
  return state.layers.find((l) => l.id === state.activeLayerId) || state.layers[state.layers.length - 1] || null;
}

function getActiveSheetZ() {
  const i = state.layers.findIndex((l) => l.id === state.activeLayerId);
  return 0.002 + Math.max(0, i) * (state.viewMode === 2 ? 0.18 : 0.003);
}

function is3DView() {
  return state.viewMode === 4 || state.viewMode === 2 || state.viewMode === 3;
}

function getFitDistance() {
  const w = canvasRect.width || canvas.clientWidth || window.innerWidth || 1280;
  const h = canvasRect.height || canvas.clientHeight || window.innerHeight || 800;
  return computeFitDistance(w, h, state.sheetAspect);
}

function renderPass(opts) {
  if (contextLost || gl.isContextLost()) return;
  cache.flushDirty();
  const w = opts.width;
  const h = opts.height;
  const zoom = opts.zoom ?? camera.zoom;
  const panX = opts.panX ?? camera.panX;
  const panY = opts.panY ?? camera.panY;
  const isolateLayer = opts.isolateLayer ?? -1;

  if (!opts.forceFlat && isolateLayer < 0 && is3DView()) {
    mesh3d.render3D(state, cam3d, w, h, state.viewMode === 2, {
      artArrayTex,
      backdropTex,
      normalTex,
      tearTex: cache.tearTex,
      pasteTex: cache.pasteTex,
      creaseTex: cache.creaseTex,
      tideTex: cache.tideTex,
      noiseTex,
      heightTex,
      fibreStripTex,
      blisterTex: cache.blisterTex,
      glazeNormalTex,
      glazeHeightTex,
    });
    return;
  }

  gl.viewport(0, 0, w, h);
  gl.useProgram(program);
  gl.bindVertexArray(quadVAO);

  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, artArrayTex);

  gl.uniform2f(U.res, w, h);
  gl.uniform2f(U.pan, panX, panY);
  gl.uniform1f(U.zoom, zoom);
  gl.uniform1i(U.viewMode, (isolateLayer >= 0 || opts.forceFlat) ? 0 : Number(state.viewMode) || 0);
  gl.uniform1i(U.isolateLayer, isolateLayer);

  if (materialDirty) {
    const isBB = state.stock === "115gsm_blueback" ? 1.0 : 0.0;
    const az = (state.lightAz * Math.PI) / 180;
    const el = (state.lightEl * Math.PI) / 180;
    const lx = Math.cos(el) * Math.cos(az);
    const ly = Math.cos(el) * Math.sin(az);
    const lz = Math.sin(el);

    const count = Math.max(1, Math.min(MAX_LAYERS, state.layers.length));
    orderBuf.fill(0);
    aspectsBuf.fill(0.75);
    fitsBuf.fill(0);
    halftonesBuf.fill(0);
    visBuf.fill(0);
    for (let s = 0; s < MAX_LAYERS; s++) {
      const base = s * 4;
      transformsBuf[base] = 0;
      transformsBuf[base + 1] = 0;
      transformsBuf[base + 2] = 1.0;
      transformsBuf[base + 3] = 0.0;
    }

    for (let i = 0; i < count; i++) {
      const layer = state.layers[i];
      if (!layer) continue;
      const slot = Math.max(0, Math.min(MAX_LAYERS - 1, layer.slot));
      const xf = layer.transform || { x: 0, y: 0, scale: 1.0, rot: 0.0 };
      orderBuf[i] = slot;
      aspectsBuf[slot] = layer.aspect > 0 ? layer.aspect : 0.75;
      fitsBuf[slot] = layer.fit === "contain" ? 1 : 0;
      halftonesBuf[slot] = 0;
      visBuf[slot] = layer.visible ? 1.0 : 0.0;
      const base = slot * 4;
      transformsBuf[base] = xf.x || 0;
      transformsBuf[base + 1] = xf.y || 0;
      transformsBuf[base + 2] = xf.scale ?? 1.0;
      transformsBuf[base + 3] = xf.rot || 0;
    }

    gl.uniform1f(U.sheetAspect, state.sheetAspect);
    gl.uniform1i(U.backdropMode, state.backdrop === "poster" ? 0 : 1);
    gl.uniform1f(U.backdropAspect, state.backdropAspect);
    gl.uniform1i(U.layerCount, count);
    gl.uniform1iv(U.order, orderBuf);
    gl.uniform1fv(U.imgAspects, aspectsBuf);
    gl.uniform1iv(U.fits, fitsBuf);
    gl.uniform1fv(U.halftones, halftonesBuf);
    gl.uniform1fv(U.vis, visBuf);
    gl.uniform4fv(U.transforms, transformsBuf);
    gl.uniform1f(U.isBlueback, isBB);
    gl.uniform1f(U.caliperUm, isBB > 0.5 ? 145.0 : 85.0);
    gl.uniform1i(U.seamMode, Number(state.seams.mode) || 0);
    gl.uniform1f(U.lapMm, state.seams.lapMm);
    gl.uniform1f(U.bristleSpacingMm, state.bristleSpacingMm);
    gl.uniform1f(U.fibreBevelMm, state.fibreBevelMm);
    gl.uniform1f(U.tearShadow, state.tearShadow);
    gl.uniform1f(U.creaseDepth, state.creaseDepth);
    gl.uniform1f(U.inkChafe, state.inkChafe);
    gl.uniform1f(U.paperGrain, state.paperGrain);
    gl.uniform1f(U.dampness, state.dampness);
    gl.uniform1f(U.wetGlaze, state.wetGlaze);
    gl.uniform1f(U.blisters, state.blisters);
    gl.uniform1f(U.ageing, state.ageing);
    gl.uniform1f(U.seed, ((state.seed >>> 0) % 9973) * 0.01);
    gl.uniform1i(U.lightMood, Number(state.lightMood) || 0);
    gl.uniform3f(U.lightDir, lx, ly, lz);
    materialDirty = false;
  }

  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

let syncPolishTransform = null;

function renderFrame() {
  if (syncPolishTransform) syncPolishTransform();
  rafPending = false;
  if (contextLost || gl.isContextLost()) return;
  const dpr = activeDrag ? 1.0 : Math.min(window.devicePixelRatio || 1, 1.5);
  const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  renderPass({ width: w, height: h, isolateLayer: -1 });
  if (recording && recording.state === "recording") requestRender();
}

function requestRender() {
  if (!rafPending && !contextLost) {
    rafPending = true;
    requestAnimationFrame(renderFrame);
  }
}

function uploadImageToSlot(url, slot, onAspect) {
  const safeSlot = Math.max(0, Math.min(MAX_LAYERS - 1, Math.floor(slot)));
  const seq = ++slotLoadSeq[safeSlot];
  uploadedSlotUrl[safeSlot] = null;
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (seq !== slotLoadSeq[safeSlot]) {
        resolve();
        return;
      }
      if (contextLost || gl.isContextLost()) {
        resolve();
        return;
      }
      if (offscreenCtx) {
        offscreenCtx.clearRect(0, 0, ART_WIDTH, ART_HEIGHT);
        offscreenCtx.drawImage(img, 0, 0, ART_WIDTH, ART_HEIGHT);
      }
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, artArrayTex);
      gl.texSubImage3D(
        gl.TEXTURE_2D_ARRAY,
        0,
        0,
        0,
        safeSlot,
        ART_WIDTH,
        ART_HEIGHT,
        1,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        offscreenCanvas,
      );
      gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
      uploadedSlotUrl[safeSlot] = url;
      if (onAspect && img.naturalHeight > 0) {
        onAspect(img.naturalWidth / img.naturalHeight);
        materialDirty = true;
      }
      requestRender();
      resolve();
    };
    img.onerror = () => reject(new Error(`Failed to load ${url}`));
    img.src = url;
  });
}

function loadImageToTex(url, tex, unit, onAspect, srgb = false, shouldCommit = null) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (shouldCommit && !shouldCommit()) {
        resolve();
        return;
      }
      if (contextLost || gl.isContextLost()) {
        resolve();
        return;
      }
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, srgb ? gl.SRGB8_ALPHA8 : gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      if (anisoExt && maxAniso > 1) {
        gl.texParameterf(gl.TEXTURE_2D, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
      }
      if (onAspect && img.naturalHeight > 0) {
        onAspect(img.naturalWidth / img.naturalHeight);
        materialDirty = true;
      }
      requestRender();
      resolve();
    };
    img.onerror = () => reject(new Error(`Failed to load ${url}`));
    img.src = url;
  });
}

let backdropLoadSeq = 0;
function loadBackdrop(backdropId) {
  const id = backdropId || "poster";
  state.backdrop = id;
  backdropLoadSeq += 1;
  const seq = backdropLoadSeq;
  if (id === "poster") {
    materialDirty = true;
    requestRender();
    return;
  }
  loadImageToTex(
    `assets/backdrops/${id}.jpg`,
    backdropTex,
    1,
    (aspect) => {
      state.backdropAspect = aspect;
    },
    true,
    () => seq === backdropLoadSeq && state.backdrop === id,
  ).catch((err) => {
    console.error(err);
    if (typeof ui !== "undefined") {
      ui.toast(`Failed to load ${id} backdrop`, { type: "error" });
    }
  });
  materialDirty = true;
  requestRender();
}

let surfaceLoadSeq = 0;
function loadSurfaceTextures(surfaceName) {
  const surface = surfaceName || "sharp_wrinkles";
  surfaceLoadSeq += 1;
  const seq = surfaceLoadSeq;
  const isCurrent = () => seq === surfaceLoadSeq;
  loadImageToTex(`assets/surfaces/${surface}/normal.png`, normalTex, 3, null, false, isCurrent).catch(() =>
    isCurrent()
      ? loadImageToTex("assets/surfaces/sharp_wrinkles/normal.png", normalTex, 3, null, false, isCurrent).catch(() => {})
      : undefined,
  );
  loadImageToTex(`assets/surfaces/${surface}/height_disp.png`, heightTex, 9, null, false, isCurrent).catch(() =>
    isCurrent()
      ? loadImageToTex("assets/surfaces/sharp_wrinkles/height_disp.png", heightTex, 9, null, false, isCurrent).catch(() => {})
      : undefined,
  );
}

function loadCustomSurfaceTextures(normalUrl, heightUrl) {
  surfaceLoadSeq += 1;
  const seq = surfaceLoadSeq;
  const isCurrent = () => seq === surfaceLoadSeq;
  return Promise.all([
    loadImageToTex(normalUrl, normalTex, 3, null, false, isCurrent),
    loadImageToTex(heightUrl, heightTex, 9, null, false, isCurrent),
  ]);
}

function loadSupportTextures() {
  loadImageToTex("assets/surfaces/torn_fibre_strip.png?v=2", fibreStripTex, 10, null, true).catch(() => {});
  loadImageToTex("assets/surfaces/03_dense_air_blisters/normal.png", glazeNormalTex, 12, null, false).catch(() => {});
  loadImageToTex("assets/surfaces/03_dense_air_blisters/height_disp.png", glazeHeightTex, 13, null, false).catch(() => {});
}

state.layers.forEach((layer) => {
  uploadImageToSlot(layer.url, layer.slot, (aspect) => {
    layer.aspect = aspect;
  }).catch((err) => console.error(err));
});
loadSurfaceTextures(defaultWeathering.surface);
loadSupportTextures();

let canvasRect = canvas.getBoundingClientRect();
function syncCanvasRect() {
  canvasRect = canvas.getBoundingClientRect();
}
function handleViewportResize() {
  syncCanvasRect();
  if (typeof ui !== "undefined" && ui.getState().zoom === "fit" && !activeDrag && !camAnimRaf) {
    cam3d.distance = getFitDistance();
  }
  requestRender();
}
if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(handleViewportResize).observe(canvas);
}
window.addEventListener("resize", handleViewportResize);

cam3d.distance = getFitDistance();

canvas.addEventListener("webglcontextlost", (e) => {
  e.preventDefault();
  contextLost = true;
  savedSnapshotOnLoss = captureSnapshot();
  if (recording && recording.state === "recording") {
    try {
      recording.stop();
    } catch {
      // Ignore recording stop errors on lost context
    }
  }
  if (typeof ui !== "undefined") {
    ui.toast("WebGL context lost — waiting to restore…", { type: "error", durationMs: 0 });
  }
});

canvas.addEventListener("webglcontextrestored", () => {
  contextLost = false;
  uploadedSlotUrl.fill(null);
  try {
    initGlResources();
    if (savedSnapshotOnLoss) {
      cache.importSnapshot(savedSnapshotOnLoss.gpuSnapshot);
      savedSnapshotOnLoss = null;
    } else {
      cache.importSnapshot(captureSnapshot().gpuSnapshot);
    }
    state.layers.forEach((layer) => {
      uploadImageToSlot(layer.url, layer.slot, (aspect) => {
        layer.aspect = aspect;
      }).catch(() => {});
    });
    if (state.customSurface) {
      loadCustomSurfaceTextures(state.customSurface.normalUrl, state.customSurface.heightUrl).catch(() =>
        loadSurfaceTextures(WEATHERING_PRESETS[state.weatheringPreset]?.surface),
      );
    } else {
      loadSurfaceTextures(WEATHERING_PRESETS[state.weatheringPreset]?.surface || defaultWeathering.surface);
    }
    loadSupportTextures();
    if (state.backdrop && state.backdrop !== "poster") {
      loadBackdrop(state.backdrop);
    }
    materialDirty = true;
    requestRender();
    if (typeof ui !== "undefined") {
      ui.toast("WebGL context restored", { type: "info" });
    }
  } catch (err) {
    console.error(err);
    if (typeof ui !== "undefined") {
      ui.toast(`Failed to restore WebGL context: ${err.message}`, { type: "error", durationMs: 0 });
    }
  }
});

/* ── Layer Stack UI & Inspector ──────────────────────────────── */

const layerListEl = document.getElementById("layerList");
const layerCountBadgeEl = document.getElementById("layerCountBadge");
const addLayerBtn = document.getElementById("addLayerBtn");
const activeLayerLabelEl = document.getElementById("activeLayerLabel");
const uploadActiveLayerInput = document.getElementById("uploadActiveLayer");
const activePosterGridEl = document.getElementById("activePosterGrid");
const activeFitToggleEl = document.getElementById("activeFitToggle");
const stageEl = document.getElementById("stage");
const resetTransformBtn = document.getElementById("resetTransformBtn");
const layerMoveHintEl = document.getElementById("layerMoveHint");

const thumbUploadInput = document.createElement("input");
thumbUploadInput.type = "file";
thumbUploadInput.accept = "image/*";
thumbUploadInput.hidden = true;
document.body.appendChild(thumbUploadInput);
let pendingUploadLayerId = null;

function hasDroppedFiles(dt) {
  return Boolean(dt?.types && Array.from(dt.types).includes("Files"));
}

function isSupportedImageFile(file) {
  if (!file) return false;
  return Boolean(
    file.type?.startsWith("image/") || /\.(png|jpe?g|webp|gif|avif|bmp)$/i.test(file.name || ""),
  );
}

function getDroppedImageFile(dt) {
  const files = dt?.files;
  if (!files || files.length === 0) return { file: null, hadFiles: false };
  for (const file of files) {
    if (isSupportedImageFile(file)) {
      return { file, hadFiles: true };
    }
  }
  return { file: null, hadFiles: true };
}

function cleanLayerFilename(file, fallbackName = "Uploaded Image") {
  const raw = typeof file?.name === "string" ? file.name.trim() : "";
  return raw || fallbackName;
}

function syncHudAndStatus() {
  if (typeof ui === "undefined") return;
  const stockLabel = STOCK_LABELS[state.stock] || "80gsm Newsprint";
  const aspectMatch = ASPECT_RATIOS.find((a) => Math.abs(a.ratio - state.sheetAspect) < 0.002);
  const aspectLabel = aspectMatch ? aspectMatch.label : `${Number(state.sheetAspect).toFixed(2)}`;
  ui.setStatusBadge(`${stockLabel} · ${aspectLabel}`);

  const active = getActiveLayer();
  ui.setActiveToolInfo({
    toolLabel: TOOL_LABELS[state.tool] || state.tool,
    layerName: active?.name || "",
    layerVisible: active ? active.visible !== false : true,
    brushMm: state.brushMm,
    viewMode: ui.getState().viewMode,
  });

  if (layerMoveHintEl) {
    layerMoveHintEl.hidden = state.tool !== "move";
  }
}

function replaceLayerWithFile(layer, file) {
  if (!layer || !file) return;
  if (!isSupportedImageFile(file)) {
    ui?.toast("Unsupported file type — drop PNG, JPG, WebP, GIF, or AVIF", { type: "warn" });
    return;
  }
  const beforeSnap = captureSnapshot();
  const objectUrl = URL.createObjectURL(file);
  trackBlobUrl(objectUrl);
  layer.objectUrl = objectUrl;
  layer.url = objectUrl;
  layer.name = cleanLayerFilename(file, layer.name);
  pushUndoSnapshot(beforeSnap);
  uploadImageToSlot(objectUrl, layer.slot, (aspect) => {
    layer.aspect = aspect;
  }).catch(() => {
    ui?.toast(`Could not load "${layer.name}"`, { type: "error" });
  });
  materialDirty = true;
  renderLayerUI();
  syncHudAndStatus();
  requestRender();
}

function addLayerWithImage(url, objectUrl = null, customName = null) {
  if (state.layers.length >= MAX_LAYERS) return null;
  const freeSlot = findFreeSlot();
  if (freeSlot < 0) return null;

  const beforeSnap = captureSnapshot();
  if (objectUrl) trackBlobUrl(objectUrl);
  const id = nextLayerId++;
  const newLayer = {
    id,
    slot: freeSlot,
    name: customName || `Layer ${id}`,
    url,
    objectUrl,
    fit: "cover",
    visible: true,
    aspect: state.sheetAspect,
    transform: { x: 0, y: 0, scale: 1.0, rot: 0.0 },
  };

  state.layers.push(newLayer);
  state.activeLayerId = newLayer.id;
  pushUndoSnapshot(beforeSnap);
  uploadImageToSlot(newLayer.url, newLayer.slot, (aspect) => {
    newLayer.aspect = aspect;
  }).catch(() => {
    ui?.toast(`Could not load "${newLayer.name}"`, { type: "error" });
  });
  materialDirty = true;
  renderLayerUI();
  syncHudAndStatus();
  requestRender();
  return newLayer;
}

function syncLayerInspector() {
  const active = getActiveLayer();
  if (!active) return;

  if (activeLayerLabelEl) {
    activeLayerLabelEl.textContent = active.name.toUpperCase();
    activeLayerLabelEl.title = active.name;
  }
  activePosterGridEl?.querySelectorAll(".chip").forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.poster === active.url);
  });
  activeFitToggleEl?.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.fit === active.fit);
  });
  if (typeof ui !== "undefined") {
    const scalePct = Math.round((active.transform?.scale ?? 1.0) * 100);
    ui.setParam("layerScale", scalePct, false);
  }
}

function renderLayerList() {
  if (layerCountBadgeEl) {
    layerCountBadgeEl.textContent = `${state.layers.length} / ${MAX_LAYERS}`;
  }
  if (addLayerBtn) {
    addLayerBtn.disabled = state.layers.length >= MAX_LAYERS;
  }
  if (!layerListEl) return;

  layerListEl.textContent = "";
  const count = state.layers.length;

  for (let i = count - 1; i >= 0; i--) {
    const layer = state.layers[i];
    const row = document.createElement("div");
    row.className = "layer-row";
    if (layer.id === state.activeLayerId) row.classList.add("active-target");
    row.dataset.layerId = String(layer.id);

    const thumb = document.createElement("img");
    thumb.className = "layer-thumb";
    thumb.src = layer.url;
    thumb.alt = "";
    thumb.title = "Click to replace image";
    thumb.addEventListener("click", (e) => {
      e.stopPropagation();
      pendingUploadLayerId = layer.id;
      thumbUploadInput.value = "";
      thumbUploadInput.click();
    });

    const nameEl = document.createElement("span");
    nameEl.className = "layer-name";
    nameEl.textContent = i === count - 1 ? `${layer.name} (Top)` : layer.name;
    nameEl.title = layer.name;

    const actions = document.createElement("div");
    actions.className = "layer-row-actions";

    const uploadBtn = document.createElement("button");
    uploadBtn.type = "button";
    uploadBtn.className = "layer-icon-btn layer-upload-btn";
    uploadBtn.title = "Upload poster image";
    uploadBtn.setAttribute("aria-label", `Upload image for ${layer.name}`);
    uploadBtn.innerHTML = `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 10.5V2.8"/><path d="M4.8 6 8 2.8 11.2 6"/><path d="M2.5 11.5v1.3a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-1.3"/></svg>`;
    uploadBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      pendingUploadLayerId = layer.id;
      thumbUploadInput.click();
    });

    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "layer-icon-btn";
    upBtn.title = "Move layer up";
    upBtn.innerHTML = `<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 10l4-4 4 4"/></svg>`;
    upBtn.disabled = i === count - 1;
    upBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (i >= state.layers.length - 1) return;
      const beforeSnap = captureSnapshot();
      const tmp = state.layers[i];
      state.layers[i] = state.layers[i + 1];
      state.layers[i + 1] = tmp;
      pushUndoSnapshot(beforeSnap);
      materialDirty = true;
      renderLayerUI();
      syncHudAndStatus();
      requestRender();
    });

    const downBtn = document.createElement("button");
    downBtn.type = "button";
    downBtn.className = "layer-icon-btn";
    downBtn.title = "Move layer down";
    downBtn.innerHTML = `<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6l4 4 4-4"/></svg>`;
    downBtn.disabled = i === 0;
    downBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (i <= 0) return;
      const beforeSnap = captureSnapshot();
      const tmp = state.layers[i];
      state.layers[i] = state.layers[i - 1];
      state.layers[i - 1] = tmp;
      pushUndoSnapshot(beforeSnap);
      materialDirty = true;
      renderLayerUI();
      syncHudAndStatus();
      requestRender();
    });

    const visBtn = document.createElement("button");
    visBtn.type = "button";
    visBtn.className = "layer-icon-btn";
    visBtn.title = layer.visible ? "Hide layer" : "Show layer";
    visBtn.setAttribute("aria-pressed", String(Boolean(layer.visible)));
    if (!layer.visible) visBtn.classList.add("is-off");
    visBtn.innerHTML = layer.visible
      ? `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1.5 8s2.4-4.2 6.5-4.2S14.5 8 14.5 8s-2.4 4.2-6.5 4.2S1.5 8 1.5 8z"/><circle cx="8" cy="8" r="1.8"/></svg>`
      : `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 2.5l11 11"/><path d="M6.4 6.4A2 2 0 0 0 9.6 9.6"/><path d="M1.8 8.3s2.1 3.9 6.2 3.9c1.1 0 2.1-.3 2.9-.7"/><path d="M14.2 7.7S12.1 3.8 8 3.8c-.7 0-1.4.1-2 .3"/></svg>`;
    visBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const beforeSnap = captureSnapshot();
      layer.visible = !layer.visible;
      pushUndoSnapshot(beforeSnap);
      materialDirty = true;
      renderLayerUI();
      syncHudAndStatus();
      requestRender();
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "layer-icon-btn";
    delBtn.title = "Delete layer";
    delBtn.innerHTML = `<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>`;
    delBtn.disabled = count <= 1;
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (state.layers.length <= 1) return;
      const beforeSnap = captureSnapshot();
      const removedName = layer.name;
      cache.clearSlot(layer.slot);
      uploadedSlotUrl[layer.slot] = null;
      const idx = state.layers.findIndex((l) => l.id === layer.id);
      if (idx >= 0) state.layers.splice(idx, 1);
      if (state.activeLayerId === layer.id) {
        state.activeLayerId = state.layers[state.layers.length - 1].id;
      }
      pushUndoSnapshot(beforeSnap);
      materialDirty = true;
      renderLayerUI();
      syncHudAndStatus();
      requestRender();
      ui.toast(`Deleted "${removedName}"`, {
        type: "info",
        actionLabel: "Undo",
        onAction: performUndo,
      });
    });

    actions.append(uploadBtn, upBtn, downBtn, visBtn, delBtn);
    row.append(thumb, nameEl, actions);

    row.addEventListener("click", () => {
      state.activeLayerId = layer.id;
      renderLayerUI();
      syncHudAndStatus();
    });

    let rowDragDepth = 0;
    row.addEventListener("dragenter", (e) => {
      if (!hasDroppedFiles(e.dataTransfer)) return;
      e.preventDefault();
      e.stopPropagation();
      rowDragDepth += 1;
      row.classList.add("is-dragover");
    });
    row.addEventListener("dragover", (e) => {
      if (!hasDroppedFiles(e.dataTransfer)) return;
      e.preventDefault();
      e.stopPropagation();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    });
    row.addEventListener("dragleave", (e) => {
      e.stopPropagation();
      rowDragDepth = Math.max(0, rowDragDepth - 1);
      if (rowDragDepth === 0) row.classList.remove("is-dragover");
    });
    row.addEventListener("drop", (e) => {
      e.preventDefault();
      e.stopPropagation();
      rowDragDepth = 0;
      row.classList.remove("is-dragover");
      const { file, hadFiles } = getDroppedImageFile(e.dataTransfer);
      if (!file) {
        if (hadFiles) {
          ui?.toast("Unsupported file type — drop PNG, JPG, WebP, GIF, or AVIF", { type: "warn" });
        }
        return;
      }
      replaceLayerWithFile(layer, file);
    });

    layerListEl.appendChild(row);
  }
}

function renderLayerUI() {
  renderLayerList();
  syncLayerInspector();
}

function findFreeSlot() {
  const used = new Set(state.layers.map((l) => l.slot));
  for (let s = 0; s < MAX_LAYERS; s++) {
    if (!used.has(s)) return s;
  }
  return -1;
}

addLayerBtn?.addEventListener("click", () => {
  if (state.layers.length >= MAX_LAYERS) return;
  const usedUrls = new Set(state.layers.map((l) => l.url));
  const poster =
    POSTER_LIBRARY.find((p) => !usedUrls.has(p.url)) ||
    POSTER_LIBRARY[state.layers.length % POSTER_LIBRARY.length];
  addLayerWithImage(poster.url);
});

thumbUploadInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  const targetId = pendingUploadLayerId;
  pendingUploadLayerId = null;
  thumbUploadInput.value = "";
  if (!file || targetId == null) return;
  const target = state.layers.find((l) => l.id === targetId);
  if (target) replaceLayerWithFile(target, file);
});

uploadActiveLayerInput?.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  uploadActiveLayerInput.value = "";
  if (!file) return;
  replaceLayerWithFile(getActiveLayer(), file);
});

if (stageEl) {
  let stageDragDepth = 0;
  stageEl.addEventListener("dragenter", (e) => {
    if (!hasDroppedFiles(e.dataTransfer)) return;
    e.preventDefault();
    stageDragDepth += 1;
    stageEl.classList.add("is-dragover");
  });
  stageEl.addEventListener("dragover", (e) => {
    if (!hasDroppedFiles(e.dataTransfer)) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
  });
  stageEl.addEventListener("dragleave", () => {
    stageDragDepth = Math.max(0, stageDragDepth - 1);
    if (stageDragDepth === 0) stageEl.classList.remove("is-dragover");
  });
  stageEl.addEventListener("drop", (e) => {
    e.preventDefault();
    stageDragDepth = 0;
    stageEl.classList.remove("is-dragover");
    const { file, hadFiles } = getDroppedImageFile(e.dataTransfer);
    if (!file) {
      if (hadFiles) {
        ui?.toast("Unsupported file type — drop PNG, JPG, WebP, GIF, or AVIF", { type: "warn" });
      }
      return;
    }
    if (e.shiftKey) {
      if (state.layers.length >= MAX_LAYERS) {
        ui?.toast(`Maximum of ${MAX_LAYERS} layers reached`, { type: "warn" });
        return;
      }
      const objectUrl = URL.createObjectURL(file);
      if (!addLayerWithImage(objectUrl, objectUrl, cleanLayerFilename(file))) {
        URL.revokeObjectURL(objectUrl);
        trackedBlobUrls.delete(objectUrl);
      }
      return;
    }
    replaceLayerWithFile(getActiveLayer(), file);
  });
}

resetTransformBtn?.addEventListener("click", () => {
  const active = getActiveLayer();
  if (!active) return;
  const beforeSnap = captureSnapshot();
  active.transform = { x: 0, y: 0, scale: 1.0, rot: 0.0 };
  ui.setParam("layerScale", 100, false);
  pushUndoSnapshot(beforeSnap);
  materialDirty = true;
  requestRender();
});

activePosterGridEl?.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const posterUrl = chip.dataset.poster;
    const active = getActiveLayer();
    if (!active || !posterUrl) return;

    if (active.url !== posterUrl) {
      const beforeSnap = captureSnapshot();
      active.objectUrl = null;
      active.url = posterUrl;
      const libMatch = POSTER_LIBRARY.find((p) => p.url === posterUrl);
      if (libMatch) active.name = libMatch.name;
      pushUndoSnapshot(beforeSnap);
      uploadImageToSlot(posterUrl, active.slot, (aspect) => {
        active.aspect = aspect;
      }).catch(() => {
        ui?.toast("Failed to load poster artwork", { type: "error" });
      });
    }
    materialDirty = true;
    renderLayerUI();
    syncHudAndStatus();
    requestRender();
  });
});

activeFitToggleEl?.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const fit = btn.dataset.fit;
    const active = getActiveLayer();
    if (!active || !fit || active.fit === fit) return;

    const beforeSnap = captureSnapshot();
    active.fit = fit;
    pushUndoSnapshot(beforeSnap);
    materialDirty = true;
    renderLayerUI();
    requestRender();
  });
});

/* ── Topbar, Weathering, Undo/Redo Wiring ────────────────────── */

function applyWeatheringParams(params) {
  if (!params) return;
  if (params.wetGlaze !== undefined) {
    state.wetGlaze = params.wetGlaze;
    ui.setParam("wetGlaze", Math.round(params.wetGlaze * 100));
  }
  if (params.blisters !== undefined) {
    state.blisters = params.blisters;
    ui.setParam("blisters", Math.round(params.blisters * 100));
  }
  if (params.creaseDepth !== undefined) {
    state.creaseDepth = params.creaseDepth;
    ui.setParam("creaseDepth", Math.round(params.creaseDepth * 100));
  }
  if (params.ageing !== undefined) {
    state.ageing = params.ageing;
    ui.setParam("ageing", Math.round(params.ageing * 100));
  }
  if (params.tearBevel !== undefined) {
    state.fibreBevelMm = params.tearBevel;
    ui.setParam("tearBevel", params.tearBevel);
  }
}

function applyHistorySnapshot(snap) {
  if (!snap) return;
  const prevPreset = state.weatheringPreset;
  const prevCustomSurface = state.customSurface ? JSON.stringify(state.customSurface) : "";
  const prevBackdrop = state.backdrop;
  const prevAspect = state.sheetAspect;

  state.layers = cloneLayersMeta(snap.layers || []);
  state.activeLayerId = snap.activeLayerId ?? state.layers[state.layers.length - 1]?.id ?? 1;
  nextLayerId = snap.nextLayerId ?? nextLayerId;
  state.stock = snap.stock || "80gsm_newsprint";
  if (state.stock === "115gsm_blueback") {
    state.dampness = 0.14;
    state.inkChafe = 0.28;
    state.paperGrain = 0.35;
  } else {
    state.dampness = 0.38;
    state.inkChafe = 0.45;
    state.paperGrain = 0.55;
  }

  state.weatheringPreset = snap.weatheringPreset || "settled";
  state.customSurface = snap.customSurface ? { ...snap.customSurface } : null;
  state.seed = snap.seed ?? 0x51a7e3;
  state.sheetAspect = snap.sheetAspect || SHEET_ASPECT;
  state.backdrop = snap.backdrop || "poster";
  state.backdropAspect = snap.backdropAspect || 1.0;
  state.lightMood = Number(snap.lightMood) || 0;
  state.seams = {
    mode: Number(snap.seams?.mode) || 0,
    lapMm: Number(snap.seams?.lapMm) || 16,
  };

  if (snap.params) {
    applyWeatheringParams(snap.params);
  }

  cache.importSnapshot(snap.gpuSnapshot);

  // Sync artArrayTex slots cleanly
  const usedSlots = new Set(state.layers.map((l) => l.slot));
  for (let s = 0; s < MAX_LAYERS; s++) {
    if (!usedSlots.has(s)) {
      uploadedSlotUrl[s] = null;
    }
  }
  for (const layer of state.layers) {
    if (layer.objectUrl) trackBlobUrl(layer.objectUrl);
    if (uploadedSlotUrl[layer.slot] !== layer.url) {
      uploadImageToSlot(layer.url, layer.slot, (aspect) => {
        layer.aspect = aspect;
      }).catch(() => {});
    }
  }

  // Reload surface maps if preset or custom AI surface changed
  const nextCustomSurface = state.customSurface ? JSON.stringify(state.customSurface) : "";
  if (state.customSurface && nextCustomSurface !== prevCustomSurface) {
    loadCustomSurfaceTextures(state.customSurface.normalUrl, state.customSurface.heightUrl).catch(() => {
      loadSurfaceTextures(WEATHERING_PRESETS[state.weatheringPreset]?.surface || "sharp_wrinkles");
    });
  } else if (!state.customSurface && (state.weatheringPreset !== prevPreset || prevCustomSurface !== "")) {
    loadSurfaceTextures(WEATHERING_PRESETS[state.weatheringPreset]?.surface || "sharp_wrinkles");
  }

  if (state.backdrop !== prevBackdrop) {
    loadBackdrop(state.backdrop);
  }

  // Sync DOM active classes
  document.querySelectorAll("#weatheringRow .seg-btn[data-preset]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.preset === state.weatheringPreset);
  });
  ui.setStock(state.stock, false);
  ui.setSeamMode(state.seams.mode, false);
  document.querySelectorAll("#aspectRow .seg-btn[data-aspect]").forEach((btn) => {
    btn.classList.toggle("active", Math.abs(Number(btn.dataset.aspect) - state.sheetAspect) < 0.002);
  });
  document.querySelectorAll("#backdropRow .seg-btn[data-backdrop]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.backdrop === state.backdrop);
  });
  document.querySelectorAll("#lightMoodRow button[data-mood]").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.mood) === state.lightMood);
  });

  if (state.sheetAspect !== prevAspect) {
    const zoomState = ui.getState().zoom;
    if (zoomState === "fit") {
      camera.setPreset("fit", canvasRect.width, canvasRect.height, state.sheetAspect);
      cam3d.distance = getFitDistance();
    } else {
      camera.setPreset(zoomState >= 3 ? "400" : "100", canvasRect.width, canvasRect.height, state.sheetAspect);
    }
  }

  materialDirty = true;
  renderLayerUI();
  syncHudAndStatus();
  syncUndoRedoUI();
  pruneUnusedBlobUrls();
  requestRender();
}

function performUndo() {
  if (undoHistory.length === 0) return false;
  const currentSnap = captureSnapshot();
  const prevSnap = undoHistory.pop();
  redoHistory.push(currentSnap);
  applyHistorySnapshot(prevSnap);
  return true;
}

function performRedo() {
  if (redoHistory.length === 0) return false;
  const currentSnap = captureSnapshot();
  const nextSnap = redoHistory.pop();
  undoHistory.push(currentSnap);
  applyHistorySnapshot(nextSnap);
  return true;
}

function wireControls() {
  const exportMenuBtn = document.getElementById("exportMenuBtn");
  const exportMenu = document.getElementById("exportMenu");
  const exportPsdBtn = document.getElementById("exportPsdBtn");
  const shortcutsBtn = document.getElementById("shortcutsBtn");
  const shortcutsPop = document.getElementById("shortcutsPop");
  const topUndoBtn = document.getElementById("topUndoBtn");
  const topRedoBtn = document.getElementById("topRedoBtn");
  const weatheringBtns = Array.from(document.querySelectorAll("#weatheringRow .seg-btn[data-preset]"));
  const randomiseBtn = document.getElementById("randomiseBtn");
  const aspectBtns = Array.from(document.querySelectorAll("#aspectRow .seg-btn[data-aspect]"));
  const backdropBtns = Array.from(document.querySelectorAll("#backdropRow .seg-btn[data-backdrop]"));

  const closeMenus = () => {
    exportMenu?.classList.add("hidden");
    exportMenuBtn?.setAttribute("aria-expanded", "false");
    shortcutsPop?.classList.add("hidden");
    shortcutsBtn?.setAttribute("aria-expanded", "false");
  };

  exportMenuBtn?.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = exportMenu?.classList.contains("hidden");
    closeMenus();
    if (open) {
      exportMenu?.classList.remove("hidden");
      exportMenuBtn.setAttribute("aria-expanded", "true");
    }
  });
  exportMenu?.querySelectorAll(".export-item").forEach((el) => {
    el.addEventListener("click", () => {
      closeMenus();
    });
  });
  exportPsdBtn?.addEventListener("click", () => {
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    const { width, height } = resolveExportDimensions(state.sheetAspect, 1600, maxTex);
    ui.toast("Exporting Layered PSD…", { type: "info", durationMs: 2500 });
    exportLayeredPsd(
      gl,
      (o) => renderPass({ ...o, forceFlat: true }),
      state.layers.map((l) => l.name),
      width,
      height,
      {
        onComplete: ({ filename }) => ui.toast(`Saved ${filename}`, { type: "success" }),
        onError: (err) => ui.toast(`PSD export failed: ${err?.message || err}`, { type: "error" }),
      },
    ).catch(() => {});
  });

  shortcutsBtn?.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = shortcutsPop?.classList.contains("hidden");
    closeMenus();
    if (open) {
      shortcutsPop?.classList.remove("hidden");
      shortcutsBtn.setAttribute("aria-expanded", "true");
    }
  });
  window.addEventListener("click", closeMenus);

  topUndoBtn?.addEventListener("click", performUndo);
  topRedoBtn?.addEventListener("click", performRedo);

  weatheringBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const presetId = btn.dataset.preset;
      const preset = WEATHERING_PRESETS[presetId];
      if (!preset) return;

      const beforeSnap = captureSnapshot();
      state.weatheringPreset = preset.id;
      state.customSurface = null;
      weatheringBtns.forEach((b) => b.classList.toggle("active", b === btn));
      loadSurfaceTextures(preset.surface);
      applyWeatheringParams(preset.params);
      cache.applyWeatheringTears(
        state.layers.map((l) => l.slot),
        preset.tearLevel,
        state.seed,
      );
      cache.applyWeatheringBlisters(preset.tearLevel, state.seed);
      pushUndoSnapshot(beforeSnap);
      materialDirty = true;
      requestRender();
    });
  });

  aspectBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const aspect = Number(btn.dataset.aspect);
      if (!(aspect > 0) || Math.abs(aspect - state.sheetAspect) < 0.002) return;
      const beforeSnap = captureSnapshot();
      state.sheetAspect = aspect;
      aspectBtns.forEach((b) => b.classList.toggle("active", b === btn));
      const zoomState = ui.getState().zoom;
      if (zoomState === "fit") {
        camera.setPreset("fit", canvasRect.width, canvasRect.height, state.sheetAspect);
        cam3d.distance = getFitDistance();
      } else {
        camera.setPreset(
          zoomState >= 3 ? "400" : "100",
          canvasRect.width,
          canvasRect.height,
          state.sheetAspect,
        );
      }
      pushUndoSnapshot(beforeSnap);
      syncHudAndStatus();
      materialDirty = true;
      requestRender();
    });
  });

  backdropBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const backdropId = btn.dataset.backdrop;
      if (!backdropId || backdropId === state.backdrop) return;
      const beforeSnap = captureSnapshot();
      backdropBtns.forEach((b) => b.classList.toggle("active", b === btn));
      loadBackdrop(backdropId);
      pushUndoSnapshot(beforeSnap);
    });
  });

  randomiseBtn?.addEventListener("click", () => {
    const beforeSnap = captureSnapshot();
    const nextSeed = (Math.random() * 0xffffffff) >>> 0;
    state.seed = nextSeed;
    const randomised = randomisePreset(state.weatheringPreset, nextSeed);
    applyWeatheringParams(randomised.params);
    cache.applyWeatheringTears(
      state.layers.map((l) => l.slot),
      randomised.tearLevel,
      nextSeed,
    );
    cache.applyWeatheringBlisters(randomised.tearLevel, nextSeed);
    pushUndoSnapshot(beforeSnap);
    materialDirty = true;
    requestRender();
  });

  // Coalesced undo/redo for continuous sliders
  const undoSliderKeys = [
    ["layerScale", "layerScale"],
    ["wetGlaze", "wetGlaze"],
    ["blisters", "blisters"],
    ["creaseDepth", "creaseDepth"],
    ["ageing", "ageing"],
    ["tearBevel", "tearBevel"],
  ];
  const valueChangingKeys = new Set([
    "ArrowLeft",
    "ArrowRight",
    "ArrowUp",
    "ArrowDown",
    "Home",
    "End",
    "PageUp",
    "PageDown",
  ]);
  for (const [elId, key] of undoSliderKeys) {
    const inp = document.getElementById(elId);
    if (!inp) continue;
    let didInput = false;
    const captureFresh = () => {
      didInput = false;
      sliderBeforeSnapshots.set(key, captureSnapshot());
    };
    const onKeyDown = (e) => {
      if (!valueChangingKeys.has(e.key)) return;
      if (!sliderBeforeSnapshots.has(key)) {
        didInput = false;
        sliderBeforeSnapshots.set(key, captureSnapshot());
      }
    };
    const onInput = () => {
      didInput = true;
    };
    const commitChange = () => {
      const snap = sliderBeforeSnapshots.get(key);
      sliderBeforeSnapshots.delete(key);
      didInput = false;
      if (snap) {
        pushUndoSnapshot(snap);
      }
    };
    const clearIfUnchanged = () => {
      if (!didInput) {
        sliderBeforeSnapshots.delete(key);
      }
    };
    inp.addEventListener("pointerdown", captureFresh);
    inp.addEventListener("keydown", onKeyDown);
    inp.addEventListener("input", onInput);
    inp.addEventListener("change", commitChange);
    inp.addEventListener("pointerup", clearIfUnchanged);
    inp.addEventListener("pointercancel", clearIfUnchanged);
    inp.addEventListener("blur", clearIfUnchanged);
  }
}

const PARAM_MAP = {
  layerScale: (n) => {
    const active = getActiveLayer();
    if (!active) return;
    if (!active.transform) active.transform = { x: 0, y: 0, scale: 1.0, rot: 0.0 };
    active.transform.scale = n;
  },
  wetGlaze: (n) => { state.wetGlaze = n; },
  blisters: (n) => { state.blisters = n; },
  creaseDepth: (n) => { state.creaseDepth = n; },
  ageing: (n) => { state.ageing = n; },
  tearBevel: (_n, raw) => { state.fibreBevelMm = raw; },
  brushSize: (_n, raw) => { state.brushMm = raw; },
};

/* ── Smooth 3D Camera Presets & Animation ────────────────────── */

let camAnimRaf = 0;

function cancelCamAnimation() {
  if (camAnimRaf) {
    cancelAnimationFrame(camAnimRaf);
    camAnimRaf = 0;
  }
}

function animateCam3D(target, durationMs = 220) {
  cancelCamAnimation();
  const start = {
    yaw: cam3d.yaw,
    pitch: cam3d.pitch,
    distance: cam3d.distance,
    targetX: cam3d.targetX,
    targetY: cam3d.targetY,
  };
  const end = {
    yaw: target.yaw ?? start.yaw,
    pitch: target.pitch ?? start.pitch,
    distance: target.distance ?? start.distance,
    targetX: target.targetX ?? start.targetX,
    targetY: target.targetY ?? start.targetY,
  };
  const t0 = performance.now();
  const step = (now) => {
    const rawT = Math.min(1, (now - t0) / durationMs);
    const ease = 1 - (1 - rawT) * (1 - rawT) * (1 - rawT);
    cam3d.yaw = start.yaw + (end.yaw - start.yaw) * ease;
    cam3d.pitch = start.pitch + (end.pitch - start.pitch) * ease;
    cam3d.distance = start.distance + (end.distance - start.distance) * ease;
    cam3d.targetX = start.targetX + (end.targetX - start.targetX) * ease;
    cam3d.targetY = start.targetY + (end.targetY - start.targetY) * ease;
    if (rawT >= 1 && target.forceProj !== undefined) {
      cam3d.forceProj = target.forceProj;
    } else if (target.forceProj !== undefined && rawT < 1) {
      cam3d.forceProj = target.forceProj === null ? null : target.forceProj;
    }
    updateNavGizmo();
    requestRender();
    if (rawT < 1) {
      camAnimRaf = requestAnimationFrame(step);
    } else {
      camAnimRaf = 0;
    }
  };
  camAnimRaf = requestAnimationFrame(step);
}

function applyNavPreset(preset) {
  if (!is3DView()) {
    ui.setViewMode("3d", true);
  }
  if (preset === "front") {
    const targetDist = ui.getState().zoom === "fit" ? getFitDistance() : cam3d.distance;
    animateCam3D({
      yaw: 0,
      pitch: 0,
      targetX: 0,
      targetY: 0,
      distance: targetDist,
      forceProj: null,
    });
    return;
  }
  if (preset === "angle") {
    animateCam3D({
      yaw: -0.58,
      pitch: 0.22,
      forceProj: null,
    });
    return;
  }
  if (preset === "toggleProj") {
    cancelCamAnimation();
    cam3d.forceProj = isOrthoCamera(cam3d) ? "persp" : "ortho";
    updateNavGizmo();
    requestRender();
  }
}

/* ── AI Cancellation Hook (wired in wireAIStudio) ─────────────── */

let cancelActiveAIHandler = null;

function stopRecordingCleanly() {
  if (recTimerId) {
    clearInterval(recTimerId);
    recTimerId = null;
  }
  if (recording && recording.state === "recording") {
    try {
      recording.stop();
    } catch {
      ui.setRecordingState(false, 0);
    }
  } else {
    ui.setRecordingState(false, 0);
  }
  return false;
}

const ui = initUI({
  onStockChange: (stockId) => {
    if (stockId === state.stock) return;
    const beforeSnap = captureSnapshot();
    state.stock = stockId;
    if (stockId === "115gsm_blueback") {
      state.dampness = 0.14;
      state.inkChafe = 0.28;
      state.paperGrain = 0.35;
    } else {
      state.dampness = 0.38;
      state.inkChafe = 0.45;
      state.paperGrain = 0.55;
    }
    pushUndoSnapshot(beforeSnap);
    syncHudAndStatus();
    materialDirty = true;
    requestRender();
  },
  onSeamChange: (seamMode) => {
    const nextMode = Number(seamMode) || 0;
    if (nextMode === state.seams.mode) return;
    const beforeSnap = captureSnapshot();
    state.seams.mode = nextMode;
    pushUndoSnapshot(beforeSnap);
    materialDirty = true;
    requestRender();
  },
  onParamChange: (key, norm, raw) => {
    const fn = PARAM_MAP[key];
    if (fn) {
      fn(norm, raw);
      if (key === "brushSize") {
        syncHudAndStatus();
        // Live centred preview ring while dragging Size slider in the dock.
        const cx = (canvasRect.left || 0) + (canvasRect.width || window.innerWidth) * 0.5;
        const cy = (canvasRect.top || 0) + (canvasRect.height || window.innerHeight) * 0.45;
        ui.updateBrushCursor(cx, cy, true, brushDiameterPx());
        clearTimeout(window.__brushPreviewTimer);
        window.__brushPreviewTimer = setTimeout(() => {
          ui.updateBrushCursor(cx, cy, false, brushDiameterPx());
        }, 550);
      }
      materialDirty = true;
      requestRender();
    }
  },
  onToolChange: (toolId) => {
    state.tool = toolId;
    document.body.dataset.tool = toolId;
    syncHudAndStatus();
  },
  onViewChange: (_vm, idx) => {
    state.viewMode = Number(idx) || 0;
    // Gentle 3/4 auto-tilt when entering Z-Layers from flat Front Ortho so layer separation is legible.
    if (state.viewMode === 2 && isOrthoCamera(cam3d) && Math.abs(cam3d.yaw) < 0.02 && Math.abs(cam3d.pitch) < 0.02) {
      animateCam3D({ yaw: -0.42, pitch: 0.16, forceProj: null });
    }
    updateNavGizmo();
    syncHudAndStatus();
    requestRender();
  },
  onNavPreset: (preset) => {
    applyNavPreset(preset);
  },
  onZoom: (val) => {
    cancelCamAnimation();
    camera.setPreset(val === "fit" ? "fit" : val >= 3 ? "400" : "100", canvasRect.width, canvasRect.height, state.sheetAspect);
    cam3d.distance = val === "fit" ? getFitDistance() : val >= 3 ? 0.48 : 1.05;
    if (val === "fit") {
      cam3d.targetX = 0;
      cam3d.targetY = 0;
    }
    requestRender();
  },
  onGimbalChange: (p) => {
    if (p && typeof p === "object") {
      state.lightAz = p.azimuthDeg ?? p.azimuth ?? state.lightAz;
      state.lightEl = p.elevationDeg ?? p.elevation ?? state.lightEl;
      materialDirty = true;
      requestRender();
    }
  },
  onPresetRip: () => {
    const beforeSnap = captureSnapshot();
    const level = WEATHERING_PRESETS[state.weatheringPreset]?.tearLevel || state.weatheringPreset;
    cache.applyWeatheringTears(
      state.layers.map((l) => l.slot),
      level,
      state.seed,
    );
    cache.applyWeatheringBlisters(level, state.seed);
    pushUndoSnapshot(beforeSnap);
    requestRender();
  },
  onClear: () => {
    const beforeSnap = captureSnapshot();
    cache.clearAll();
    pushUndoSnapshot(beforeSnap);
    requestRender();
    ui.toast("Cleared all marks", {
      type: "info",
      actionLabel: "Undo",
      onAction: performUndo,
    });
  },
  onUndo: performUndo,
  onRedo: performRedo,
  onPanModeChange: (held) => {
    spaceHeld = held;
  },
  onCancelAI: () => {
    cancelActiveAIHandler?.();
  },
  onExport4K: () => {
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    const { width, height } = resolveExportDimensions(state.sheetAspect, 2880, maxTex);
    ui.toast("Exporting 4K PNG…", { type: "info", durationMs: 2500 });
    return exportCompositePng(gl, (o) => renderPass({ ...o, forceFlat: true }), width, height, {
      onComplete: ({ filename }) => ui.toast(`Saved ${filename}`, { type: "success" }),
      onError: (err) => ui.toast(`PNG export failed: ${err?.message || err}`, { type: "error" }),
    }).catch(() => {});
  },
  onRecordToggle: (next) => {
    if (!next || (recording && recording.state === "recording")) {
      return stopRecordingCleanly();
    }
    if (typeof MediaRecorder === "undefined" || typeof canvas.captureStream !== "function") {
      ui.toast("Video recording is not supported in this browser", { type: "error" });
      return false;
    }
    const candidates = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
    const mimeType = candidates.find((m) => {
      try {
        return typeof MediaRecorder.isTypeSupported !== "function" || MediaRecorder.isTypeSupported(m);
      } catch {
        return false;
      }
    });
    if (!mimeType) {
      ui.toast("No supported WebM video codec found for recording", { type: "error" });
      return false;
    }

    try {
      const stream = canvas.captureStream(30);
      recChunks = [];
      recording = new MediaRecorder(stream, { mimeType });
    } catch (err) {
      ui.toast(`Could not start recording: ${err?.message || err}`, { type: "error" });
      recording = null;
      return false;
    }

    recording.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recChunks.push(e.data);
    };
    recording.onstop = () => {
      if (recTimerId) {
        clearInterval(recTimerId);
        recTimerId = null;
      }
      const blob = new Blob(recChunks, { type: "video/webm" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "surface-lab-clip.webm";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
      ui.setRecordingState(false, 0);
      ui.toast("Saved surface-lab-clip.webm", { type: "success" });
    };
    recording.onerror = () => {
      stopRecordingCleanly();
      ui.toast("Recording stopped due to a media error", { type: "error" });
    };

    recStartMs = Date.now();
    ui.setRecordingState(true, 0);
    recTimerId = setInterval(() => {
      ui.setRecordingState(true, Math.floor((Date.now() - recStartMs) / 1000));
    }, 1000);
    recording.start();
    requestRender();
    return true;
  },
});

wireControls();
applyWeatheringParams(defaultWeathering.params);
renderLayerUI();
syncHudAndStatus();
syncUndoRedoUI();

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && recording && recording.state === "recording") {
    e.preventDefault();
    stopRecordingCleanly();
  }
});

let lastDoc = null;
let lastClient = null;
let lastMoveTime = 0;
let smoothVel = 0.45;
let smoothCrossGrain = 0.55;

function brushDiameterPx() {
  const sheetPxW = is3DView()
    ? (canvasRect.height * state.sheetAspect) / (2 * Math.max(0.35, cam3d.distance) * Math.tan((35 * Math.PI) / 360))
    : camera.sheetPixelWidth(canvasRect.width, canvasRect.height, state.sheetAspect);
  return (state.brushMm / DOC_WIDTH_MM) * 1.1 * sheetPxW;
}

function shouldShowBrush(doc, altKey) {
  if (!doc) return false;
  const outsidePoster = doc.u < 0 || doc.u > 1 || doc.v < 0 || doc.v > 1;
  return (
    state.tool !== "orbit" &&
    state.tool !== "move" &&
    !spaceHeld &&
    activeDrag !== "cam3d_orbit" &&
    !(is3DView() && (altKey || outsidePoster))
  );
}

function clientToDoc(cx, cy) {
  if (is3DView()) {
    return mesh3d.raycastSheetPlane(
      cx - canvasRect.left,
      cy - canvasRect.top,
      canvasRect.width,
      canvasRect.height,
      cam3d,
      state.sheetAspect,
      getActiveSheetZ(),
    );
  }
  return camera.screenToDoc(cx - canvasRect.left, cy - canvasRect.top, canvasRect.width, canvasRect.height, state.sheetAspect);
}

function canvasToLayerUv(u, v, xf, sheetAspect) {
  const t = xf || { x: 0, y: 0, scale: 1.0, rot: 0.0 };
  const aspect = sheetAspect > 0 ? sheetAspect : SHEET_ASPECT;
  const px = (u - 0.5 - (t.x || 0)) * aspect;
  const py = v - 0.5 - (t.y || 0);
  const rot = t.rot || 0;
  const c = Math.cos(-rot);
  const s = Math.sin(-rot);
  const invScale = 1.0 / Math.max(t.scale ?? 1.0, 0.15);
  const rx = (c * px + s * py) * invScale;
  const ry = (-s * px + c * py) * invScale;
  return {
    u: rx / aspect + 0.5,
    v: ry + 0.5,
  };
}

canvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
});

canvas.addEventListener("dblclick", () => {
  if (is3DView()) {
    cancelCamAnimation();
    Object.assign(cam3d, DEFAULT_CAM3D, { distance: getFitDistance() });
    updateNavGizmo();
    requestRender();
  }
});

canvas.addEventListener("pointerleave", () => {
  ui.updateBrushCursor(0, 0, false, 0, state.tool);
});

canvas.addEventListener("pointerdown", (e) => {
  const doc = clientToDoc(e.clientX, e.clientY);
  lastDoc = doc;
  lastClient = { x: e.clientX, y: e.clientY };
  lastMoveTime = performance.now();
  smoothVel = 0.45;
  smoothCrossGrain = 0.55;

  const in3D = is3DView();
  const outsidePoster = !doc || doc.u < 0 || doc.u > 1 || doc.v < 0 || doc.v > 1;
  if (in3D && (e.button === 1 || e.button === 2 || e.altKey)) {
    e.preventDefault();
    cancelCamAnimation();
    canvas.setPointerCapture(e.pointerId);
    activeDrag = "cam3d_orbit";
    return;
  }
  if (spaceHeld || state.tool === "orbit") {
    cancelCamAnimation();
    canvas.setPointerCapture(e.pointerId);
    activeDrag = spaceHeld ? "pan" : "orbit";
    return;
  }
  if (in3D && outsidePoster) {
    cancelCamAnimation();
    canvas.setPointerCapture(e.pointerId);
    activeDrag = "cam3d_orbit";
    return;
  }

  const activeLayer = getActiveLayer();
  if (activeLayer && activeLayer.visible === false) {
    ui.toast("Active layer is hidden", {
      type: "warn",
      actionLabel: "Show Layer",
      onAction: () => {
        const beforeSnap = captureSnapshot();
        activeLayer.visible = true;
        pushUndoSnapshot(beforeSnap);
        materialDirty = true;
        renderLayerUI();
        syncHudAndStatus();
        requestRender();
      },
    });
    return;
  }

  if (!doc) return;

  canvas.setPointerCapture(e.pointerId);
  dragBeforeSnapshot = captureSnapshot();

  if (state.tool === "move") {
    activeDrag = "move";
    return;
  }
  activeDrag = state.tool;
  cache.beginStroke();
  const activeSlot = activeLayer?.slot ?? 0;
  const layerDoc = canvasToLayerUv(doc.u, doc.v, activeLayer?.transform, state.sheetAspect);
  if (activeDrag === "tear") {
    cache.paintTearStroke(layerDoc.u, layerDoc.v, layerDoc.u, layerDoc.v, state.brushMm, false, activeSlot, smoothVel, smoothCrossGrain);
  } else if (activeDrag === "heal") {
    cache.paintTearStroke(layerDoc.u, layerDoc.v, layerDoc.u, layerDoc.v, state.brushMm, true, activeSlot);
  } else if (activeDrag === "blister") {
    cache.paintBlisterStroke(layerDoc.u, layerDoc.v, layerDoc.u, layerDoc.v, state.brushMm, false, 0.28, state.seed, true);
  } else if (activeDrag === "paste") {
    cache.paintPasteStroke(doc.u, doc.v, doc.u, doc.v, state.brushMm, state.pasteLoad);
  } else if (activeDrag === "crease") {
    cache.paintCreaseLine(doc.u, doc.v, doc.u, doc.v, state.creaseDepth);
  }
  requestRender();
});

canvas.addEventListener("pointermove", (e) => {
  const doc = clientToDoc(e.clientX, e.clientY);
  const in3D = is3DView();
  ui.updateBrushCursor(e.clientX, e.clientY, shouldShowBrush(doc, e.altKey), brushDiameterPx(), state.tool);
  if (!activeDrag || !lastClient) return;

  const activeLayer = getActiveLayer();
  const activeSlot = activeLayer?.slot ?? 0;
  if (activeDrag === "cam3d_orbit") {
    const dx = e.clientX - lastClient.x;
    const dy = e.clientY - lastClient.y;
    cam3d.yaw += dx * 0.006;
    cam3d.pitch = Math.min(1.1, Math.max(-1.1, cam3d.pitch + dy * 0.006));
    cam3d.forceProj = null;
    updateNavGizmo();
  } else if (activeDrag === "pan") {
    if (in3D) {
      const worldPerPx = (2 * cam3d.distance * Math.tan((35 * Math.PI) / 360)) / Math.max(canvasRect.height, 1);
      cam3d.targetX = Math.min(1.5, Math.max(-1.5, cam3d.targetX - (e.clientX - lastClient.x) * worldPerPx));
      cam3d.targetY = Math.min(1.5, Math.max(-1.5, cam3d.targetY + (e.clientY - lastClient.y) * worldPerPx));
    } else {
      camera.panX += (e.clientX - lastClient.x) / Math.max(canvasRect.width, 1);
      camera.panY -= (e.clientY - lastClient.y) / Math.max(canvasRect.height, 1);
    }
  } else if (activeDrag === "orbit") {
    state.lightAz = (state.lightAz + (e.clientX - lastClient.x) * 0.5 + 360) % 360;
    state.lightEl = Math.min(82, Math.max(8, state.lightEl - (e.clientY - lastClient.y) * 0.3));
    materialDirty = true;
    ui.setGimbal(state.lightAz, state.lightEl);
  } else if (activeDrag === "move") {
    if (activeLayer) {
      if (!activeLayer.transform) activeLayer.transform = { x: 0, y: 0, scale: 1.0, rot: 0.0 };
      if (e.shiftKey) {
        const dx = e.clientX - lastClient.x;
        activeLayer.transform.rot += dx * 0.01;
        materialDirty = true;
      } else if (doc && lastDoc) {
        activeLayer.transform.x += doc.u - lastDoc.u;
        activeLayer.transform.y += doc.v - lastDoc.v;
        materialDirty = true;
      }
    }
  } else if (activeDrag === "tear" && doc && lastDoc) {
    const now = performance.now();
    const dtSec = Math.max((now - lastMoveTime) * 0.001, 0.008);
    const docDist = Math.hypot(doc.u - lastDoc.u, doc.v - lastDoc.v);
    const vel = Math.min(1, Math.max(0, docDist / dtSec / 1.4));
    smoothVel = smoothVel * 0.78 + vel * 0.22;
    if (docDist >= 0.002) {
      const rawCg = Math.abs(doc.u - lastDoc.u) / docDist;
      smoothCrossGrain = smoothCrossGrain * 0.78 + rawCg * 0.22;
    }
    lastMoveTime = now;
    const p0 = canvasToLayerUv(lastDoc.u, lastDoc.v, activeLayer?.transform, state.sheetAspect);
    const p1 = canvasToLayerUv(doc.u, doc.v, activeLayer?.transform, state.sheetAspect);
    cache.paintTearStroke(p0.u, p0.v, p1.u, p1.v, state.brushMm, false, activeSlot, smoothVel, smoothCrossGrain);
  } else if (activeDrag === "heal" && doc && lastDoc) {
    const p0 = canvasToLayerUv(lastDoc.u, lastDoc.v, activeLayer?.transform, state.sheetAspect);
    const p1 = canvasToLayerUv(doc.u, doc.v, activeLayer?.transform, state.sheetAspect);
    cache.paintTearStroke(p0.u, p0.v, p1.u, p1.v, state.brushMm, true, activeSlot);
  } else if (activeDrag === "blister" && doc && lastDoc) {
    const p0 = canvasToLayerUv(lastDoc.u, lastDoc.v, activeLayer?.transform, state.sheetAspect);
    const p1 = canvasToLayerUv(doc.u, doc.v, activeLayer?.transform, state.sheetAspect);
    cache.paintBlisterStroke(p0.u, p0.v, p1.u, p1.v, state.brushMm, false, 0.09, state.seed, true);
  } else if (activeDrag === "paste" && doc && lastDoc) {
    cache.paintPasteStroke(lastDoc.u, lastDoc.v, doc.u, doc.v, state.brushMm, state.pasteLoad);
  } else if (activeDrag === "crease" && doc && lastDoc) {
    cache.paintCreaseLine(lastDoc.u, lastDoc.v, doc.u, doc.v, state.creaseDepth);
  }

  lastDoc = doc;
  lastClient = { x: e.clientX, y: e.clientY };
  requestRender();
});

function finishActiveDrag() {
  if (activeDrag) {
    activeDrag = null;
    if (dragBeforeSnapshot) {
      pushUndoSnapshot(dragBeforeSnapshot);
      dragBeforeSnapshot = null;
    }
    requestRender();
  } else {
    dragBeforeSnapshot = null;
  }
}

window.addEventListener("pointerup", finishActiveDrag);
window.addEventListener("pointercancel", finishActiveDrag);

canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    cancelCamAnimation();
    if (is3DView()) {
      const maxDist = Math.max(4.5, getFitDistance() * 2.0);
      cam3d.distance = Math.min(maxDist, Math.max(0.45, cam3d.distance * (e.deltaY < 0 ? 0.90 : 1.11)));
    } else {
      camera.zoomAt(
        e.deltaY < 0 ? 1.12 : 0.89,
        e.clientX - canvasRect.left,
        e.clientY - canvasRect.top,
        canvasRect.width,
        canvasRect.height,
        state.sheetAspect,
      );
    }
    const doc = clientToDoc(e.clientX, e.clientY);
    ui.updateBrushCursor(e.clientX, e.clientY, shouldShowBrush(doc, e.altKey), brushDiameterPx(), state.tool);
    requestRender();
  },
  { passive: false },
);

function updateNavGizmo() {
  const wrap = document.getElementById("navGizmoWrap");
  if (!wrap) return;
  wrap.classList.toggle("hidden", !is3DView());
  const cy = Math.cos(-cam3d.yaw);
  const sy = Math.sin(-cam3d.yaw);
  const cp = Math.cos(-cam3d.pitch);
  const sp = Math.sin(-cam3d.pitch);
  const proj = (x, y, z) => {
    const x1 = x * cy + z * sy;
    const z1 = -x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    return [38 + x1 * 24, 38 - y2 * 24];
  };
  const axes = [
    ["X", [1, 0, 0]],
    ["Y", [0, 1, 0]],
    ["Z", [0, 0, 1]],
  ];
  for (const [k, [ax, ay, az]] of axes) {
    const [px, py] = proj(ax, ay, az);
    document.getElementById(`gizmoLine${k}`)?.setAttribute("x2", px.toFixed(1));
    document.getElementById(`gizmoLine${k}`)?.setAttribute("y2", py.toFixed(1));
    document.getElementById(`gizmoDot${k}`)?.setAttribute("cx", px.toFixed(1));
    document.getElementById(`gizmoDot${k}`)?.setAttribute("cy", py.toFixed(1));
    document.getElementById(`gizmoTxt${k}`)?.setAttribute("x", px.toFixed(1));
    document.getElementById(`gizmoTxt${k}`)?.setAttribute("y", (py + 0.5).toFixed(1));
  }
  const projBtn = document.getElementById("navProjBtn");
  if (projBtn) projBtn.textContent = isOrthoCamera(cam3d) ? "Ortho" : "Persp";
}

function wireNavGizmo() {
  const gizmo = document.getElementById("navGizmo");
  const frontBtn = document.getElementById("navFrontBtn");
  const angleBtn = document.getElementById("navAngleBtn");
  const projBtn = document.getElementById("navProjBtn");
  let dragging = false;
  let downX = 0;
  let downY = 0;
  let lx = 0;
  let ly = 0;
  gizmo?.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    e.stopPropagation();
    cancelCamAnimation();
    dragging = true;
    downX = e.clientX;
    downY = e.clientY;
    lx = e.clientX;
    ly = e.clientY;
    gizmo.setPointerCapture(e.pointerId);
  });
  gizmo?.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    cam3d.yaw += (e.clientX - lx) * 0.01;
    cam3d.pitch = Math.min(1.1, Math.max(-1.1, cam3d.pitch + (e.clientY - ly) * 0.01));
    cam3d.forceProj = null;
    lx = e.clientX;
    ly = e.clientY;
    updateNavGizmo();
    requestRender();
  });
  gizmo?.addEventListener("pointerup", (e) => {
    const moved = Math.hypot(e.clientX - downX, e.clientY - downY);
    dragging = false;
    if (moved < 4) applyNavPreset("front");
  });
  gizmo?.addEventListener("pointercancel", () => { dragging = false; });
  frontBtn?.addEventListener("click", () => applyNavPreset("front"));
  angleBtn?.addEventListener("click", () => applyNavPreset("angle"));
  projBtn?.addEventListener("click", () => applyNavPreset("toggleProj"));
  updateNavGizmo();

  // Hide Debug Clay view behind dev toggle / D shortcut.
  const debugPill = document.querySelector('#viewPill [data-view="debug"]');
  const devDebugToggle = document.getElementById("devDebugToggle");
  const setDebugVisible = (on) => {
    const show = Boolean(on);
    if (devDebugToggle) devDebugToggle.checked = show;
    debugPill?.classList.toggle("hidden", !show);
    if (!show && Number(state.viewMode) === 3) {
      document.querySelector('#viewPill [data-view="3d"]')?.click();
    }
  };
  devDebugToggle?.addEventListener("change", () => setDebugVisible(devDebugToggle.checked));
  window.addEventListener("keydown", (e) => {
    if (e.target?.matches?.("input, textarea, select")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "d" || e.key === "D") setDebugVisible(debugPill?.classList.contains("hidden"));
  });
}

window.__studioDebug = {
  setCam(yawDeg, pitchDeg, dist = 1.72, forceProj = "persp") {
    cancelCamAnimation();
    cam3d.yaw = (yawDeg * Math.PI) / 180;
    cam3d.pitch = Math.min(1.35, Math.max(-1.35, (pitchDeg * Math.PI) / 180));
    cam3d.distance = dist;
    cam3d.forceProj = forceProj;
    updateNavGizmo();
    requestRender();
  },
  getCam: () => ({ ...cam3d }),
};

wireNavGizmo();

function wireAIStudio() {
  const aiWeatherBtn = document.getElementById("aiWeatherBtn");
  const aiPolishBtn = document.getElementById("aiPolishBtn");
  const aiEngineTag = document.getElementById("aiEngineTag");
  const aiStatus = document.getElementById("aiStatus");
  const aiControls = document.getElementById("aiPolishControls");
  const aiOverlay = document.getElementById("aiPolishOverlay");
  const aiMixInput = document.getElementById("aiPolishMix");
  const aiMixVal = document.getElementById("aiPolishMixVal");
  const aiTypeLockBtn = document.getElementById("aiTypeLockBtn");
  const aiClearBtn = document.getElementById("aiClearBtn");
  const stageBadge = document.getElementById("aiStageBadge");
  const stageBadgeText = document.getElementById("aiStageBadgeText");
  const stageCancelBtn = document.getElementById("aiStageCancelBtn");
  const stageCompareBtn = document.getElementById("aiStageCompareBtn");
  const stageExitBtn = document.getElementById("aiStageExitBtn");

  let lastPolish = null;
  let polishCam = null;
  let typeLock = true;
  if (aiTypeLockBtn) aiTypeLockBtn.classList.add("active");
  let badgeTimer = null;
  let aiAbortController = null;
  let aiStatusInfo = null;
  let aiEngineLabel = "Nano Banana";

  const setStatus = (msg) => {
    if (!aiStatus) return;
    aiStatus.textContent = msg;
    aiStatus.classList.toggle("hidden", !msg);
  };

  const aiStudioSection = document.getElementById("aiStudioSection");
  const isLocalHost =
    location.hostname === "localhost" ||
    location.hostname === "127.0.0.1" ||
    location.hostname === "[::1]";

  if (isLocalHost) {
    fetch("/api/ai-status")
      .then((r) => (r.ok ? r.json() : null))
      .then((info) => {
        if (!info) return;
        aiStatusInfo = info;
        aiStudioSection?.classList.remove("hidden");
        if (info.label) {
          aiEngineLabel = info.label;
          if (aiEngineTag) aiEngineTag.textContent = info.label;
        }
        if (info.available === false) {
          const notice = info.reason || "gemini-api CLI not found on PATH";
          setStatus(`AI offline: ${notice}`);
        }
      })
      .catch(() => {});
  }

  const showBadge = (text, { busy = false, exitBtn = false, autoHideMs = 0 } = {}) => {
    if (!stageBadge || !stageBadgeText) return;
    if (badgeTimer) {
      clearTimeout(badgeTimer);
      badgeTimer = null;
    }
    stageBadgeText.textContent = text;
    stageBadge.classList.toggle("is-busy", busy);
    stageCancelBtn?.classList.toggle("hidden", !busy);
    stageCompareBtn?.classList.toggle("hidden", !exitBtn);
    stageExitBtn?.classList.toggle("hidden", !exitBtn);
    stageBadge.classList.remove("hidden");
    if (autoHideMs > 0) {
      badgeTimer = setTimeout(() => {
        if (!stageBadge.classList.contains("is-busy")) stageBadge.classList.add("hidden");
      }, autoHideMs);
    }
  };

  const hideBadge = () => {
    if (badgeTimer) {
      clearTimeout(badgeTimer);
      badgeTimer = null;
    }
    stageBadge?.classList.add("hidden");
    stageBadge?.classList.remove("is-busy");
    stageCancelBtn?.classList.add("hidden");
    stageCompareBtn?.classList.add("hidden");
    stageExitBtn?.classList.add("hidden");
  };

  cancelActiveAIHandler = () => {
    if (aiAbortController) {
      aiAbortController.abort();
    }
  };

  stageCancelBtn?.addEventListener("click", (e) => {
    e.stopPropagation();
    cancelActiveAIHandler?.();
  });

  const restoreCompare = () => {
    if (!aiOverlay || !lastPolish) return;
    stageCompareBtn?.classList.remove("is-comparing");
    if (!aiOverlay.classList.contains("hidden")) {
      aiOverlay.style.opacity = String(Math.max(0, Math.min(1, Number(aiMixInput?.value ?? 100) / 100)));
    }
  };
  stageCompareBtn?.addEventListener("pointerdown", () => {
    if (!aiOverlay || aiOverlay.classList.contains("hidden")) return;
    stageCompareBtn.classList.add("is-comparing");
    aiOverlay.style.opacity = "0";
  });
  stageCompareBtn?.addEventListener("pointerup", restoreCompare);
  stageCompareBtn?.addEventListener("pointerleave", restoreCompare);
  stageCompareBtn?.addEventListener("pointercancel", restoreCompare);

  const dismissPolishPreview = () => {
    if (!aiOverlay || aiOverlay.classList.contains("hidden")) return;
    aiOverlay.classList.add("hidden");
    aiOverlay.style.transform = "";
    if (!stageBadge?.classList.contains("is-busy")) hideBadge();
  };

  // Pin the static AI Polish image to live zoom & pan so scrolling/Fit/100%/400% stay locked.
  syncPolishTransform = () => {
    if (!aiOverlay || aiOverlay.classList.contains("hidden") || !polishCam) return;
    const now3D = is3DView();
    if (now3D !== polishCam.is3D) {
      dismissPolishPreview();
      return;
    }
    if (now3D) {
      if (Math.abs(cam3d.yaw - polishCam.yaw) > 0.004 || Math.abs(cam3d.pitch - polishCam.pitch) > 0.004) {
        dismissPolishPreview();
        return;
      }
      const scale = polishCam.distance / Math.max(0.25, cam3d.distance);
      const pxPerUnit = canvasRect.height / (2 * Math.max(0.25, cam3d.distance) * Math.tan((35 * Math.PI) / 360));
      const tx = -(cam3d.targetX - polishCam.targetX) * pxPerUnit;
      const ty = (cam3d.targetY - polishCam.targetY) * pxPerUnit;
      aiOverlay.style.transform = `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${scale.toFixed(4)})`;
    } else {
      const scale = camera.zoom / Math.max(0.1, polishCam.zoom);
      const tx = (camera.panX - polishCam.panX * scale) * canvasRect.width;
      const ty = -(camera.panY - polishCam.panY * scale) * canvasRect.height;
      aiOverlay.style.transform = `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${scale.toFixed(4)})`;
    }
  };

  const syncOverlay = () => {
    if (!aiOverlay || !lastPolish) return;
    const url = typeLock ? lastPolish.residualUrl : lastPolish.polishedUrl;
    if (aiOverlay.getAttribute("src") !== url) aiOverlay.setAttribute("src", url);
    const mix = Number(aiMixInput?.value ?? 100) / 100;
    aiOverlay.style.opacity = String(Math.max(0, Math.min(1, mix)));
    aiOverlay.classList.remove("hidden");
    aiControls?.classList.remove("hidden");
    aiTypeLockBtn?.classList.toggle("active", typeLock);
    syncPolishTransform();
    showBadge("✦ AI Polish · Zoom pinned · Edit for live 3D", { exitBtn: true });
  };

  // Auto-dismiss on edits (NOT on scroll/zoom pills/pan so the user can inspect zoomed in).
  canvas.addEventListener("pointerdown", (e) => {
    if (spaceHeld || e.button !== 0) return;
    dismissPolishPreview();
  });
  const editEvents = [
    [document.getElementById("navGizmo"), "pointerdown"],
    [document.getElementById("navFrontBtn"), "click"],
    [document.getElementById("navAngleBtn"), "click"],
    [document.getElementById("navProjBtn"), "click"],
    [document.getElementById("gimbalRing"), "pointerdown"],
    [document.getElementById("viewPill"), "click"],
    [document.getElementById("aspectRow"), "click"],
    [document.getElementById("backdropRow"), "click"],
    [document.getElementById("lightMoodRow"), "click"],
    [document.getElementById("weatheringRow"), "click"],
    [document.getElementById("stockToggle"), "click"],
    [document.getElementById("seamRow"), "click"],
    [document.getElementById("layerList"), "click"],
    [document.getElementById("randomiseBtn"), "click"],
    [document.getElementById("presetRipBtn"), "click"],
    [document.getElementById("clearRipBtn"), "click"],
    [document.getElementById("topUndoBtn"), "click"],
    [document.getElementById("topRedoBtn"), "click"],
  ];
  for (const [el, evt] of editEvents) {
    el?.addEventListener(evt, dismissPolishPreview);
  }
  document.querySelectorAll('input[type="range"]').forEach((inp) => {
    if (inp.id !== "aiPolishMix") inp.addEventListener("input", dismissPolishPreview);
  });

  function formatAiError(data, status) {
    const errText = data?.error || `HTTP ${status}`;
    const hintText = data?.hint ? ` — ${data.hint}` : "";
    return `${errText}${hintText}`;
  }

  let weatherPassCount = 0;

  aiWeatherBtn?.addEventListener("click", async () => {
    if (aiAbortController) {
      aiAbortController.abort();
    }
    if (aiStatusInfo && aiStatusInfo.available === false) {
      const msg = aiStatusInfo.reason || "AI service is unavailable";
      setStatus(msg);
      ui.toast(msg, { type: "warn" });
      return;
    }

    aiAbortController = new AbortController();
    const controller = aiAbortController;
    aiWeatherBtn.disabled = true;
    aiWeatherBtn.classList.add("is-loading");
    aiWeatherBtn.textContent = "Planning…";
    setStatus("Reading poster layout & planning weathering…");
    showBadge("AI Weather reading poster layout…", { busy: true });

    try {
      weatherPassCount += 1;
      renderFrame();
      const imageDataUrl = canvas.toDataURL("image/jpeg", 0.85);
      const resp = await fetch("/api/ai-weather", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          imageDataUrl,
          stock: state.stock,
          layerCount: state.layers.length,
          variation: weatherPassCount,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const msg = formatAiError(data, resp.status);
        throw new Error(msg);
      }
      if (controller.signal.aborted) {
        const abortErr = new Error("Aborted");
        abortErr.name = "AbortError";
        throw abortErr;
      }

      const beforeSnap = captureSnapshot();
      cache.beginStroke();

      const layerLen = Array.isArray(state.layers) ? state.layers.length : 0;
      const topSlot = layerLen > 0 ? (state.layers[layerLen - 1]?.slot ?? 0) : 0;
      const secondSlot = layerLen > 1 ? (state.layers[layerLen - 2]?.slot ?? topSlot) : topSlot;

      for (const tear of Array.isArray(data.tears) ? data.tears : []) {
        const pts = Array.isArray(tear.points) ? tear.points : [];
        if (pts.length < 2) continue;
        const depth = Math.max(
          0,
          Math.min(
            Math.max(0, layerLen - 1),
            Number.isFinite(Number(tear.depth))
              ? Math.floor(Number(tear.depth))
              : tear.layer === "second"
                ? 1
                : 0,
          ),
        );
        const slot = state.layers[layerLen - 1 - depth]?.slot ?? topSlot;
        const brushMm = Number(tear.brushMm) || 28;
        for (let i = 0; i < pts.length - 1; i++) {
          const [u0, v0] = pts[i];
          const [u1, v1] = pts[i + 1];
          const midU = (u0 + u1) * 0.5 + (Math.random() - 0.5) * 0.014;
          const midV = (v0 + v1) * 0.5 + (Math.random() - 0.5) * 0.014;
          cache.paintTearStroke(u0, v0, midU, midV, brushMm, false, slot, 0.45, 0.55);
          cache.paintTearStroke(midU, midV, u1, v1, brushMm, false, slot, 0.45, 0.55);
        }
      }

      for (const blister of Array.isArray(data.blisters) ? data.blisters : []) {
        const pts = Array.isArray(blister.points) ? blister.points : [];
        if (pts.length < 2) continue;
        const brushMm = Number(blister.brushMm) || 36;
        const intensity = Number(blister.intensity) || 0.30;
        for (let i = 0; i < pts.length - 1; i++) {
          const [u0, v0] = pts[i];
          const [u1, v1] = pts[i + 1];
          cache.paintBlisterStroke(u0, v0, u1, v1, brushMm, false, intensity, state.seed, true);
        }
      }

      for (const crease of Array.isArray(data.creases) ? data.creases : []) {
        cache.paintCreaseLine(
          Number(crease.x0) || 0.2,
          Number(crease.y0) || 0.2,
          Number(crease.x1) || 0.8,
          Number(crease.y1) || 0.8,
          Number(crease.sharpness) || 0.65,
        );
      }

      for (const paste of Array.isArray(data.paste) ? data.paste : []) {
        const pts = Array.isArray(paste.points) ? paste.points : [];
        if (pts.length < 2) continue;
        const brushMm = Number(paste.brushMm) || 44;
        const load = Number(paste.load) || 0.62;
        for (let i = 0; i < pts.length - 1; i++) {
          const [u0, v0] = pts[i];
          const [u1, v1] = pts[i + 1];
          cache.paintPasteStroke(u0, v0, u1, v1, brushMm, load);
        }
      }

      pushUndoSnapshot(beforeSnap);
      dismissPolishPreview();
      materialDirty = true;
      requestRender();

      const rationale = data.rationale || "AI weathering applied";
      setStatus(rationale);
      showBadge(`✦ ${rationale}`, { autoHideMs: 4200 });
      ui.toast(rationale, { type: "success" });
    } catch (err) {
      if (err?.name === "AbortError") {
        setStatus("Cancelled");
        hideBadge();
        ui.toast("AI Weather cancelled", { type: "info" });
      } else {
        const msg = err?.message || "AI Weather failed";
        setStatus(msg);
        hideBadge();
        ui.toast(msg, { type: "error" });
      }
    } finally {
      if (aiAbortController === controller) {
        aiAbortController = null;
      }
      aiWeatherBtn.disabled = false;
      aiWeatherBtn.classList.remove("is-loading");
      aiWeatherBtn.textContent = "✦ AI Weather";
    }
  });

  aiPolishBtn?.addEventListener("click", async () => {
    if (aiAbortController) {
      aiAbortController.abort();
    }
    if (aiStatusInfo && aiStatusInfo.available === false) {
      const msg = aiStatusInfo.reason || "AI service is unavailable";
      setStatus(msg);
      ui.toast(msg, { type: "warn" });
      return;
    }

    aiAbortController = new AbortController();
    const controller = aiAbortController;
    aiPolishBtn.disabled = true;
    aiPolishBtn.classList.add("is-loading");
    aiPolishBtn.textContent = "Polishing…";
    setStatus(`Polishing with ${aiEngineLabel}…`);
    showBadge(`Polishing frame with ${aiEngineLabel}…`, { busy: true });

    try {
      renderFrame();
      polishCam = {
        is3D: is3DView(),
        distance: cam3d.distance,
        targetX: cam3d.targetX,
        targetY: cam3d.targetY,
        yaw: cam3d.yaw,
        pitch: cam3d.pitch,
        zoom: camera.zoom,
        panX: camera.panX,
        panY: camera.panY,
      };
      const imageDataUrl = canvas.toDataURL("image/jpeg", 0.92);
      const resp = await fetch("/api/ai-polish", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({ imageDataUrl }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const msg = formatAiError(data, resp.status);
        throw new Error(msg);
      }
      if (controller.signal.aborted) {
        const abortErr = new Error("Aborted");
        abortErr.name = "AbortError";
        throw abortErr;
      }

      lastPolish = { polishedUrl: data.polishedUrl, residualUrl: data.residualUrl };
      syncOverlay();
      setStatus(`Polish ready (${typeLock ? "Type Lock ON" : "Full AI"}).`);
    } catch (err) {
      if (err?.name === "AbortError") {
        setStatus("Cancelled");
        hideBadge();
        ui.toast("AI Polish cancelled", { type: "info" });
      } else {
        const msg = err?.message || "AI Polish failed";
        setStatus(msg);
        hideBadge();
        ui.toast(msg, { type: "error" });
      }
    } finally {
      if (aiAbortController === controller) {
        aiAbortController = null;
      }
      aiPolishBtn.disabled = false;
      aiPolishBtn.classList.remove("is-loading");
      aiPolishBtn.textContent = "✦ AI Polish";
    }
  });

  aiMixInput?.addEventListener("input", () => {
    if (aiMixVal) aiMixVal.textContent = `${Math.round(Number(aiMixInput.value))} %`;
    if (aiOverlay && lastPolish) {
      if (aiOverlay.classList.contains("hidden")) syncOverlay();
      else aiOverlay.style.opacity = String(Number(aiMixInput.value) / 100);
    }
  });

  aiTypeLockBtn?.addEventListener("click", () => {
    typeLock = !typeLock;
    syncOverlay();
    setStatus(typeLock ? "Type Lock ON (frequency-split residual)." : "Type Lock OFF (full AI polish).");
  });

  const clearAllPolish = () => {
    dismissPolishPreview();
    aiControls?.classList.add("hidden");
    setStatus("");
  };
  aiClearBtn?.addEventListener("click", clearAllPolish);
  stageExitBtn?.addEventListener("click", dismissPolishPreview);
}

function wireLightMood() {
  state.lightMood = Number(state.lightMood) || 0;
  const moodRow = document.getElementById("lightMoodRow");
  moodRow?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-mood]");
    if (!btn) return;
    const nextMood = Number(btn.dataset.mood) || 0;
    if (nextMood === state.lightMood) return;
    const beforeSnap = captureSnapshot();
    state.lightMood = nextMood;
    moodRow.querySelectorAll("button[data-mood]").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    pushUndoSnapshot(beforeSnap);
    materialDirty = true;
    requestRender();
  });
}

function wireInspectorTabs() {
  const tabsWrap = document.getElementById("inspectorTabs");
  const railEl = document.getElementById("rail");
  const toggleBtn = document.getElementById("mobileRailToggleBtn");
  tabsWrap?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-tab]");
    if (!btn) return;
    const target = btn.dataset.tab;
    tabsWrap.querySelectorAll("button[data-tab]").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    railEl?.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.dataset.tabPanel === target);
    });
  });

  // Allow desktop collapse of the floating Inspector card for 98% pure canvas.
  toggleBtn?.addEventListener("click", () => {
    if (window.innerWidth > 860 && railEl) {
      const collapsed = railEl.classList.toggle("is-collapsed");
      toggleBtn.setAttribute("aria-expanded", String(!collapsed));
    }
  });

  // Sync data-tool attribute so the Tool Dock hides Brush Size when Move is active.
  document.getElementById("toolRow")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-tool]");
    if (btn) document.body.dataset.tool = btn.dataset.tool;
  });

  // Editable numeric Scale input synced bidirectionally with #layerScale slider.
  const scaleSlider = document.getElementById("layerScale");
  const scaleNum = document.getElementById("layerScaleInput");
  if (scaleSlider && scaleNum) {
    const syncNumFromSlider = () => {
      if (document.activeElement !== scaleNum) scaleNum.value = String(Math.round(Number(scaleSlider.value)));
    };
    syncNumFromSlider();
    scaleSlider.addEventListener("input", syncNumFromSlider);
    scaleSlider.addEventListener("change", syncNumFromSlider);
    const commitScaleNum = () => {
      const active = getActiveLayer();
      const raw = Number(scaleNum.value);
      const clamped = Number.isFinite(raw) ? Math.min(150, Math.max(30, Math.round(raw))) : Math.round(Number(scaleSlider.value));
      scaleNum.value = String(clamped);
      if (Number(scaleSlider.value) === clamped) return;
      const beforeSnap = captureSnapshot();
      scaleSlider.value = String(clamped);
      if (active) {
        if (!active.transform) active.transform = { x: 0, y: 0, scale: 1.0, rot: 0.0 };
        active.transform.scale = clamped / 100;
      }
      pushUndoSnapshot(beforeSnap);
      materialDirty = true;
      requestRender();
    };
    scaleNum.addEventListener("change", commitScaleNum);
    scaleNum.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        commitScaleNum();
        scaleNum.blur();
      } else if (e.key === "Escape") {
        scaleNum.value = String(Math.round(Number(scaleSlider.value)));
        scaleNum.blur();
      }
    });
  }
}

wireAIStudio();
wireLightMood();
wireInspectorTabs();
requestRender();
