/**
 * GPU-resident WebGL2 FBO material state engine with replayable operation log
 * and instant undo/redo. Replaces CPU 2D-canvas + getImageData uploads.
 *
 * Textures bound to sticky units:
 *   tearTex   (TEXTURE4, TEXTURE_2D_ARRAY RG8, 5 slices) : R = tear mask (0..1), G = bevel/grain (0.15..1.0, default 0.55)
 *   pasteTex  (TEXTURE5, RGBA8) : R = thickness, G = cos(angle)*0.5+0.5, B = sin(angle)*0.5+0.5
 *   creaseTex (TEXTURE6, RG8)   : R = curvature, G = signed side (0.5 neutral)
 *   tideTex   (TEXTURE7, RG8)   : R = moisture, G = capillary rim
 */
import { DOC_HEIGHT_MM, DOC_WIDTH_MM } from "./state.js";

const MAX_SLOTS = 5;

const STAMP_VERT = `#version 300 es
precision highp float;
precision highp int;
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const STAMP_FRAG = `#version 300 es
precision highp float;
precision highp int;

in vec2 v_uv;
out vec4 fragColor;

uniform int u_mode;      // 0=tear/heal, 1=paste, 2=crease, 3=tide
uniform vec2 u_p0;       // segment start in doc UV (0..1, v=0 top)
uniform vec2 u_p1;       // segment end in doc UV
uniform vec2 u_p2;       // optional curve midpoint for smooth two-segment veins
uniform float u_radius;  // radius in doc UV units
uniform float u_value;   // erase flag / paste alpha / crease sharpness / tide intensity
uniform vec2 u_dir;      // paste stroke cos/sin encoded [0..1], tear velBevel in x, blister seed/taper

float segDist(vec2 p, vec2 a, vec2 b, out float sideSign) {
  vec2 ab = b - a;
  float len2 = dot(ab, ab);
  float t = len2 > 1e-8 ? clamp(dot(p - a, ab) / len2, 0.0, 1.0) : 0.0;
  vec2 proj = a + ab * t;
  vec2 diff = p - proj;
  sideSign = len2 > 1e-8 ? sign(ab.x * diff.y - ab.y * diff.x) : 1.0;
  return length(diff);
}

void main() {
  vec2 p = v_uv;
  float side = 1.0;
  float d = segDist(p, u_p0, u_p1, side);

  if (u_mode == 0) {
    float r = max(u_radius, 0.004);
    float feather = clamp(0.022 + r * 0.72, 0.028, 0.068);
    float t = clamp(0.5 + (r - d) / (2.0 * feather), 0.0, 1.0);
    float a = t * t * (3.0 - 2.0 * t);
    if (u_value > 0.75) {
      // Heal: monotonic subtraction pulls torn edge cleanly back to 0.0.
      float healAmt = 1.0 - smoothstep(r * 0.55, r + feather * 0.65, d);
      if (healAmt <= 0.002) discard;
      fragColor = vec4(healAmt, 0.0, 0.0, 0.0);
    } else if (u_value > 0.2) {
      // Attribute pass: soft-blend G bevel & grain without hard disc stamps.
      if (a <= 0.08) discard;
      fragColor = vec4(0.0, u_dir.x, 0.0, 0.0);
    } else {
      // Tear: physical-width SDF ramp preserved via gl.MAX on R.
      if (a <= 0.002) discard;
      fragColor = vec4(a, 0.0, 0.0, 0.0);
    }
    return;
  }

  if (u_mode == 1) {
    float r = max(u_radius, 0.002);
    float a = (1.0 - smoothstep(0.0, r, d)) * u_value;
    if (a <= 0.002) discard;
    fragColor = vec4(1.0, u_dir.x, u_dir.y, a);
    return;
  }

  if (u_mode == 2) {
    float r = max(u_radius, 0.003);
    float a = 1.0 - smoothstep(r * 0.2, r * 1.4, d);
    if (a <= 0.002) discard;
    if (u_value < 0.0) {
      // Heal: blend creaseTex back toward neutral (0.0 curvature, 0.5 side).
      fragColor = vec4(0.0, 0.5, 0.0, a * 0.92);
      return;
    }
    float signedSide = clamp(0.5 + side * 0.34, 0.0, 1.0);
    fragColor = vec4(0.85, signedSide, 0.0, a * clamp(0.52 + u_value * 0.42, 0.3, 0.95));
    return;
  }

  if (u_mode == 3) {
    float r = max(u_radius, 0.01);
    float dist = length(p - u_p0);
    float t = dist / r;
    if (t > 1.0) discard;
    float interior = (1.0 - smoothstep(0.0, 0.85, t)) * 0.65 * u_value;
    float rim = smoothstep(0.72, 0.88, t) * (1.0 - smoothstep(0.90, 1.0, t)) * 0.92 * u_value;
    fragColor = vec4(interior, rim, 0.0, max(interior, rim));
    return;
  }

  if (u_mode == 4) {
    // Organic taut blister / air-pocket or curved tapering air-vein (u_dir = seed, taper).
    float r = max(u_radius, 0.006);
    float s = u_dir.x * 37.3;
    if (u_value < 0.0) {
      // Heal: deterministic subtraction zeroes R (dome), G (pinch), and B (grit).
      float eraseA = 1.0 - smoothstep(r * 0.55, r * 1.25, d);
      if (eraseA <= 0.002) discard;
      fragColor = vec4(eraseA, eraseA, eraseA, 0.0);
      return;
    }

    float dCurve = d;
    float segT = 0.5;
    vec2 mid = 0.5 * (u_p0 + u_p1);
    vec2 ab = u_p1 - u_p0;
    float len2 = dot(ab, ab);
    if (length(u_p2 - mid) > 1e-5) {
      // Evaluate smooth quadratic Bezier passing through u_p2 at t=0.5 (zero segment seams).
      vec2 ctrl = 2.0 * u_p2 - mid;
      vec2 prev = u_p0;
      dCurve = 1e9;
      for (int i = 1; i <= 8; i++) {
        float ft = float(i) * 0.125;
        float omt = 1.0 - ft;
        vec2 cur = omt * omt * u_p0 + 2.0 * omt * ft * ctrl + ft * ft * u_p1;
        vec2 sab = cur - prev;
        float sl2 = dot(sab, sab);
        float lt = sl2 > 1e-8 ? clamp(dot(p - prev, sab) / sl2, 0.0, 1.0) : 0.0;
        float sd = length(p - (prev + sab * lt));
        if (sd < dCurve) {
          dCurve = sd;
          segT = (float(i - 1) + lt) * 0.125;
        }
        prev = cur;
      }
    } else if (len2 > 1e-8) {
      segT = clamp(dot(p - u_p0, ab) / len2, 0.0, 1.0);
    }

    float endScale = clamp(u_dir.y * 2.0, 0.30, 1.70);
    float tSmooth = segT * segT * (3.0 - 2.0 * segT);
    float localR = r * mix(1.0, endScale, tSmooth);
    float localVal = u_value * mix(1.0, 0.55 + 0.45 * endScale, tSmooth);

    float w1 = sin(p.x * 8.0 + p.y * 5.0 + s) * 0.07;
    float w2 = cos(p.y * 7.0 - p.x * 6.0 + s * 1.4) * 0.05;
    float warpedD = dCurve * (1.0 + w1 + w2);
    if (warpedD >= localR) discard;
    float normD = clamp(warpedD / localR, 0.0, 1.0);

    // Smooth C2 bell stretched-paper dome (zero crest plateau, zero skirt ringing).
    float u = clamp(1.0 - normD * normD, 0.0, 1.0);
    float h = (u * u) * (0.65 + 0.35 * u) * localVal;

    // Gentle broken perimeter tension ripple inside the skirt (no sharp pockmarks/dimples).
    float rim = smoothstep(0.46, 0.76, normD) * (1.0 - smoothstep(0.80, 1.0, normD));
    float breakN = smoothstep(0.25, 0.85, 0.5 + 0.5 * sin(p.x * 14.0 - p.y * 11.0 + s) * cos(p.y * 10.0 + p.x * 9.0));
    float pinch = rim * breakN * localVal * 0.22;
    if (h <= 0.002 && pinch <= 0.002) discard;
    fragColor = vec4(h, pinch, 0.0, 1.0);
    return;
  }

  if (u_mode == 5) {
    // Smooth micro paste-lump / grit bump in B channel (reads as paste lump, never pinhole dimples).
    float r = max(u_radius, 0.003);
    if (d >= r) discard;
    float normD = clamp(d / r, 0.0, 1.0);
    float u = clamp(1.0 - normD * normD, 0.0, 1.0);
    float bump = (u * u) * (0.65 + 0.35 * u) * u_value;
    if (bump <= 0.002) discard;
    fragColor = vec4(0.0, 0.0, bump, 1.0);
    return;
  }
}
`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(s) || "GPU state shader compile error");
  }
  return s;
}

function makeMaskFbo(gl, size, unit, isRG) {
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  if (isRG) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, size, size, 0, gl.RG, gl.UNSIGNED_BYTE, null);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  }

  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { tex, fbo, unit };
}

function makeTearArrayFbo(gl, size, layers = MAX_SLOTS, unit = 4) {
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RG8, size, size, layers, 0, gl.RG, gl.UNSIGNED_BYTE, null);

  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { tex, fbo, unit, layers };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function clampSlot(slot) {
  const n = Math.floor(Number(slot));
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(MAX_SLOTS - 1, n));
}

function cloneSnapshotValue(val) {
  if (val === null || typeof val !== "object") return val;
  if (ArrayBuffer.isView(val)) {
    return val instanceof DataView
      ? new DataView(val.buffer.slice(val.byteOffset, val.byteOffset + val.byteLength))
      : new val.constructor(val);
  }
  if (Array.isArray(val)) return val.map(cloneSnapshotValue);
  if (val instanceof Set) return new Set(Array.from(val, cloneSnapshotValue));
  if (val instanceof Map) {
    return new Map(Array.from(val.entries(), ([k, v]) => [cloneSnapshotValue(k), cloneSnapshotValue(v)]));
  }
  const out = {};
  for (const [k, v] of Object.entries(val)) {
    out[k] = cloneSnapshotValue(v);
  }
  return out;
}

function mulberry32(seed) {
  let a = Number(seed) >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function createGpuSheetState(gl, size = 1024) {
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, STAMP_VERT));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, STAMP_FRAG));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog) || "GPU state shader link error");
  }

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const aPos = gl.getAttribLocation(prog, "a_pos");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  const U = {
    mode: gl.getUniformLocation(prog, "u_mode"),
    p0: gl.getUniformLocation(prog, "u_p0"),
    p1: gl.getUniformLocation(prog, "u_p1"),
    p2: gl.getUniformLocation(prog, "u_p2"),
    radius: gl.getUniformLocation(prog, "u_radius"),
    value: gl.getUniformLocation(prog, "u_value"),
    dir: gl.getUniformLocation(prog, "u_dir"),
  };

  const tearArray = makeTearArrayFbo(gl, size, MAX_SLOTS, 4);
  const paste = makeMaskFbo(gl, size, 5, false);
  const crease = makeMaskFbo(gl, size, 6, true);
  const tide = makeMaskFbo(gl, size, 7, true);
  const blister = makeMaskFbo(gl, size, 11, false);
  gl.activeTexture(gl.TEXTURE0);

  let baseState = null;
  let presetConfig = null;
  let blisterPresetConfig = null;
  let skipPresetSlots = new Set();
  let strokes = [];
  let redoStack = [];
  let currentStroke = null;

  function beginStroke() {
    currentStroke = [];
    strokes.push(currentStroke);
    redoStack = [];
  }

  function recordOp(op) {
    if (!currentStroke) {
      currentStroke = [];
      strokes.push(currentStroke);
      redoStack = [];
    }
    currentStroke.push(op);
  }

  function clearFbo(entry, r, g, b, a) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, entry.fbo);
    gl.viewport(0, 0, size, size);
    gl.colorMask(true, true, true, true);
    gl.clearColor(r, g, b, a);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  function clearTearSlice(slot) {
    const s = clampSlot(slot);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tearArray.fbo);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tearArray.tex, 0, s);
    gl.viewport(0, 0, size, size);
    gl.colorMask(true, true, true, true);
    gl.clearColor(0, 0.55, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  function clearAllTearSlices() {
    gl.bindFramebuffer(gl.FRAMEBUFFER, tearArray.fbo);
    gl.viewport(0, 0, size, size);
    gl.colorMask(true, true, true, true);
    gl.clearColor(0, 0.55, 0, 0);
    for (let s = 0; s < MAX_SLOTS; s++) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tearArray.tex, 0, s);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  function runStamp(entry, cfg) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, entry.fbo);
    if (cfg.layer !== undefined) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, entry.tex, 0, cfg.layer);
    }
    gl.viewport(0, 0, size, size);
    gl.useProgram(prog);
    gl.bindVertexArray(vao);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendEquation(cfg.blendEq ?? gl.FUNC_ADD);
    if (cfg.blendAlpha !== undefined) gl.blendColor(0, 0, 0, cfg.blendAlpha);
    gl.blendFunc(cfg.srcBlend ?? gl.SRC_ALPHA, cfg.dstBlend ?? gl.ONE_MINUS_SRC_ALPHA);
    if (cfg.mask) gl.colorMask(cfg.mask[0], cfg.mask[1], cfg.mask[2], cfg.mask[3]);
    else gl.colorMask(true, true, true, true);

    const u1 = cfg.u1 ?? cfg.u0;
    const v1 = cfg.v1 ?? cfg.v0;
    gl.uniform1i(U.mode, cfg.mode);
    gl.uniform2f(U.p0, cfg.u0, cfg.v0);
    gl.uniform2f(U.p1, u1, v1);
    gl.uniform2f(U.p2, cfg.u2 ?? (cfg.u0 + u1) * 0.5, cfg.v2 ?? (cfg.v0 + v1) * 0.5);
    gl.uniform1f(U.radius, cfg.radius ?? 0.03);
    gl.uniform1f(U.value, cfg.value ?? 0.5);
    gl.uniform2f(U.dir, cfg.dirX ?? 0.5, cfg.dirY ?? 0.5);

    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.colorMask(true, true, true, true);
    gl.blendEquation(gl.FUNC_ADD);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.activeTexture(gl.TEXTURE0);
  }

  function execBlister(
    u0,
    v0,
    u1,
    v1,
    brushMm = 32,
    erase = false,
    intensity = 0.85,
    seed = 0,
    additive = false,
    taper = 1.0,
    u2 = undefined,
    v2 = undefined,
  ) {
    const radius = Math.max(0.008, (brushMm / DOC_WIDTH_MM) * 0.55);
    const seedNorm = ((Number(seed) >>> 0) % 1000) / 1000;
    runStamp(blister, {
      mode: 4,
      u0,
      v0,
      u1,
      v1,
      u2,
      v2,
      radius,
      value: erase ? -1.0 : clamp(intensity, 0.02, 1.0),
      dirX: seedNorm,
      dirY: clamp(taper * 0.5, 0.15, 0.85),
      blendEq: erase ? gl.FUNC_REVERSE_SUBTRACT : (additive ? gl.FUNC_ADD : gl.MAX),
      srcBlend: gl.ONE,
      dstBlend: gl.ONE,
    });
  }

  function execGrit(u, v, radiusMm = 2.4, intensity = 0.8) {
    const radius = Math.max(0.003, (radiusMm / DOC_WIDTH_MM) * 0.55);
    runStamp(blister, {
      mode: 5,
      u0: u,
      v0: v,
      u1: u,
      v1: v,
      radius,
      value: clamp(intensity, 0.1, 1.0),
      blendEq: gl.MAX,
      srcBlend: gl.ONE,
      dstBlend: gl.ONE,
    });
  }

  function execWeatheringBlisters(cfg) {
    if (!cfg) return;
    const level = cfg.level || "settled";
    const rng = mulberry32(cfg.seed === undefined || cfg.seed === null ? 0x51a7e3 : cfg.seed);

    if (level === "fresh") {
      const u0 = 0.22 + rng() * 0.56;
      const v0 = 0.22 + rng() * 0.56;
      const u1 = clamp(u0 + (rng() - 0.5) * 0.07, 0.14, 0.86);
      const v1 = clamp(v0 + (rng() - 0.5) * 0.08, 0.14, 0.86);
      execBlister(u0, v0, u1, v1, 46 + rng() * 18, false, 0.38, Math.floor(rng() * 997), false, 0.84);
      return;
    }

    const heroCount = level === "dirty" ? 4 : level === "blistered" ? 3 : 2;
    const veinCount = level === "dirty" ? 3 : level === "blistered" ? 2 : 1;
    const gritClusters = level === "dirty" ? 2 : level === "blistered" ? 2 : 1;
    const baseInt = level === "dirty" ? 0.92 : level === "blistered" ? 0.84 : 0.64;

    // 1. Sparse asymmetric hero air pockets clustered in 1-2 brush-miss zones (generous 46..84 mm radii).
    const z1 = [0.22 + rng() * 0.52, 0.22 + rng() * 0.52];
    const z2 = [
      clamp(1.0 - z1[0] + (rng() - 0.5) * 0.16, 0.18, 0.82),
      clamp(1.0 - z1[1] + (rng() - 0.5) * 0.16, 0.18, 0.82),
    ];
    const ang1 = rng() * Math.PI * 2;
    const ang2 = rng() * Math.PI * 2;
    for (let i = 0; i < heroCount; i++) {
      const inZone2 = i % 2 === 1;
      const z = inZone2 ? z2 : z1;
      const ang = (inZone2 ? ang2 : ang1) + (i >= 2 ? Math.PI : 0) + (rng() - 0.5) * 0.6;
      const offset = heroCount > 2 ? 0.08 + rng() * 0.07 : 0.03 + rng() * 0.05;
      const u0 = clamp(z[0] + Math.cos(ang) * offset, 0.13, 0.87);
      const v0 = clamp(z[1] + Math.sin(ang) * offset, 0.13, 0.87);
      const u1 = clamp(u0 + (rng() - 0.5) * 0.09, 0.13, 0.87);
      const v1 = clamp(v0 + (rng() - 0.5) * 0.11, 0.13, 0.87);
      const heroMm = 46 + rng() * 38;
      const heroTaper = 0.82 + rng() * 0.18;
      execBlister(u0, v0, u1, v1, heroMm, false, baseInt * (0.76 + rng() * 0.22), Math.floor(rng() * 997), false, heroTaper);
    }

    // 2. Smooth, continuous, gently tapering single/two-segment diagonal air veins (22..44 mm).
    for (let v = 0; v < veinCount; v++) {
      const u0 = 0.16 + rng() * 0.68;
      const v0 = 0.16 + rng() * 0.68;
      const xDir = u0 > 0.65 ? -1 : u0 < 0.35 ? 1 : (rng() > 0.5 ? 1 : -1);
      const yDir = v0 > 0.65 ? -1 : v0 < 0.35 ? 1 : (rng() > 0.5 ? 1 : -1);
      const diagAngle = Math.atan2(yDir * (0.45 + rng() * 0.65), xDir * (0.55 + rng() * 0.65));
      const span = 0.16 + rng() * 0.16;
      const u1 = clamp(u0 + Math.cos(diagAngle) * span, 0.12, 0.88);
      const v1 = clamp(v0 + Math.sin(diagAngle) * span, 0.12, 0.88);

      const du = u1 - u0;
      const dv = v1 - v0;
      const len = Math.hypot(du, dv) || 1.0;
      const nx = -dv / len;
      const ny = du / len;
      const twoSegCurve = rng() > 0.30;
      const bow = twoSegCurve ? (rng() > 0.5 ? 1 : -1) * (0.018 + rng() * 0.026) : (rng() - 0.5) * 0.010;
      const u2 = clamp((u0 + u1) * 0.5 + nx * bow, 0.12, 0.88);
      const v2 = clamp((v0 + v1) * 0.5 + ny * bow, 0.12, 0.88);

      const headMm = 26 + rng() * 18;
      const veinTaper = clamp(0.62 + rng() * 0.22, 22 / headMm, 0.90);
      const veinInt = baseInt * (0.58 + rng() * 0.18);
      const seedV = Math.floor(rng() * 997);
      execBlister(u0, v0, u1, v1, headMm, false, veinInt, seedV, false, veinTaper, u2, v2);
    }

    // 3. Localized clusters of subtle paste lumps / grit bumps (3.0..5.5 mm, 0.35..0.60).
    for (let c = 0; c < gritClusters; c++) {
      const cu = 0.16 + rng() * 0.68;
      const cv = 0.16 + rng() * 0.68;
      const nGrit = 5 + Math.floor(rng() * 7);
      for (let g = 0; g < nGrit; g++) {
        execGrit(
          clamp(cu + (rng() - 0.5) * 0.14, 0.05, 0.95),
          clamp(cv + (rng() - 0.5) * 0.14, 0.05, 0.95),
          3.0 + rng() * 2.5,
          0.35 + rng() * 0.25,
        );
      }
    }
  }

  function execTear(u0, v0, u1, v1, brushMm, erase, slot, velocity = 0.45, crossGrain = 0.55) {
    const s = clampSlot(slot);
    const radius = Math.max(0.012, (brushMm / DOC_WIDTH_MM) * 0.55);
    const velBevel = clamp((1.0 - velocity) * 0.65 + crossGrain * 0.45, 0.15, 1.0);

    runStamp(tearArray, {
      layer: s,
      mode: 0,
      u0,
      v0,
      u1,
      v1,
      radius,
      value: erase ? 1.0 : 0.0,
      dirX: velBevel,
      dirY: velBevel,
      mask: [true, false, false, false],
      blendEq: erase ? gl.FUNC_REVERSE_SUBTRACT : gl.MAX,
      srcBlend: gl.ONE,
      dstBlend: gl.ONE,
    });

    if (!erase) {
      // Soft-blend G bevel/grain channel for this slice.
      runStamp(tearArray, {
        layer: s,
        mode: 0,
        u0,
        v0,
        u1,
        v1,
        radius,
        value: 0.4,
        dirX: velBevel,
        dirY: velBevel,
        mask: [false, true, false, false],
        blendEq: gl.FUNC_ADD,
        srcBlend: gl.CONSTANT_ALPHA,
        dstBlend: gl.ONE_MINUS_CONSTANT_ALPHA,
        blendAlpha: 0.30,
      });
    } else {
      // Heal also erases painted creases and flattens blisters back to neutral.
      runStamp(crease, {
        mode: 2,
        u0,
        v0,
        u1,
        v1,
        radius,
        value: -1.0,
      });
      execBlister(u0, v0, u1, v1, brushMm * 1.45, true, 1.0, 0);
    }
  }

  function execPaste(u0, v0, u1, v1, brushMm, load) {
    const dx = u1 - u0;
    const dy = v1 - v0;
    const len = Math.hypot(dx, dy);
    const angle = len > 0.0005 ? Math.atan2(dy, dx) : 0;
    const gx = clamp(Math.cos(angle) * 0.5 + 0.5, 0, 1);
    const gy = clamp(Math.sin(angle) * 0.5 + 0.5, 0, 1);
    const radius = Math.max(0.012, (brushMm / DOC_WIDTH_MM) * 0.55);
    const alpha = clamp(load * 0.44, 0.04, 0.72);
    runStamp(paste, { mode: 1, u0, v0, u1, v1, radius, value: alpha, dirX: gx, dirY: gy });

    // Downward gravity starch drips + teardrop tip beads on heavy paste loads.
    if (load > 0.38) {
      const dripCount = load > 0.72 ? 2 : 1;
      for (let d = 0; d < dripCount; d++) {
        const seed = Math.sin(u1 * 137.3 + v1 * 293.1 + d * 71.7) * 43758.5453;
        const frac = seed - Math.floor(seed);
        const sx = u0 + dx * (0.25 + 0.55 * frac);
        const sy = v0 + dy * (0.25 + 0.55 * frac);
        const dripLen = 0.02 + frac * 0.036;
        const ex = sx + (frac - 0.5) * 0.003;
        const ey = sy + dripLen;
        runStamp(paste, {
          mode: 1,
          u0: sx,
          v0: sy,
          u1: ex,
          v1: ey,
          radius: 0.0024 + (1 - frac) * 0.0014,
          value: clamp(alpha * 0.85, 0.14, 0.65),
          dirX: 0.5,
          dirY: 1.0,
        });
        runStamp(paste, {
          mode: 1,
          u0: ex,
          v0: ey,
          u1: ex,
          v1: ey,
          radius: 0.0042,
          value: clamp(alpha * 1.15, 0.2, 0.78),
          dirX: 0.5,
          dirY: 1.0,
        });
      }
    }
  }

  function execCrease(u0, v0, u1, v1, sharpness) {
    const radius = Math.max(0.004, (1.8 - clamp(sharpness, 0, 1) * 1.0) * 0.006);
    runStamp(crease, { mode: 2, u0, v0, u1, v1, radius, value: sharpness });
  }

  function execTide(u, v, radiusMm, intensity) {
    const radius = Math.max(0.015, ((radiusMm / DOC_WIDTH_MM) + (radiusMm / DOC_HEIGHT_MM)) * 0.5);
    runStamp(tide, {
      mode: 3,
      u0: u,
      v0: v,
      radius,
      value: intensity,
      srcBlend: gl.ONE,
      dstBlend: gl.ONE,
    });
  }

  function stampTearChain(slot, pts, brushMm, velocity, crossGrain) {
    if (skipPresetSlots.has(slot)) return;
    for (let i = 0; i < pts.length - 1; i++) {
      const [u0, v0] = pts[i];
      const [u1, v1] = pts[i + 1];
      const mm = brushMm * (0.85 + 0.3 * (i % 2));
      execTear(u0, v0, u1, v1, mm, false, slot, velocity, crossGrain);
    }
  }

  function genEdgeTear(rng, reachMin, reachMax, segs = 3) {
    const edge = Math.floor(rng() * 4);
    let u, v, du, dv;
    if (edge === 0) {
      // Left edge tearing inward-right
      u = -0.03;
      v = 0.08 + rng() * 0.84;
      du = (reachMin + rng() * (reachMax - reachMin)) / segs;
      dv = (rng() - 0.5) * 0.12;
    } else if (edge === 1) {
      // Right edge tearing inward-left
      u = 1.03;
      v = 0.08 + rng() * 0.84;
      du = -(reachMin + rng() * (reachMax - reachMin)) / segs;
      dv = (rng() - 0.5) * 0.12;
    } else if (edge === 2) {
      // Top edge / corner tearing downward
      u = 0.06 + rng() * 0.88;
      v = -0.03;
      du = (rng() - 0.5) * 0.14;
      dv = (reachMin + rng() * (reachMax - reachMin)) / segs;
    } else {
      // Bottom edge / corner tearing upward
      u = 0.06 + rng() * 0.88;
      v = 1.03;
      du = (rng() - 0.5) * 0.14;
      dv = -(reachMin + rng() * (reachMax - reachMin)) / segs;
    }
    const pts = [[u, v]];
    for (let i = 1; i <= segs; i++) {
      u += du + (rng() - 0.5) * 0.04;
      v += dv + (rng() - 0.5) * 0.04;
      pts.push([u, v]);
    }
    return pts;
  }

  function genAcrossTear(rng, spanMin, spanMax, segs = 4) {
    const horiz = rng() > 0.35;
    let u = horiz ? -0.02 + rng() * 0.35 : 0.15 + rng() * 0.70;
    let v = horiz ? 0.16 + rng() * 0.68 : -0.02 + rng() * 0.35;
    const span = spanMin + rng() * (spanMax - spanMin);
    const angle = horiz ? (rng() - 0.5) * 0.55 : Math.PI * 0.5 + (rng() - 0.5) * 0.55;
    const stepU = (Math.cos(angle) * span) / segs;
    const stepV = (Math.sin(angle) * span) / segs;
    const pts = [[u, v]];
    for (let i = 1; i <= segs; i++) {
      u += stepU + (rng() - 0.5) * 0.05;
      v += stepV + (rng() - 0.5) * 0.05;
      pts.push([u, v]);
    }
    return pts;
  }

  function execWeatheringTears(cfg) {
    if (!cfg || !Array.isArray(cfg.orderSlots) || cfg.orderSlots.length === 0) return;
    const slots = cfg.orderSlots.map(clampSlot);
    const level = cfg.level || "settled";
    if (level === "fresh") return;

    const rng = mulberry32(cfg.seed === undefined || cfg.seed === null ? 0x51a7e3 : cfg.seed);
    const n = slots.length;
    const topSlot = slots[n - 1];
    const maxCascade = Math.max(0, n - 2);

    if (level === "settled") {
      // 2-3 light edge/corner tears on top layer (+1 tiny nested peel when 3+ layers).
      const count = 2 + Math.floor(rng() * 2);
      const anchors = [];
      for (let i = 0; i < count; i++) {
        const pts = genEdgeTear(rng, 0.06, 0.15, 2);
        anchors.push(pts[Math.floor(pts.length / 2)]);
        const mm = 28 + rng() * 26;
        stampTearChain(topSlot, pts, mm, 0.25 + rng() * 0.5, 0.25 + rng() * 0.65);
      }
      if (n >= 3 && anchors.length > 0) {
        const [au, av] = anchors[0];
        const pts = [
          [au + (rng() - 0.5) * 0.05, av + (rng() - 0.5) * 0.05],
          [au + (rng() - 0.5) * 0.09, av + (rng() - 0.5) * 0.09],
        ];
        stampTearChain(slots[n - 2], pts, 24 + rng() * 18, 0.3 + rng() * 0.4, 0.3 + rng() * 0.5);
      }
      return;
    }

    if (level === "blistered") {
      // 3-4 mid tears on top + nested cascade down up to 2 upper under-layers.
      const topCount = 3 + Math.floor(rng() * 2);
      const anchors = [];
      for (let i = 0; i < topCount; i++) {
        const useAcross = i === 0 || rng() > 0.55;
        const pts = useAcross ? genAcrossTear(rng, 0.35, 0.78, 3) : genEdgeTear(rng, 0.12, 0.30, 3);
        anchors.push(pts[Math.floor(pts.length / 2)]);
        const mm = 55 + rng() * 48;
        stampTearChain(topSlot, pts, mm, 0.25 + rng() * 0.5, 0.25 + rng() * 0.65);
      }
      const depthCap = Math.min(maxCascade, 2);
      for (let depth = 1; depth <= depthCap; depth++) {
        const targetSlot = slots[n - 1 - depth];
        const secCount = depth === 1 ? 1 + Math.floor(rng() * 2) : 1;
        const scale = Math.max(0.55, 1.0 - depth * 0.20);
        for (let i = 0; i < secCount; i++) {
          const [au, av] = anchors[(i + depth - 1) % anchors.length];
          const pts = [
            [au + (rng() - 0.5) * 0.10, av + (rng() - 0.5) * 0.10],
            [au + (rng() - 0.5) * 0.22 * scale, av + (rng() - 0.5) * 0.16 * scale],
            [au + (rng() - 0.5) * 0.26 * scale, av + (rng() - 0.5) * 0.20 * scale],
          ];
          const mm = (42 + rng() * 38) * scale;
          stampTearChain(targetSlot, pts, mm, 0.3 + rng() * 0.45, 0.3 + rng() * 0.6);
        }
      }
      return;
    }

    // "dirty": heavy cascading tears across all upper layers (leaves base layer 0 intact when n >= 2).
    const topCount = 4 + Math.floor(rng() * 3);
    const anchors = [];
    for (let i = 0; i < topCount; i++) {
      const pts = i < 2 || rng() > 0.45 ? genAcrossTear(rng, 0.48, 0.96, 4) : genEdgeTear(rng, 0.18, 0.42, 3);
      anchors.push(pts[Math.floor(pts.length / 2)]);
      const mm = 78 + rng() * 62;
      stampTearChain(topSlot, pts, mm, 0.2 + rng() * 0.6, 0.2 + rng() * 0.7);
    }
    for (let depth = 1; depth <= maxCascade; depth++) {
      const targetSlot = slots[n - 1 - depth];
      const tearCount = depth === 1 ? 2 + Math.floor(rng() * 2) : 1 + Math.floor(rng() * 2);
      const scale = Math.max(0.45, 1.0 - depth * 0.18);
      for (let i = 0; i < tearCount; i++) {
        const [au, av] = anchors[(i + depth - 1) % anchors.length];
        const pts = [
          [au - 0.08 * scale + (rng() - 0.5) * 0.08, av - 0.05 * scale + (rng() - 0.5) * 0.08],
          [au + (rng() - 0.5) * 0.14 * scale, av + (rng() - 0.5) * 0.12 * scale],
          [au + 0.12 * scale + (rng() - 0.5) * 0.12, av + 0.07 * scale + (rng() - 0.5) * 0.10],
        ];
        const mm = (62 + rng() * 48) * scale;
        stampTearChain(targetSlot, pts, mm, 0.25 + rng() * 0.55, 0.25 + rng() * 0.65);
      }
    }
  }

  function stripSlotFromStack(stack, slot) {
    return stack
      .map((stroke) => stroke.filter((op) => !(op.type === "tear" && op.slot === slot)))
      .filter((stroke) => stroke.length > 0);
  }

  function stripAllTearsFromStack(stack) {
    return stack
      .map((stroke) => stroke.filter((op) => op.type !== "tear"))
      .filter((stroke) => stroke.length > 0);
  }

  function replayAll() {
    clearAllTearSlices();
    clearFbo(paste, 0, 0.5, 0.5, 0);
    clearFbo(crease, 0, 0.5, 0, 0);
    clearFbo(tide, 0, 0, 0, 0);
    clearFbo(blister, 0, 0, 0, 0);
    if (presetConfig) execWeatheringTears(presetConfig);
    if (blisterPresetConfig) execWeatheringBlisters(blisterPresetConfig);
    if (baseState?.creases) {
      for (const c of baseState.creases) execCrease(c.x0, c.y0, c.x1, c.y1, c.sharpness ?? 0.7);
    }
    if (baseState?.tides) {
      for (const t of baseState.tides) execTide(t.x, t.y, t.radiusMm ?? 45, t.intensity ?? 0.6);
    }
    for (const stroke of strokes) {
      for (const op of stroke) {
        if (op.type === "tear") {
          execTear(op.u0, op.v0, op.u1, op.v1, op.brushMm, op.erase, op.slot, op.velocity ?? 0.45, op.crossGrain ?? 0.55);
        } else if (op.type === "paste") {
          execPaste(op.u0, op.v0, op.u1, op.v1, op.brushMm, op.load);
        } else if (op.type === "crease") {
          execCrease(op.u0, op.v0, op.u1, op.v1, op.sharpness);
        } else if (op.type === "tide") {
          execTide(op.u, op.v, op.radiusMm, op.intensity);
        } else if (op.type === "blister") {
          execBlister(op.u0, op.v0, op.u1, op.v1, op.brushMm, op.erase, op.intensity ?? 0.85, op.seed ?? 0, op.additive ?? false);
        }
      }
    }
  }

  function paintTearStroke(u0, v0, u1, v1, brushMm = 28, erase = false, slot = 2, velocity = 0.45, crossGrain = 0.55) {
    const s = clampSlot(slot);
    execTear(u0, v0, u1, v1, brushMm, erase, s, velocity, crossGrain);
    recordOp({ type: "tear", u0, v0, u1, v1, brushMm, erase, slot: s, velocity, crossGrain });
  }

  function paintPasteStroke(u0, v0, u1, v1, brushMm = 28, load = 0.5) {
    execPaste(u0, v0, u1, v1, brushMm, load);
    recordOp({ type: "paste", u0, v0, u1, v1, brushMm, load });
  }

  function paintCreaseLine(u0, v0, u1, v1, sharpness = 0.65) {
    execCrease(u0, v0, u1, v1, sharpness);
    recordOp({ type: "crease", u0, v0, u1, v1, sharpness });
  }

  function paintTideDab(u, v, radiusMm = 45, intensity = 0.65) {
    execTide(u, v, radiusMm, intensity);
    recordOp({ type: "tide", u, v, radiusMm, intensity });
  }

  function paintBlisterStroke(u0, v0, u1, v1, brushMm = 32, erase = false, intensity = 0.28, seed = 0, additive = true) {
    execBlister(u0, v0, u1, v1, brushMm, erase, intensity, seed, additive);
    recordOp({ type: "blister", u0, v0, u1, v1, brushMm, erase, intensity, seed, additive });
  }

  function applyWeatheringBlisters(level = "settled", seed = 0x51a7e3) {
    clearFbo(blister, 0, 0, 0, 0);
    blisterPresetConfig = { level, seed };
    strokes = strokes
      .map((stroke) => stroke.filter((op) => op.type !== "blister"))
      .filter((stroke) => stroke.length > 0);
    redoStack = redoStack
      .map((stroke) => stroke.filter((op) => op.type !== "blister"))
      .filter((stroke) => stroke.length > 0);
    execWeatheringBlisters(blisterPresetConfig);
  }

  function clearSlot(slot) {
    const s = clampSlot(slot);
    clearTearSlice(s);
    skipPresetSlots.add(s);
    strokes = stripSlotFromStack(strokes, s);
    redoStack = stripSlotFromStack(redoStack, s);
    if (currentStroke) {
      currentStroke = currentStroke.filter((op) => !(op.type === "tear" && op.slot === s));
      if (currentStroke.length === 0) currentStroke = null;
    }
  }

  function applyWeatheringTears(orderSlots, level = "settled", seed = 0x51a7e3) {
    clearAllTearSlices();
    presetConfig = {
      orderSlots: Array.isArray(orderSlots) ? orderSlots.map(clampSlot) : [],
      level,
      seed,
    };
    skipPresetSlots = new Set();
    strokes = stripAllTearsFromStack(strokes);
    redoStack = stripAllTearsFromStack(redoStack);
    currentStroke = null;
    execWeatheringTears(presetConfig);
  }

  function applyPresetTear() {
    if (presetConfig) {
      applyWeatheringTears(presetConfig.orderSlots, presetConfig.level, presetConfig.seed);
    } else {
      applyWeatheringTears([0, 1, 2], "settled", 0x51a7e3);
    }
  }

  function clearAll() {
    presetConfig = null;
    blisterPresetConfig = null;
    skipPresetSlots = new Set();
    clearAllTearSlices();
    clearFbo(paste, 0, 0.5, 0.5, 0);
    clearFbo(crease, 0, 0.5, 0, 0);
    clearFbo(tide, 0, 0, 0, 0);
    clearFbo(blister, 0, 0, 0, 0);
    strokes = [];
    redoStack = [];
    currentStroke = null;
  }

  function rebuildFromState(state) {
    baseState = state ? {
      creases: state.creases ? state.creases.map((c) => ({ ...c })) : [],
      tides: state.tides ? state.tides.map((t) => ({ ...t })) : [],
    } : null;
    strokes = [];
    redoStack = [];
    currentStroke = null;
    replayAll();
  }

  function undo() {
    if (strokes.length === 0) return false;
    redoStack.push(strokes.pop());
    currentStroke = null;
    replayAll();
    return true;
  }

  function redo() {
    if (redoStack.length === 0) return false;
    const stroke = redoStack.pop();
    strokes.push(stroke);
    currentStroke = null;
    replayAll();
    return true;
  }

  function canUndo() {
    return strokes.length > 0;
  }

  function canRedo() {
    return redoStack.length > 0;
  }

  function getHistoryCounts() {
    return {
      undo: strokes.length,
      redo: redoStack.length,
    };
  }

  function exportSnapshot() {
    return {
      presetConfig: cloneSnapshotValue(presetConfig),
      blisterPresetConfig: cloneSnapshotValue(blisterPresetConfig),
      skipPresetSlots: Array.from(skipPresetSlots),
      strokes: cloneSnapshotValue(strokes),
      redoStack: cloneSnapshotValue(redoStack),
    };
  }

  function importSnapshot(snapshot) {
    const src = snapshot && typeof snapshot === "object" ? snapshot : {};
    if (src.presetConfig && typeof src.presetConfig === "object") {
      presetConfig = {
        ...cloneSnapshotValue(src.presetConfig),
        orderSlots: Array.isArray(src.presetConfig.orderSlots)
          ? src.presetConfig.orderSlots.map(clampSlot)
          : [],
      };
    } else {
      presetConfig = null;
    }

    blisterPresetConfig =
      src.blisterPresetConfig && typeof src.blisterPresetConfig === "object"
        ? cloneSnapshotValue(src.blisterPresetConfig)
        : null;

    if (src.skipPresetSlots && typeof src.skipPresetSlots[Symbol.iterator] === "function") {
      skipPresetSlots = new Set(Array.from(src.skipPresetSlots, clampSlot));
    } else {
      skipPresetSlots = new Set();
    }

    strokes = Array.isArray(src.strokes)
      ? src.strokes.filter(Array.isArray).map((stroke) => cloneSnapshotValue(stroke))
      : [];
    redoStack = Array.isArray(src.redoStack)
      ? src.redoStack.filter(Array.isArray).map((stroke) => cloneSnapshotValue(stroke))
      : [];
    currentStroke = null;
    replayAll();
  }

  return {
    tearTex: tearArray.tex,
    pasteTex: paste.tex,
    creaseTex: crease.tex,
    tideTex: tide.tex,
    blisterTex: blister.tex,
    beginStroke,
    paintTearStroke,
    paintPasteStroke,
    paintCreaseLine,
    paintTideDab,
    paintBlisterStroke,
    clearSlot,
    applyWeatheringTears,
    applyWeatheringBlisters,
    applyPresetTear,
    rebuildFromState,
    undo,
    redo,
    canUndo,
    canRedo,
    getHistoryCounts,
    exportSnapshot,
    importSnapshot,
    flushDirty: () => {},
    clearAll,
  };
}
