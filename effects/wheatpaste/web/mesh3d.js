import { SURFACE_MICRO_GLSL } from "./shaders/surface_micro.js?v=20";

const GRID_COLS = 144;
const GRID_ROWS = 192;
const BACKDROP_Z = -0.003;
const BACKDROP_MARGIN = 0.0;
const MAX_LAYERS = 5;
const FOV_Y_RAD = (35 * Math.PI) / 180;
const NEAR_Z = 0.05;
const FAR_Z = 50.0;

export const DEFAULT_CAM3D = {
  yaw: 0,
  pitch: 0,
  distance: 1.72,
  targetX: 0,
  targetY: 0,
  forceProj: null,
};

export function computeFitDistance(viewW, viewH, sheetAspect = 0.75) {
  const safeW = Math.max(1, Number(viewW) || 1);
  const safeH = Math.max(1, Number(viewH) || 1);
  const aspect = Number(sheetAspect) > 0 && Number.isFinite(Number(sheetAspect)) ? Number(sheetAspect) : 0.75;
  const viewAspect = Math.max(0.25, safeW / safeH);
  const tanHalfFov = Math.tan(FOV_Y_RAD * 0.5);
  const widthFitDist = (aspect * 0.58) / (viewAspect * tanHalfFov);
  return Math.max(DEFAULT_CAM3D.distance, widthFitDist);
}

export function isOrthoCamera(cam3d) {
  if (!cam3d) return true;
  if (cam3d.forceProj === "ortho") return true;
  if (cam3d.forceProj === "persp") return false;
  return Math.abs(cam3d.yaw ?? 0) < 0.003 && Math.abs(cam3d.pitch ?? 0) < 0.003;
}

export const MESH_VERT = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;

in vec2 a_uv;

uniform int u_isBackdrop;
uniform float u_sheetAspect;
uniform vec4 u_transform; // (posX, posY, scale, rotRad)
uniform float u_sheetZ;
uniform int u_slot;
uniform int u_stackIdx;
uniform int u_exploded;
uniform int u_layerCount;
uniform int u_order[5];
uniform float u_vis[5];
uniform vec4 u_transforms[5];
uniform vec2 u_sheetSeed;
uniform float u_seed;
uniform float u_creaseDepth;
uniform float u_blisters;
uniform mat4 u_mvp;

uniform sampler2D u_heightTex;
uniform sampler2D u_blisterTex;
uniform sampler2DArray u_tearArray;

out vec2 v_uv;
out vec2 v_canvasUv;
out vec3 v_worldPos;

vec2 canvasToLayerUvVert(vec2 canvasUv, vec4 xf) {
  vec2 p = canvasUv - vec2(0.5) - xf.xy;
  float aspect = max(u_sheetAspect, 1e-4);
  p.x *= aspect;
  float c = cos(-xf.w);
  float s = sin(-xf.w);
  p = mat2(c, -s, s, c) * p;
  p /= max(xf.z, 0.15);
  p.x /= aspect;
  return p + vec2(0.5);
}

float sampleBlisterSmooth(vec2 uv) {
  float eps = 0.005;
  return (
    textureLod(u_blisterTex, clamp(uv, 0.0, 1.0), 0.0).r
    + textureLod(u_blisterTex, clamp(uv - vec2(eps, 0.0), 0.0, 1.0), 0.0).r
    + textureLod(u_blisterTex, clamp(uv + vec2(eps, 0.0), 0.0, 1.0), 0.0).r
    + textureLod(u_blisterTex, clamp(uv - vec2(0.0, eps), 0.0, 1.0), 0.0).r
    + textureLod(u_blisterTex, clamp(uv + vec2(0.0, eps), 0.0, 1.0), 0.0).r
  ) * 0.2;
}

float sampleTearSmooth(vec2 uv, int slot) {
  float eps = 0.005;
  float fs = float(slot);
  return (
    textureLod(u_tearArray, vec3(clamp(uv, 0.0, 1.0), fs), 0.0).r
    + textureLod(u_tearArray, vec3(clamp(uv - vec2(eps, 0.0), 0.0, 1.0), fs), 0.0).r
    + textureLod(u_tearArray, vec3(clamp(uv + vec2(eps, 0.0), 0.0, 1.0), fs), 0.0).r
    + textureLod(u_tearArray, vec3(clamp(uv - vec2(0.0, eps), 0.0, 1.0), fs), 0.0).r
    + textureLod(u_tearArray, vec3(clamp(uv + vec2(0.0, eps), 0.0, 1.0), fs), 0.0).r
  ) * 0.2;
}

float evalRawLayerZ(float baseZ, vec2 layerUv, int slot, vec2 sheetSeed, float exposedCurl) {
  vec2 uvClamped = clamp(layerUv, 0.0, 1.0);
  float h = textureLod(u_heightTex, layerUv * 1.4 + sheetSeed, 1.5).r;
  float blisterH = sampleBlisterSmooth(uvClamped);
  float smoothTear = sampleTearSmooth(uvClamped, slot);
  float curlBand = smoothstep(0.08, 0.42, smoothTear) * (1.0 - smoothstep(0.68, 0.95, smoothTear));
  float macroBillow = sin(layerUv.x * 9.0 + sheetSeed.x * 6.28318) * cos(layerUv.y * 7.0 + sheetSeed.y * 6.28318) * 0.005 * u_creaseDepth;
  return baseZ
    + macroBillow
    + (h - 0.5) * 0.010 * u_creaseDepth
    + blisterH * 0.028 * u_blisters
    + curlBand * 0.016 * exposedCurl;
}

float evalExposedCurl(vec2 canvasUv, int stackIdx, int count) {
  float exposed = 1.0;
  for (int j = 0; j < 5; j++) {
    if (j >= count) break;
    if (j <= stackIdx) continue;
    int upSlot = clamp(u_order[j], 0, 4);
    if (u_vis[upSlot] <= 0.5) continue;
    vec2 uvJ = canvasToLayerUvVert(canvasUv, u_transforms[upSlot]);
    float edgeDistJ = min(min(uvJ.x, 1.0 - uvJ.x), min(uvJ.y, 1.0 - uvJ.y));
    if (edgeDistJ > 0.0) {
      float edgeInJ = smoothstep(0.0, 0.015, edgeDistJ);
      float tearJ = textureLod(u_tearArray, vec3(clamp(uvJ, 0.0, 1.0), float(upSlot)), 0.0).r;
      float coverJ = edgeInJ * (1.0 - smoothstep(0.35, 0.60, tearJ));
      exposed *= (1.0 - coverJ);
    }
  }
  return exposed;
}

void main() {
  vec3 worldPos;
  if (u_isBackdrop == 1) {
    float wx = (a_uv.x - 0.5) * u_sheetAspect;
    float wy = 0.5 - a_uv.y;
    worldPos = vec3(wx, wy, ${BACKDROP_Z.toFixed(4)});
    v_uv = a_uv;
    v_canvasUv = a_uv;
  } else {
    float sc = max(u_transform.z, 0.15);
    float lx = (a_uv.x - 0.5) * u_sheetAspect * sc;
    float ly = (a_uv.y - 0.5) * sc;
    float c = cos(u_transform.w);
    float s = sin(u_transform.w);
    float px = c * lx + s * ly;
    float py = -s * lx + c * ly;
    float wx = u_transform.x * u_sheetAspect + px;
    float wy = -u_transform.y - py;
    vec2 canvasUv = vec2(wx / max(u_sheetAspect, 1e-4) + 0.5, 0.5 - wy);

    int count = clamp(u_layerCount, 1, 5);
    float wz;
    if (u_exploded == 1) {
      wz = evalRawLayerZ(u_sheetZ, a_uv, u_slot, u_sheetSeed, 1.0);
    } else {
      // Keep bottom sheet above backdrop wall and prevent lower sheets poking through upper ones.
      float minFloorZ = ${(BACKDROP_Z + 0.0005).toFixed(4)};
      float prevZ = minFloorZ;
      for (int k = 0; k < 5; k++) {
        if (k >= count || k >= u_stackIdx) break;
        int loSlot = clamp(u_order[k], 0, 4);
        if (u_vis[loSlot] <= 0.5) continue;
        vec2 uvK = canvasToLayerUvVert(canvasUv, u_transforms[loSlot]);
        float edgeDistK = min(min(uvK.x, 1.0 - uvK.x), min(uvK.y, 1.0 - uvK.y));
        if (edgeDistK > -0.01) {
          float fsK = float(loSlot);
          vec2 seedK = vec2(fract(fsK * 0.37 + u_seed * 0.13), fract(fsK * 0.19 + u_seed * 0.29));
          float expK = evalExposedCurl(canvasUv, k, count);
          float rawZK = evalRawLayerZ(0.002 + float(k) * 0.003, uvK, loSlot, seedK, expK);
          float zk = max(rawZK, prevZ);
          float tearK = textureLod(u_tearArray, vec3(clamp(uvK, 0.0, 1.0), fsK), 0.0).r;
          float presentK = smoothstep(-0.01, 0.01, edgeDistK) * (1.0 - smoothstep(0.72, 0.90, tearK));
          prevZ = max(prevZ, mix(prevZ, zk + 0.003, presentK));
        }
      }
      float expSelf = evalExposedCurl(canvasUv, u_stackIdx, count);
      wz = max(evalRawLayerZ(u_sheetZ, a_uv, u_slot, u_sheetSeed, expSelf), prevZ);
    }

    worldPos = vec3(wx, wy, wz);
    v_uv = a_uv;
    v_canvasUv = canvasUv;
  }

  v_worldPos = worldPos;
  gl_Position = u_mvp * vec4(worldPos, 1.0);
}
`;

export const MESH_FRAG = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;

in vec2 v_uv;
in vec2 v_canvasUv;
in vec3 v_worldPos;
out vec4 fragColor;

uniform int u_isBackdrop;
uniform int u_backdropMode;
uniform float u_backdropAspect;
uniform float u_sheetAspect;
uniform vec3 u_viewPos;
uniform vec3 u_lightDir;

uniform sampler2DArray u_artArray;     // unit 0
uniform sampler2D u_backdropTex;      // unit 1
uniform sampler2D u_normalTex;        // unit 3
uniform sampler2DArray u_tearArray;   // unit 4
uniform sampler2D u_pasteTex;         // unit 5
uniform sampler2D u_creaseTex;        // unit 6
uniform sampler2D u_tideTex;          // unit 7
uniform sampler2D u_noiseTex;         // unit 8
uniform sampler2D u_heightTex;        // unit 9
uniform sampler2D u_fibreStripTex;    // unit 10
uniform sampler2D u_blisterTex;       // unit 11
uniform sampler2D u_glazeNormalTex;   // unit 12
uniform sampler2D u_glazeHeightTex;   // unit 13

uniform int u_layerCount;
uniform int u_order[5];
uniform float u_vis[5];
uniform vec4 u_transforms[5];

uniform int u_slot;
uniform int u_stackIdx;
uniform int u_exploded;
uniform float u_imgAspect;
uniform int u_fit;
uniform float u_halftone;
uniform vec4 u_transform;
uniform vec2 u_sheetSeed;
uniform float u_layerAge;
uniform int u_viewMode;

uniform float u_isBlueback;
uniform float u_caliperUm;
uniform int u_seamMode;
uniform float u_lapMm;
uniform float u_bristleSpacingMm;
uniform float u_fibreBevelMm;
uniform float u_tearShadow;
uniform float u_creaseDepth;
uniform float u_inkChafe;
uniform float u_paperGrain;
uniform float u_dampness;
uniform float u_wetGlaze;
uniform float u_blisters;
uniform float u_ageing;
uniform float u_seed;
uniform int u_lightMood;

${SURFACE_MICRO_GLSL}

const vec3 BG_LIN = vec3(0.0024, 0.0024, 0.0029);
const vec3 STOCK_NEWS_LIN = vec3(0.862, 0.836, 0.778);
const vec3 STOCK_BB_LIN = vec3(0.893, 0.889, 0.876);
const vec3 BB_REV_LIN = vec3(0.027, 0.078, 0.208);

vec3 srgbToLin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 linToSrgb(vec3 c) {
  vec3 x = max(c, vec3(0.0));
  vec3 s1 = sqrt(x);
  vec3 s2 = sqrt(s1);
  vec3 s3 = sqrt(s2);
  return clamp(0.585122381 * s1 + 0.783140355 * s2 - 0.368262736 * s3, 0.0, 1.0);
}

float vn(vec2 p) {
  return texture(u_noiseTex, (p + 0.5) / 256.0).r;
}

float sampleTearSlot(vec2 uv, int slot, out float fibreN, out float bevelVar, out float velBevel, out float crossGrain) {
  vec2 s = texture(u_tearArray, vec3(clamp(uv, 0.0, 1.0), float(slot))).rg;
  float raw = s.r;
  velBevel = clamp(s.g, 0.15, 1.0);
  crossGrain = clamp(s.g, 0.0, 1.0);
  if (raw <= 0.002) { fibreN = 0.0; bevelVar = 0.5; return -2.0; }
  if (raw >= 0.998) { fibreN = 0.0; bevelVar = 0.5; return 2.0; }

  vec2 p = uv * vec2(12.0, 16.0);
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  vec2 warp = texture(u_noiseTex, (p * 1.15 + 0.5) / 256.0).rg - 0.5;
  vec2 q = p + warp * 1.85;

  float n1 = vn(q * 1.35);
  q = rot * q * 2.10 + vec2(1.7, 9.2);
  float n2 = vn(q);
  q = rot * q * 2.25 + vec2(4.1, 2.8);
  float n3 = vn(q);
  q = rot * q * 2.35 + vec2(7.3, 6.4);
  float n4 = vn(q);
  float n5 = vn(uv * vec2(180.0, 240.0) + warp * 6.0);
  float n6 = vn(uv * vec2(420.0, 560.0) - warp * 9.0);

  fibreN = (n1 * 0.34 + n2 * 0.23 + n3 * 0.18 + n4 * 0.11 + n5 * 0.08 + n6 * 0.06) - 0.5;
  vec2 bvP = uv * vec2(9.5, 12.5) + warp * 1.2;
  bevelVar = clamp(0.58 * vn(bvP) + 0.42 * vn(rot * bvP * 2.6 + vec2(5.2, 3.1)), 0.0, 1.0);

  float edgeEnv = smoothstep(0.004, 0.22, raw) * (1.0 - smoothstep(0.78, 0.996, raw));
  float jagAmp = mix(0.32, 0.72, crossGrain);
  return (raw + fibreN * jagAmp * edgeEnv) - 0.5;
}

vec2 canvasToLayerUv(vec2 canvasUv, vec4 xf) {
  vec2 p = canvasUv - vec2(0.5) - xf.xy;
  p.x *= u_sheetAspect;
  float c = cos(-xf.w);
  float s = sin(-xf.w);
  p = mat2(c, -s, s, c) * p;
  p /= max(xf.z, 0.15);
  p.x /= u_sheetAspect;
  return p + vec2(0.5);
}

vec2 transformDocDeriv(vec2 d, vec4 xf) {
  vec2 p = d;
  p.x *= u_sheetAspect;
  float c = cos(-xf.w);
  float s = sin(-xf.w);
  p = mat2(c, -s, s, c) * p;
  p /= max(xf.z, 0.15);
  p.x /= u_sheetAspect;
  return p;
}

vec3 transformLightToLayer(vec3 L, vec4 xf) {
  float c = cos(-xf.w);
  float s = sin(-xf.w);
  vec2 rl = mat2(c, -s, s, c) * vec2(L.x, -L.y);
  return normalize(vec3(rl.x, -rl.y, L.z));
}

vec3 transformNormalToWorld(vec3 N, vec4 xf) {
  float c = cos(xf.w);
  float s = sin(xf.w);
  return normalize(vec3(c * N.x - s * N.y, s * N.x + c * N.y, N.z));
}

float boxSdf(vec2 p) {
  vec2 d = abs(p - 0.5) - 0.5;
  return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}

vec3 applyPerimeterShadow(vec3 belowCol, vec2 canvasUv, int slot, vec4 xf, vec3 L, float strength) {
  vec2 layerUv = canvasToLayerUv(canvasUv, xf);
  float distOut = boxSdf(layerUv);
  if (distOut > 0.042) return belowCol;

  float tearHere = texture(u_tearArray, vec3(clamp(layerUv, 0.0, 1.0), float(slot))).r;
  // Dual-penumbra torn-lip directional drop shadow cast onto lower sheets inside exposed cavities.
  if (distOut <= 0.0) {
    if (tearHere < 0.32) return belowCol;
    float castDist = 0.011 + 0.018 * clamp(1.0 - max(L.z, 0.22), 0.0, 1.0);
    vec2 tightUv = canvasToLayerUv(canvasUv + vec2(L.x, -L.y) * (castDist * 0.42), xf);
    vec2 wideUv = canvasToLayerUv(canvasUv + vec2(L.x, -L.y) * castDist, xf);
    float upTight = texture(u_tearArray, vec3(clamp(tightUv, 0.0, 1.0), float(slot))).r;
    float upWide = texture(u_tearArray, vec3(clamp(wideUv, 0.0, 1.0), float(slot))).r;
    float lipMask = smoothstep(0.32, 0.68, tearHere);
    float tightSh = lipMask * (1.0 - smoothstep(0.30, 0.60, upTight));
    float wideSh = lipMask * (1.0 - smoothstep(0.28, 0.65, upWide));
    float tearShadow = clamp((tightSh * 0.58 + wideSh * 0.36) * strength, 0.0, 0.76);
    return belowCol * (1.0 - tearShadow);
  }

  float contact = 1.0 - smoothstep(0.0, 0.008, max(distOut, 0.0));
  contact *= (1.0 - smoothstep(0.35, 0.65, tearHere));

  float castDist = 0.0055 + 0.0095 * clamp(1.0 - max(L.z, 0.25), 0.0, 1.0);
  vec2 castLayerUv = canvasToLayerUv(canvasUv + vec2(L.x, -L.y) * castDist, xf);
  float castBox = boxSdf(castLayerUv);
  float castTear = texture(u_tearArray, vec3(clamp(castLayerUv, 0.0, 1.0), float(slot))).r;
  float directional = (1.0 - smoothstep(-0.001, 0.016, castBox)) * (1.0 - smoothstep(0.35, 0.65, castTear));

  float outsideMask = smoothstep(-0.0015, 0.0015, distOut);
  float shadowAmt = clamp(max(contact * 0.36, directional * 0.42) * outsideMask * strength, 0.0, 0.52);
  return belowCol * (1.0 - shadowAmt);
}

vec3 evalBackdrop3D(vec2 canvasUv, vec3 L, vec3 V) {
  vec3 wallCol;
  if (u_backdropMode == 1) {
    vec2 bUv = clamp(fitArtworkUv(canvasUv, u_sheetAspect, max(u_backdropAspect, 0.1), 0), 0.0, 1.0);
    vec3 wall = texture(u_backdropTex, bUv).rgb;
    vec2 eps = vec2(0.0022, 0.0022);
    float lC = dot(wall, vec3(0.2126, 0.7152, 0.0722));
    float lR = dot(texture(u_backdropTex, clamp(bUv + vec2(eps.x, 0.0), 0.0, 1.0)).rgb, vec3(0.2126, 0.7152, 0.0722));
    float lU = dot(texture(u_backdropTex, clamp(bUv - vec2(0.0, eps.y), 0.0, 1.0)).rgb, vec3(0.2126, 0.7152, 0.0722));
    vec2 wallGrad = vec2(lR - lC, lU - lC) * 1.8;
    vec3 wallN = normalize(vec3(-wallGrad, 1.0));
    float ndotl = max(dot(wallN, L), 0.0) / max(L.z, 0.35);
    float raking = clamp(0.76 + 0.28 * ndotl, 0.62, 1.14);
    float wallFresnel = pow(1.0 - max(dot(wallN, V), 0.0), 4.0) * 0.025;
    wallCol = clamp(wall * raking + vec3(wallFresnel * max(L.z, 0.0)), 0.0, 1.0);
  } else {
    float wallNdotL = max(L.z, 0.0);
    wallCol = BG_LIN * clamp(0.86 + 0.18 * wallNdotL, 0.75, 1.10);
  }

  float shadowStrength = (u_exploded == 1) ? 0.22 : 1.0;
  int count = clamp(u_layerCount, 1, 5);
  for (int i = 0; i < 5; i++) {
    if (i >= count) break;
    int slot = clamp(u_order[i], 0, 4);
    if (u_vis[slot] <= 0.5) continue;
    wallCol = applyPerimeterShadow(wallCol, canvasUv, slot, u_transforms[slot], L, shadowStrength);
  }
  return wallCol;
}

float evalHeightSelfShadow(vec2 uv, float h0, vec3 L, float depthScale, float jitter) {
  float safeLz = max(L.z, 0.28);
  vec2 rayDir = vec2(L.x, -L.y) / safeLz;
  float stepLen = 0.0055;
  float slopeScale = max(depthScale, 0.08) * 0.65;
  float occ = 0.0;
  for (int i = 1; i <= 10; i++) {
    float fi = float(i) - 0.5 + jitter * 0.65;
    float hSample = texture(u_heightTex, uv + rayDir * (fi * stepLen)).r;
    float rayH = h0 + (fi * stepLen) / max(slopeScale, 0.05) * safeLz;
    float delta = hSample - rayH;
    if (delta > 0.0) {
      occ = max(occ, clamp(delta * 4.2 * (1.0 - fi / 11.5), 0.0, 0.68));
    }
  }
  return occ;
}

float evalBlisterShadow(vec2 bUv, float bH, vec3 L, float strength, float jitter) {
  if (strength <= 0.01) return 0.0;
  float safeLz = max(L.z, 0.28);
  vec2 rayDir = vec2(L.x, -L.y) / safeLz;
  float stepLen = 0.010;
  float occ = 0.0;
  for (int i = 1; i <= 5; i++) {
    float fi = float(i) - 0.35 + jitter * 0.45;
    float sH = texture(u_blisterTex, clamp(bUv + rayDir * (fi * stepLen), 0.0, 1.0)).r;
    float rayH = bH + fi * stepLen * safeLz * 1.45;
    float delta = sH - rayH;
    if (delta > 0.0) {
      occ = max(occ, clamp(delta * 3.1 * (1.0 - fi / 6.2), 0.0, 0.62));
    }
  }
  return occ * clamp(strength * 1.15, 0.0, 1.0);
}

vec3 debugHue(int idx) {
  if (idx == 0) return srgbToLin(vec3(0.918, 0.702, 0.031));
  if (idx == 1) return srgbToLin(vec3(0.863, 0.149, 0.149));
  if (idx == 2) return srgbToLin(vec3(0.145, 0.388, 0.922));
  if (idx == 3) return srgbToLin(vec3(0.063, 0.725, 0.506));
  return srgbToLin(vec3(0.545, 0.361, 0.965));
}

void main() {
  vec2 docDx = dFdx(v_uv);
  vec2 docDy = dFdy(v_uv);
  vec3 L = normalize(u_lightDir);
  vec3 V = normalize(u_viewPos - v_worldPos);

  if (u_isBackdrop == 1) {
    vec3 wall = evalBackdrop3D(v_canvasUv, L, V);
    fragColor = vec4(linToSrgb(acesFilm(wall)), 1.0);
    return;
  }

  vec2 docUv = v_uv;
  vec2 uvClamped = clamp(docUv, 0.0, 1.0);
  vec3 stockCol = mix(STOCK_NEWS_LIN, STOCK_BB_LIN, u_isBlueback);
  vec3 bluebackRev = BB_REV_LIN;
  vec3 L_layer = transformLightToLayer(L, u_transform);

  float fN; float bVar; float velBevel; float crossGrain;
  float sdf = sampleTearSlot(docUv, u_slot, fN, bVar, velBevel, crossGrain);

  vec3 pasteS = texture(u_pasteTex, uvClamped).rgb;
  float glueBond = pasteS.r;

  float eps = 0.004;
  float fs = float(u_slot);
  float tC = texture(u_tearArray, vec3(uvClamped, fs)).r;
  float tR = texture(u_tearArray, vec3(clamp(docUv + vec2(eps, 0.0), 0.0, 1.0), fs)).r;
  float tU = texture(u_tearArray, vec3(clamp(docUv + vec2(0.0, eps), 0.0, 1.0), fs)).r;
  vec2 grad = vec2(tR - tC, tU - tC);
  float gLen = length(grad);
  vec2 tearN2 = (gLen > 1e-4) ? (grad / gLen) : vec2(0.0, 1.0);
  vec2 perpT = vec2(-tearN2.y, tearN2.x);

  float slopeUv = max(gLen / eps, 14.0);
  float distUv = (sdf > 1.5 || sdf < -1.5) ? sdf : (sdf / slopeUv);
  float asym = mix(0.35, 1.65, 0.5 + 0.5 * tearN2.y) * mix(0.55, 1.35, bVar);
  float baseUv = mix(0.0005, 0.0115, clamp((u_fibreBevelMm - 0.15) / 2.35, 0.0, 1.0));
  float localBevel = baseUv * asym * mix(0.72, 1.24, velBevel) * mix(0.90, 1.20, glueBond);
  float rampFade = smoothstep(0.94, 0.998, tC);
  if (distUv > 0.0 && distUv < 1.5) distUv = mix(distUv, localBevel, rampFade);

  float eWob = (vn(docUv * vec2(32.0, 42.0) + u_sheetSeed * 11.3) - 0.5) * 0.0022;
  float edgeDist = min(min(docUv.x, 1.0 - docUv.x), min(docUv.y, 1.0 - docUv.y)) + eWob;

  bool shouldDiscard = (edgeDist <= 0.0) || (distUv > localBevel);
  vec4 strip = vec4(1.0);
  float tBevel = 0.0;
  if (distUv > 0.0 && distUv <= localBevel) {
    tBevel = clamp(distUv / max(localBevel, 0.0005), 0.0, 1.0);
    float vStrip = mix(0.02, 0.98, tBevel);
    vec4 stripH = textureLod(u_fibreStripTex, vec2(docUv.x * 3.2 + fN * 0.16, vStrip), 0.0);
    vec4 stripV = textureLod(u_fibreStripTex, vec2(docUv.y * 4.2 + fN * 0.16, vStrip), 0.0);
    float wH = smoothstep(0.38, 0.62, abs(tearN2.y));
    strip = mix(stripV, stripH, wH);
    strip.a = mix(stripV.a, stripH.a, wH);
  }

  vec2 misalign; float lapShadow; float lapLip; float inLap;
  evalLapSeams(docUv, u_seamMode, u_lapMm, u_caliperUm, L_layer, misalign, lapShadow, lapLip, inLap);

  vec3 creaseS = texture(u_creaseTex, uvClamped).rgb;
  vec2 surfUv = docUv * 1.4 + u_sheetSeed;
  float h0 = textureGrad(u_heightTex, surfUv, docDx * 1.4, docDy * 1.4).r;
  vec3 N = textureGrad(u_normalTex, surfUv, docDx * 1.4, docDy * 1.4).rgb * 2.0 - 1.0;

  // Dedicated GPU blister/air-tunnel heightfield with exact Y-up convex gradient signs.
  vec2 bUv = uvClamped;
  vec3 bS = texture(u_blisterTex, bUv).rgb;
  float bH = bS.r;
  float bPinch = bS.g;
  float dEps = 0.006;
  float dL = texture(u_blisterTex, clamp(bUv - vec2(dEps, 0.0), 0.0, 1.0)).r;
  float dR = texture(u_blisterTex, clamp(bUv + vec2(dEps, 0.0), 0.0, 1.0)).r;
  float dD = texture(u_blisterTex, clamp(bUv - vec2(0.0, dEps), 0.0, 1.0)).r;
  float dU = texture(u_blisterTex, clamp(bUv + vec2(0.0, dEps), 0.0, 1.0)).r;
  vec2 domeGrad = vec2(dL - dR, dU - dD) * (1.0 / (2.0 * dEps)) * 0.012;
  float dgLen = length(domeGrad);
  if (dgLen > 0.36) {
    float dgEx = dgLen - 0.36;
    float dgCap = 0.36 + 0.19 * dgEx / (dgEx + 0.19);
    domeGrad *= (dgCap / dgLen);
  }

  float pEps = 0.0025;
  vec2 pL = texture(u_blisterTex, clamp(bUv - vec2(pEps, 0.0), 0.0, 1.0)).gb;
  vec2 pR = texture(u_blisterTex, clamp(bUv + vec2(pEps, 0.0), 0.0, 1.0)).gb;
  vec2 pD = texture(u_blisterTex, clamp(bUv - vec2(0.0, pEps), 0.0, 1.0)).gb;
  vec2 pU = texture(u_blisterTex, clamp(bUv + vec2(0.0, pEps), 0.0, 1.0)).gb;
  float pdL = pL.x * 0.45 + pL.y * 0.55;
  float pdR = pR.x * 0.45 + pR.y * 0.55;
  float pdD = pD.x * 0.45 + pD.y * 0.55;
  float pdU = pU.x * 0.45 + pU.y * 0.55;
  vec2 detailGrad = vec2(pdL - pdR, pdU - pdD) * (1.0 / (2.0 * pEps)) * 0.010;
  float dtLen = length(detailGrad);
  if (dtLen > 0.55) {
    float dtEx = dtLen - 0.55;
    float dtCap = 0.55 + 0.30 * dtEx / (dtEx + 0.30);
    detailGrad *= (dtCap / dtLen);
  }

  float gAng = fract(u_sheetSeed.y * 2.71 + u_seed * 0.63) * 6.2831853;
  float gc = cos(gAng);
  float gs = sin(gAng);
  mat2 gRot = mat2(gc, -gs, gs, gc);
  mat2 gRotT = mat2(gc, gs, -gs, gc);
  vec2 glazeOff = u_sheetSeed * 2.31 + vec2(fract(u_seed * 0.293), fract(u_seed * 0.179));
  vec2 glazeUv = gRot * ((docUv - 0.5) * 1.25) + 0.5 + glazeOff;
  vec2 gDx = gRot * (docDx * 1.25);
  vec2 gDy = gRot * (docDy * 1.25);
  float glazeH = textureGrad(u_glazeHeightTex, glazeUv, gDx, gDy).r;
  vec2 glazeN = gRotT * (textureGrad(u_glazeNormalTex, glazeUv, gDx, gDy).rg * 2.0 - 1.0);

  float lapStiff = mix(1.0, 0.58, inLap);
  vec4 macroT = evalMacroTension(docUv, u_sheetSeed, u_seed);
  float foldTilt = (creaseS.g - 0.5) * 2.0 * creaseS.r * (0.45 + u_creaseDepth);
  vec2 nTilt = N.xy * (0.20 + u_creaseDepth * 1.15 + creaseS.r * 1.5) * lapStiff
    + vec2(foldTilt * 0.22, foldTilt * 0.85);
  nTilt += macroT.yz * ((0.30 + u_creaseDepth * 0.72) * lapStiff);
  nTilt += domeGrad * (2.0 * u_blisters * lapStiff) + detailGrad * (1.8 * u_blisters * lapStiff);
  nTilt += glazeN.xy * (u_wetGlaze * 0.72 * lapStiff);

  // Subtle 3D curl normal tilt along the lifted torn lip.
  if (sdf > -0.065 && sdf <= localBevel) {
    float curlEnv = smoothstep(-0.065, 0.0, sdf) * (1.0 - smoothstep(0.0, max(localBevel, 0.012), sdf) * 0.55);
    nTilt += vec2(-tearN2.x, tearN2.y) * (curlEnv * 0.42);
  }
  N = normalize(vec3(nTilt, max(N.z, 0.25)));

  float glazeMask = clamp(smoothstep(0.32, 0.78, glazeH) + length(glazeN.xy) * 0.9, 0.0, 1.0) * u_wetGlaze;

  vec2 wrinkleDisp = N.xy * (0.0038 * (0.25 + u_creaseDepth) * lapStiff);
  vec2 blisterDisp = vec2(domeGrad.x, -domeGrad.y) * (0.026 * u_blisters * lapStiff);
  vec2 blisterParallax = vec2(L_layer.x, -L_layer.y) * (bH * 0.009 * u_blisters);
  vec2 heightShift = vec2(L_layer.x, -L_layer.y) * ((h0 - 0.5) * 0.0018);
  vec2 artUv = clamp(docUv + misalign - wrinkleDisp - blisterDisp - blisterParallax - heightShift, 0.0, 1.0);
  vec2 uvFit = fitArtworkUv(artUv, u_sheetAspect, u_imgAspect, u_fit);

  float cloud = vn(docUv * vec2(5.5, 7.5) + u_sheetSeed * 3.1) - 0.5;
  vec3 localStock = stockCol * (1.0 + vec3(0.028, 0.020, -0.012) * cloud);

  vec3 artLin;
  if (u_viewMode == 3) {
    artLin = debugHue(u_stackIdx);
  } else if (uvFit.x < 0.0 || uvFit.x > 1.0 || uvFit.y < 0.0 || uvFit.y > 1.0) {
    artLin = localStock;
  } else {
    vec2 lDx = transformDocDeriv(docDx, u_transform);
    vec2 lDy = transformDocDeriv(docDy, u_transform);
    vec2 plateShift = vec2(0.00012, -0.00008) * (0.5 + 0.5 * u_paperGrain + u_layerAge * 0.45);
    artLin = vec3(
      textureGrad(u_artArray, vec3(clamp(uvFit + plateShift, 0.0, 1.0), fs), lDx, lDy).r,
      textureGrad(u_artArray, vec3(uvFit, fs), lDx, lDy).g,
      textureGrad(u_artArray, vec3(clamp(uvFit - plateShift, 0.0, 1.0), fs), lDx, lDy).b
    );
  }

  float ageAmt = clamp(u_ageing + u_layerAge * 0.55, 0.0, 1.0);
  float peak = smoothstep(0.45, 0.90, creaseS.r);
  float crackBreak = (peak > 0.005) ? (0.55 + 0.45 * vn(docUv * vec2(95.0, 125.0))) : 0.0;
  float nLen = length(N.xy);
  float chafeScale = u_inkChafe + ageAmt * 0.42;
  float ridgeWear = (nLen > 0.42 && chafeScale > 0.01)
    ? smoothstep(0.42, 0.78, nLen) * vn(docUv * vec2(85.0, 115.0)) * chafeScale * 0.35
    : 0.0;
  float chafe = clamp((peak * crackBreak + bPinch * u_blisters * 0.75) * chafeScale * (0.55 + 0.25 * u_isBlueback) + ridgeWear, 0.0, 1.0);

  vec3 col = (u_viewMode == 3)
    ? artLin
    : applyVelvetyInk(artLin, artUv, u_paperGrain, u_halftone, chafe, localStock);

  float starchHaze; float starchSheen;
  evalStarchBristles(docUv, pasteS, u_bristleSpacingMm, L_layer, N, starchHaze, starchSheen);

  // Execute cutout discard only after dFdx/dFdy/fwidth derivatives are evaluated.
  if (shouldDiscard) discard;

  vec3 N_world = transformNormalToWorld(N, u_transform);

  if (!gl_FrontFacing) {
    vec3 N_back = -N_world;
    float backTooth = vn(docUv * vec2(48.0, 64.0) + u_sheetSeed * 5.7) - 0.5;
    float backFibre = vn(docUv * vec2(150.0, 210.0) + u_sheetSeed * 2.1) - 0.5;
    vec3 newsBack = STOCK_NEWS_LIN * (0.88 + 0.08 * cloud + 0.06 * backTooth + 0.04 * backFibre);
    vec3 bbBack = bluebackRev * (0.94 + 0.14 * backTooth + 0.06 * backFibre);
    vec3 backBase = mix(newsBack, bbBack, u_isBlueback);

    if (ageAmt > 0.01) {
      vec3 agedTint = vec3(0.90, 0.82, 0.68);
      backBase = mix(backBase, backBase * agedTint, ageAmt * (1.0 - u_isBlueback * 0.65) * 0.50);
    }

    float backNdotL = max(dot(N_back, L), 0.0);
    float backFill = 0.24 + 0.18 * max(N_back.y * 0.5 + 0.5, 0.0);
    vec3 backCol = backBase * (vec3(1.02, 0.99, 0.95) * (0.28 + 0.78 * backNdotL) + vec3(0.90, 0.94, 1.02) * backFill);

    if (pasteS.r > 0.02) {
      vec3 H_back = normalize(L + V);
      float backSheen = pow(max(dot(N_back, H_back), 0.0), 14.0) * pasteS.r * 0.14;
      backCol = mix(backCol, localStock * 0.92, pasteS.r * 0.18) + vec3(backSheen);
    }

    if (sdf > 0.0) {
      vec3 pulpRgb = mix(strip.rgb, strip.rgb * bluebackRev * 1.35, u_isBlueback * 0.45 * tBevel);
      float innerMix = smoothstep(0.0, 0.28, tBevel + (strip.r - 0.5) * 0.16);
      backCol = mix(backCol, pulpRgb * (0.45 + 0.65 * backNdotL), innerMix);
    }

    fragColor = vec4(linToSrgb(acesFilm(backCol)), 1.0);
    return;
  }

  float hfShadow = 0.0;
  if (u_viewMode == 3) {
    // Matte clay shading for 3D blister/normal inspection across all angles.
    float hemiFill = 0.24 + 0.04 * (N_world.y * 0.5 + 0.5);
    col *= (hemiFill + 0.78 * max(dot(N_world, L), 0.0));
  } else {
    col = applyStreetAgeing(col, docUv, N, h0, ageAmt, localStock, u_sheetSeed, u_seed);

    float cavityAO = 1.0 - clamp(length(N.xy) * 0.28, 0.0, 0.24);
    float jitter = texture(u_noiseTex, gl_FragCoord.xy / 256.0).b;
    hfShadow = evalHeightSelfShadow(surfUv, h0, L_layer, u_creaseDepth * lapStiff, jitter);
    float blisterShadow = evalBlisterShadow(bUv, bH, L_layer, u_blisters * lapStiff, jitter);
    float dirShadow = clamp(max(hfShadow * 0.62, blisterShadow * 0.68), 0.0, 0.78);
    float ndotl = max(dot(N_world, L), 0.0) / max(L.z, 0.28);
    float ridgeLeeShade = 1.0 - macroT.w * 0.14 * u_creaseDepth * (1.0 - clamp(ndotl, 0.0, 1.0));
    vec3 moodKeyTint; vec3 moodFill; float moodFlash; float moodSpec; float moodVig;
    evalLightMood(u_lightMood, v_canvasUv, L, N_world, moodKeyTint, moodFill, moodFlash, moodSpec, moodVig);
    vec3 keyLight = moodKeyTint * moodFlash * clamp(0.46 + 0.74 * ndotl, 0.28, 1.38) * (1.0 - dirShadow) * ridgeLeeShade;
    vec3 fillLight = moodFill * cavityAO;
    vec3 microGI = localStock * (0.10 * dirShadow * cavityAO);
    col = col * (keyLight * cavityAO + fillLight + microGI);

    // Real 3D view-dependent Fresnel clearcoat + analytical studio IBL on wet glaze & dense ink.
    col *= mix(1.0, 0.86, glazeMask);
    float inkDensity = clamp(1.0 - dot(artLin, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    vec3 H = normalize(L + V);
    float ndoth = max(dot(N_world, H), 0.0);
    float ndotv = max(dot(N_world, V), 0.0);
    float fresnelSchlick = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
    float paperGrazing = pow(1.0 - ndotv, 4.0) * max(dot(N_world, L), 0.0) * 0.075;
    float coatRough = mix(0.42, 0.14, glazeMask);
    vec3 iblSpec = evalStudioIBL(reflect(-V, N_world), coatRough);
    float iblWeight = fresnelSchlick * (glazeMask * 0.55 + inkDensity * 0.16) * moodSpec;
    float ridgeGloss = pow(ndoth, 52.0) * macroT.w * (0.24 + 0.48 * u_wetGlaze) * (0.45 + 0.55 * inkDensity) * moodSpec;

    col += vec3(1.00, 0.99, 0.97) * (pow(ndoth, 18.0) * inkDensity * 0.10 * moodSpec + paperGrazing);
    col += vec3(1.00, 0.99, 0.98) * (pow(ndoth, 28.0) * glazeMask * 0.42 * moodSpec + ridgeGloss);
    col += iblSpec * iblWeight;

    if (pasteS.r > 0.02) {
      col *= (1.0 - pasteS.r * 0.09);
    }
    float viewStarchBoost = 1.0 + fresnelSchlick * 1.4;
    col = mix(col, localStock * 0.96, starchHaze * 0.28) + vec3(starchSheen * 0.32 * viewStarchBoost);
    col *= (1.0 - lapShadow * 0.72);
    col += localStock * (lapLip * (0.24 + 0.24 * max(L_layer.x + L_layer.y, 0.0)));
    col = clamp(applyTideRings(col, docUv, texture(u_tideTex, uvClamped).rg), 0.0, 1.0);
  }

  // 2-ply torn cellulose delamination shelf & inner rim curl catchlight.
  float outAlpha = 1.0;
  if (distUv > 0.0) {
    vec3 deckleCol;
    float deckleAlpha;
    evalTornFibreDeckle(
      docUv,
      tearN2,
      perpT,
      tBevel,
      fN,
      N,
      hfShadow,
      col,
      stockCol,
      bluebackRev,
      u_isBlueback,
      L_layer,
      V,
      strip,
      deckleCol,
      deckleAlpha
    );
    if (deckleAlpha <= 0.02) discard;
    col = deckleCol;
    outAlpha = deckleAlpha;
  } else if (sdf > -0.065) {
    float rim = smoothstep(-0.065, -0.008, sdf) * (1.0 - smoothstep(-0.008, 0.0, sdf) * 0.15);
    float edgeLight = clamp(dot(-tearN2, L_layer.xy), -1.0, 1.0);
    float pucker = sin(dot(docUv, perpT) * 140.0 + fN * 5.0) * rim * 0.032;
    float curlCatch = pow(rim, 2.0) * max(edgeLight, 0.0) * 0.14;
    float rimShade = 1.0 + rim * clamp(edgeLight * 0.18, -0.10, 0.16) + pucker + curlCatch;
    col = clamp(col * rimShade, 0.0, 1.0);
  }

  // Outer perimeter drying-lift rim shade.
  float liftBand = 1.0 - smoothstep(0.0, 0.016, max(edgeDist, 0.0));
  if (liftBand > 0.001) {
    vec2 edgeNormal = vec2(
      step(0.984, docUv.x) - step(docUv.x, 0.016),
      step(0.984, docUv.y) - step(docUv.y, 0.016)
    );
    float cR = cos(u_transform.w);
    float sR = sin(u_transform.w);
    vec2 canvasEdgeN = mat2(cR, -sR, sR, cR) * edgeNormal;
    float liftShade = 1.0 + liftBand * clamp(dot(-canvasEdgeN, L.xy) * 0.16, -0.10, 0.14);
    col = clamp(col * liftShade, 0.0, 1.0);
  }

  // Cast contact & perimeter shadows from visible sheets above in contact 3D mode.
  if (u_exploded == 0) {
    int count = clamp(u_layerCount, 1, 5);
    for (int i = 0; i < 5; i++) {
      if (i >= count) break;
      if (i <= u_stackIdx) continue;
      int upSlot = clamp(u_order[i], 0, 4);
      if (u_vis[upSlot] <= 0.5) continue;
      col = applyPerimeterShadow(col, v_canvasUv, upSlot, u_transforms[upSlot], L, 1.0);
    }
  }

  float outVig = (u_lightMood == 2) ? 0.24 : ((u_lightMood == 3) ? 0.16 : ((u_lightMood == 1) ? 0.05 : 0.0));
  vec3 outColor = (u_viewMode == 3)
    ? clamp(col, 0.0, 1.0)
    : applyPortraFilmGrade(col, v_canvasUv, gl_FragCoord.xy, outVig);
  fragColor = vec4(linToSrgb(outColor), outAlpha);
}
`;

function clamp(v, min, max) {
  return Math.min(max, Math.max(min, v));
}

function normalize3(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4];
    const b1 = b[c * 4 + 1];
    const b2 = b[c * 4 + 2];
    const b3 = b[c * 4 + 3];
    out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4Invert(m) {
  const inv = new Float32Array(16);
  const m00 = m[0], m01 = m[1], m02 = m[2], m03 = m[3];
  const m10 = m[4], m11 = m[5], m12 = m[6], m13 = m[7];
  const m20 = m[8], m21 = m[9], m22 = m[10], m23 = m[11];
  const m30 = m[12], m31 = m[13], m32 = m[14], m33 = m[15];

  const b00 = m00 * m11 - m01 * m10;
  const b01 = m00 * m12 - m02 * m10;
  const b02 = m00 * m13 - m03 * m10;
  const b03 = m01 * m12 - m02 * m11;
  const b04 = m01 * m13 - m03 * m11;
  const b05 = m02 * m13 - m03 * m12;
  const b06 = m20 * m31 - m21 * m30;
  const b07 = m20 * m32 - m22 * m30;
  const b08 = m20 * m33 - m23 * m30;
  const b09 = m21 * m32 - m22 * m31;
  const b10 = m21 * m33 - m23 * m31;
  const b11 = m22 * m33 - m23 * m32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) return null;
  det = 1.0 / det;

  inv[0] = (m11 * b11 - m12 * b10 + m13 * b09) * det;
  inv[1] = (m02 * b10 - m01 * b11 - m03 * b09) * det;
  inv[2] = (m31 * b05 - m32 * b04 + m33 * b03) * det;
  inv[3] = (m22 * b04 - m21 * b05 - m23 * b03) * det;
  inv[4] = (m12 * b08 - m10 * b11 - m13 * b07) * det;
  inv[5] = (m00 * b11 - m02 * b08 + m03 * b07) * det;
  inv[6] = (m32 * b02 - m30 * b05 - m33 * b01) * det;
  inv[7] = (m20 * b05 - m22 * b02 + m23 * b01) * det;
  inv[8] = (m10 * b10 - m11 * b08 + m13 * b06) * det;
  inv[9] = (m01 * b08 - m00 * b10 - m03 * b06) * det;
  inv[10] = (m30 * b04 - m31 * b02 + m33 * b00) * det;
  inv[11] = (m21 * b02 - m20 * b04 - m23 * b00) * det;
  inv[12] = (m11 * b07 - m10 * b09 - m12 * b06) * det;
  inv[13] = (m00 * b09 - m01 * b07 + m02 * b06) * det;
  inv[14] = (m31 * b01 - m30 * b03 - m32 * b00) * det;
  inv[15] = (m20 * b03 - m21 * b01 + m22 * b00) * det;
  return inv;
}

function unprojectPoint(ndcX, ndcY, ndcZ, invVp) {
  const x = invVp[0] * ndcX + invVp[4] * ndcY + invVp[8] * ndcZ + invVp[12];
  const y = invVp[1] * ndcX + invVp[5] * ndcY + invVp[9] * ndcZ + invVp[13];
  const z = invVp[2] * ndcX + invVp[6] * ndcY + invVp[10] * ndcZ + invVp[14];
  const w = invVp[3] * ndcX + invVp[7] * ndcY + invVp[11] * ndcZ + invVp[15];
  if (Math.abs(w) < 1e-8) return null;
  return [x / w, y / w, z / w];
}

function computeCameraMatrices(cam3d, width, height) {
  const yaw = cam3d?.yaw ?? DEFAULT_CAM3D.yaw;
  const pitch = clamp(cam3d?.pitch ?? DEFAULT_CAM3D.pitch, -1.45, 1.45);
  const distance = Math.max(0.35, cam3d?.distance ?? DEFAULT_CAM3D.distance);
  const targetX = cam3d?.targetX ?? DEFAULT_CAM3D.targetX;
  const targetY = cam3d?.targetY ?? DEFAULT_CAM3D.targetY;
  const targetZ = cam3d?.targetZ ?? 0;

  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const sy = Math.sin(yaw);
  const cy = Math.cos(yaw);

  const eye = [
    targetX + distance * cp * sy,
    targetY + distance * sp,
    targetZ + distance * cp * cy,
  ];
  const target = [targetX, targetY, targetZ];

  const zAxis = normalize3(sub3(eye, target));
  const xAxis = normalize3(cross3([0, 1, 0], zAxis));
  const yAxis = cross3(zAxis, xAxis);

  const view = new Float32Array([
    xAxis[0], yAxis[0], zAxis[0], 0,
    xAxis[1], yAxis[1], zAxis[1], 0,
    xAxis[2], yAxis[2], zAxis[2], 0,
    -dot3(xAxis, eye), -dot3(yAxis, eye), -dot3(zAxis, eye), 1,
  ]);

  const aspect = Math.max(1, width) / Math.max(1, height);
  const ortho = isOrthoCamera(cam3d);
  let proj;
  if (ortho) {
    const halfH = distance * Math.tan(FOV_Y_RAD * 0.5);
    const halfW = halfH * aspect;
    const rl = 1.0 / (2 * halfW);
    const tb = 1.0 / (2 * halfH);
    const nf = 1.0 / (NEAR_Z - FAR_Z);
    proj = new Float32Array([
      2 * rl, 0, 0, 0,
      0, 2 * tb, 0, 0,
      0, 0, 2 * nf, 0,
      0, 0, (FAR_Z + NEAR_Z) * nf, 1,
    ]);
  } else {
    const f = 1.0 / Math.tan(FOV_Y_RAD * 0.5);
    const nf = 1.0 / (NEAR_Z - FAR_Z);
    proj = new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (FAR_Z + NEAR_Z) * nf, -1,
      0, 0, 2 * FAR_Z * NEAR_Z * nf, 0,
    ]);
  }

  const viewProj = mat4Multiply(proj, view);
  return { eye, viewProj };
}

export function raycastSheetPlane(sx, sy, width, height, cam3d, sheetAspect = 0.75, sheetZ = 0) {
  const safeW = Math.max(1, width);
  const safeH = Math.max(1, height);
  const { eye, viewProj } = computeCameraMatrices(cam3d, safeW, safeH);
  const invVp = mat4Invert(viewProj);
  if (!invVp) return null;

  const ndcX = (sx / safeW) * 2.0 - 1.0;
  const ndcY = 1.0 - (sy / safeH) * 2.0;

  const pNear = unprojectPoint(ndcX, ndcY, -1.0, invVp);
  const pFar = unprojectPoint(ndcX, ndcY, 1.0, invVp);
  if (!pNear || !pFar) return null;

  const dir = normalize3(sub3(pFar, pNear));
  if (Math.abs(dir[2]) < 1e-6) return null;

  const t = (sheetZ - pNear[2]) / dir[2];
  if (t < 0) return null;

  const hitX = pNear[0] + t * dir[0];
  const hitY = pNear[1] + t * dir[1];
  const aspect = sheetAspect > 0 ? sheetAspect : 0.75;

  return {
    u: hitX / aspect + 0.5,
    v: 0.5 - hitY,
  };
}

function compileShader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s) || "3D mesh shader compile error";
    console.error(log);
    throw new Error(log);
  }
  return s;
}

function buildGridMesh(gl, aUvLoc) {
  const cols = GRID_COLS + 1;
  const rows = GRID_ROWS + 1;
  const verts = new Float32Array(cols * rows * 2);
  let vIdx = 0;
  for (let iy = 0; iy < rows; iy++) {
    const v = iy / GRID_ROWS;
    for (let ix = 0; ix < cols; ix++) {
      verts[vIdx++] = ix / GRID_COLS;
      verts[vIdx++] = v;
    }
  }

  const indices = new Uint32Array(GRID_COLS * GRID_ROWS * 6);
  let iIdx = 0;
  for (let iy = 0; iy < GRID_ROWS; iy++) {
    for (let ix = 0; ix < GRID_COLS; ix++) {
      const i00 = iy * cols + ix;
      const i10 = i00 + 1;
      const i01 = i00 + cols;
      const i11 = i01 + 1;
      // CCW front-facing triangles in Y-up world space (a_uv.y = 0 top -> 1 bottom).
      indices[iIdx++] = i00;
      indices[iIdx++] = i01;
      indices[iIdx++] = i10;
      indices[iIdx++] = i10;
      indices[iIdx++] = i01;
      indices[iIdx++] = i11;
    }
  }

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(aUvLoc);
  gl.vertexAttribPointer(aUvLoc, 2, gl.FLOAT, false, 0, 0);

  const ebo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

  gl.bindVertexArray(null);
  return { vao, indexCount: indices.length };
}

function buildBackdropQuad(gl, aUvLoc) {
  const lo = -BACKDROP_MARGIN;
  const hi = 1.0 + BACKDROP_MARGIN;
  const verts = new Float32Array([
    lo, lo,
    lo, hi,
    hi, lo,
    hi, lo,
    lo, hi,
    hi, hi,
  ]);
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(aUvLoc);
  gl.vertexAttribPointer(aUvLoc, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, vertexCount: 6 };
}

function bindTextureBindings(gl, bindings) {
  if (!bindings) return;
  const map2D = [
    [1, bindings.backdropTex],
    [3, bindings.normalTex],
    [5, bindings.pasteTex],
    [6, bindings.creaseTex],
    [7, bindings.tideTex],
    [8, bindings.noiseTex],
    [9, bindings.heightTex],
    [10, bindings.fibreStripTex],
    [11, bindings.blisterTex],
    [12, bindings.glazeNormalTex],
    [13, bindings.glazeHeightTex],
  ];
  if (bindings.artArrayTex) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, bindings.artArrayTex);
  }
  if (bindings.tearTex) {
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, bindings.tearTex);
  }
  for (let i = 0; i < map2D.length; i++) {
    const tex = map2D[i][1];
    if (tex) {
      gl.activeTexture(gl.TEXTURE0 + map2D[i][0]);
      gl.bindTexture(gl.TEXTURE_2D, tex);
    }
  }
  gl.activeTexture(gl.TEXTURE0);
}

export function createMesh3DRenderer(gl) {
  const program = gl.createProgram();
  gl.attachShader(program, compileShader(gl, gl.VERTEX_SHADER, MESH_VERT));
  gl.attachShader(program, compileShader(gl, gl.FRAGMENT_SHADER, MESH_FRAG));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program) || "3D mesh program link error";
    console.error(log);
    throw new Error(log);
  }

  const aUvLoc = gl.getAttribLocation(program, "a_uv");
  const grid = buildGridMesh(gl, aUvLoc);
  const backdrop = buildBackdropQuad(gl, aUvLoc);

  const U = {
    isBackdrop: gl.getUniformLocation(program, "u_isBackdrop"),
    backdropMode: gl.getUniformLocation(program, "u_backdropMode"),
    backdropAspect: gl.getUniformLocation(program, "u_backdropAspect"),
    sheetAspect: gl.getUniformLocation(program, "u_sheetAspect"),
    transform: gl.getUniformLocation(program, "u_transform"),
    sheetZ: gl.getUniformLocation(program, "u_sheetZ"),
    slot: gl.getUniformLocation(program, "u_slot"),
    stackIdx: gl.getUniformLocation(program, "u_stackIdx"),
    exploded: gl.getUniformLocation(program, "u_exploded"),
    imgAspect: gl.getUniformLocation(program, "u_imgAspect"),
    fit: gl.getUniformLocation(program, "u_fit"),
    halftone: gl.getUniformLocation(program, "u_halftone"),
    sheetSeed: gl.getUniformLocation(program, "u_sheetSeed"),
    layerAge: gl.getUniformLocation(program, "u_layerAge"),
    viewMode: gl.getUniformLocation(program, "u_viewMode"),
    mvp: gl.getUniformLocation(program, "u_mvp"),
    viewPos: gl.getUniformLocation(program, "u_viewPos"),
    lightDir: gl.getUniformLocation(program, "u_lightDir"),
    layerCount: gl.getUniformLocation(program, "u_layerCount"),
    order: gl.getUniformLocation(program, "u_order"),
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
    artArray: gl.getUniformLocation(program, "u_artArray"),
    backdropTex: gl.getUniformLocation(program, "u_backdropTex"),
    normalTex: gl.getUniformLocation(program, "u_normalTex"),
    tearArray: gl.getUniformLocation(program, "u_tearArray"),
    pasteTex: gl.getUniformLocation(program, "u_pasteTex"),
    creaseTex: gl.getUniformLocation(program, "u_creaseTex"),
    tideTex: gl.getUniformLocation(program, "u_tideTex"),
    noiseTex: gl.getUniformLocation(program, "u_noiseTex"),
    heightTex: gl.getUniformLocation(program, "u_heightTex"),
    fibreStripTex: gl.getUniformLocation(program, "u_fibreStripTex"),
    blisterTex: gl.getUniformLocation(program, "u_blisterTex"),
    glazeNormalTex: gl.getUniformLocation(program, "u_glazeNormalTex"),
    glazeHeightTex: gl.getUniformLocation(program, "u_glazeHeightTex"),
  };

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

  const orderBuf = new Int32Array(MAX_LAYERS);
  const visBuf = new Float32Array(MAX_LAYERS);
  const transformsBuf = new Float32Array(MAX_LAYERS * 4);

  function render3D(state, cam3d, width, height, exploded, textureBindings) {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    const sheetAspect = state.sheetAspect > 0 ? state.sheetAspect : 0.75;
    const isExploded = Boolean(exploded);
    const zStep = isExploded ? 0.18 : 0.003;

    const { eye, viewProj } = computeCameraMatrices(cam3d, w, h);

    bindTextureBindings(gl, textureBindings);

    gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.clearColor(0.031, 0.031, 0.035, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.useProgram(program);
    gl.uniformMatrix4fv(U.mvp, false, viewProj);
    gl.uniform3f(U.viewPos, eye[0], eye[1], eye[2]);

    const az = ((state.lightAz ?? 35) * Math.PI) / 180;
    const el = ((state.lightEl ?? 24) * Math.PI) / 180;
    gl.uniform3f(
      U.lightDir,
      Math.cos(el) * Math.cos(az),
      Math.cos(el) * Math.sin(az),
      Math.sin(el),
    );

    const layers = Array.isArray(state.layers) ? state.layers : [];
    const count = Math.max(1, Math.min(MAX_LAYERS, layers.length));
    orderBuf.fill(0);
    visBuf.fill(0);
    for (let s = 0; s < MAX_LAYERS; s++) {
      const base = s * 4;
      transformsBuf[base] = 0;
      transformsBuf[base + 1] = 0;
      transformsBuf[base + 2] = 1.0;
      transformsBuf[base + 3] = 0.0;
    }
    for (let i = 0; i < count; i++) {
      const layer = layers[i];
      if (!layer) continue;
      const slot = Math.max(0, Math.min(MAX_LAYERS - 1, Math.floor(layer.slot ?? i)));
      const xf = layer.transform || { x: 0, y: 0, scale: 1.0, rot: 0.0 };
      orderBuf[i] = slot;
      visBuf[slot] = layer.visible === false ? 0.0 : 1.0;
      const base = slot * 4;
      transformsBuf[base] = xf.x || 0;
      transformsBuf[base + 1] = xf.y || 0;
      transformsBuf[base + 2] = xf.scale ?? 1.0;
      transformsBuf[base + 3] = xf.rot || 0;
    }

    const isBB = state.stock === "115gsm_blueback" ? 1.0 : 0.0;
    const seedNorm = (((state.seed ?? 0) >>> 0) % 9973) * 0.01;

    gl.uniform1f(U.sheetAspect, sheetAspect);
    gl.uniform1i(U.backdropMode, state.backdrop === "poster" ? 0 : 1);
    gl.uniform1f(U.backdropAspect, state.backdropAspect > 0 ? state.backdropAspect : 1.0);
    gl.uniform1i(U.exploded, isExploded ? 1 : 0);
    gl.uniform1i(U.viewMode, Number(state.viewMode) || 0);
    gl.uniform1i(U.layerCount, count);
    gl.uniform1iv(U.order, orderBuf);
    gl.uniform1fv(U.vis, visBuf);
    gl.uniform4fv(U.transforms, transformsBuf);
    gl.uniform1f(U.isBlueback, isBB);
    gl.uniform1f(U.caliperUm, isBB > 0.5 ? 145.0 : 85.0);
    gl.uniform1i(U.seamMode, Number(state.seams?.mode) || 0);
    gl.uniform1f(U.lapMm, state.seams?.lapMm ?? 16);
    gl.uniform1f(U.bristleSpacingMm, state.bristleSpacingMm ?? 0.8);
    gl.uniform1f(U.fibreBevelMm, state.fibreBevelMm ?? 0.95);
    gl.uniform1f(U.tearShadow, state.tearShadow ?? 0.75);
    gl.uniform1f(U.creaseDepth, state.creaseDepth ?? 0.62);
    gl.uniform1f(U.inkChafe, state.inkChafe ?? 0.45);
    gl.uniform1f(U.paperGrain, state.paperGrain ?? 0.55);
    gl.uniform1f(U.dampness, state.dampness ?? 0.38);
    gl.uniform1f(U.wetGlaze, state.wetGlaze ?? 0.25);
    gl.uniform1f(U.blisters, state.blisters ?? 0.25);
    gl.uniform1f(U.ageing, state.ageing ?? 0.25);
    gl.uniform1f(U.seed, seedNorm);
    gl.uniform1i(U.lightMood, Number(state.lightMood) || 0);

    // 1. Backdrop quad pass (Z = -0.003).
    gl.uniform1i(U.isBackdrop, 1);
    gl.uniform4f(U.transform, 0, 0, 1, 0);
    gl.uniform1f(U.sheetZ, BACKDROP_Z);
    gl.uniform1i(U.slot, 0);
    gl.uniform1i(U.stackIdx, -1);
    gl.uniform2f(U.sheetSeed, 0, 0);
    gl.bindVertexArray(backdrop.vao);
    gl.drawArrays(gl.TRIANGLES, 0, backdrop.vertexCount);

    // 2. Tessellated sheet passes (bottom-to-top) with smooth sub-pixel fibre blending.
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.uniform1i(U.isBackdrop, 0);
    gl.bindVertexArray(grid.vao);
    for (let i = 0; i < count; i++) {
      const layer = layers[i];
      if (!layer || layer.visible === false) continue;
      const slot = Math.max(0, Math.min(MAX_LAYERS - 1, Math.floor(layer.slot ?? i)));
      const xf = layer.transform || { x: 0, y: 0, scale: 1.0, rot: 0.0 };
      const sheetZ = 0.002 + i * zStep;
      const seedX = ((slot * 0.37 + seedNorm * 0.13) % 1 + 1) % 1;
      const seedY = ((slot * 0.19 + seedNorm * 0.29) % 1 + 1) % 1;
      const layerAge = count > 1 ? (1.0 - i / (count - 1)) * 0.72 : 0.0;

      gl.uniform4f(U.transform, xf.x || 0, xf.y || 0, xf.scale ?? 1.0, xf.rot || 0);
      gl.uniform1f(U.sheetZ, sheetZ);
      gl.uniform1i(U.slot, slot);
      gl.uniform1i(U.stackIdx, i);
      gl.uniform1f(U.imgAspect, layer.aspect > 0 ? layer.aspect : 0.75);
      gl.uniform1i(U.fit, layer.fit === "contain" ? 1 : 0);
      gl.uniform1f(U.halftone, 0.0);
      gl.uniform2f(U.sheetSeed, seedX, seedY);
      gl.uniform1f(U.layerAge, layerAge);

      gl.drawElements(gl.TRIANGLES, grid.indexCount, gl.UNSIGNED_INT, 0);
    }

    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
    gl.disable(gl.DEPTH_TEST);
  }

  return {
    render3D,
    raycastSheetPlane,
  };
}
