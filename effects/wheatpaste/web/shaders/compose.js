import { SURFACE_MICRO_GLSL } from "./surface_micro.js?v=20";

export const VERT_SRC = `#version 300 es
precision highp float;
in vec2 a_pos;
uniform vec2 u_res;
uniform vec2 u_pan;
uniform float u_zoom;
uniform float u_sheetAspect;
out vec2 v_uv;
out vec2 v_docUv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  float viewAspect = u_res.x / max(u_res.y, 1.0);
  float baseH = 0.86;
  float baseW = baseH * u_sheetAspect / viewAspect;
  if (baseW > 0.88) {
    float s = 0.88 / baseW;
    baseW *= s;
    baseH *= s;
  }
  vec2 centered = v_uv - vec2(0.5) - u_pan;
  vec2 norm = centered / (vec2(baseW, baseH) * u_zoom);
  v_docUv = vec2(norm.x + 0.5, 0.5 - norm.y);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

export const FRAG_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;

in vec2 v_uv;
in vec2 v_docUv;
out vec4 fragColor;

uniform vec2 u_res;
uniform vec2 u_pan;
uniform float u_zoom;
uniform float u_sheetAspect;

uniform sampler2DArray u_artArray;     // 5 layer artwork slots (unit 0)
uniform sampler2D u_backdropTex;      // photographic wall backdrop (unit 1)
uniform sampler2D u_blisterTex;       // GPU blister heightfield (unit 11): R=height, G=pinch, B=grit
uniform sampler2D u_normalTex;        // unit 3
uniform sampler2DArray u_tearArray;   // 5 tear mask/bevel slices (unit 4)
uniform sampler2D u_pasteTex;         // unit 5
uniform sampler2D u_creaseTex;        // unit 6
uniform sampler2D u_tideTex;          // unit 7
uniform sampler2D u_noiseTex;         // unit 8
uniform sampler2D u_heightTex;        // unit 9
uniform sampler2D u_fibreStripTex;    // unit 10
uniform sampler2D u_glazeNormalTex;   // photographic brushed glue normals (unit 12)
uniform sampler2D u_glazeHeightTex;   // photographic brushed glue height (unit 13)

uniform int u_backdropMode;           // 0 = plain black BG_LIN, 1 = photographic wall backdrop
uniform float u_backdropAspect;

uniform int u_layerCount;             // 1..5
uniform int u_order[5];               // bottom-to-top GPU slot indices
uniform float u_imgAspects[5];        // indexed by GPU slot 0..4
uniform int u_fits[5];                // indexed by GPU slot 0..4
uniform float u_halftones[5];         // indexed by GPU slot 0..4
uniform float u_vis[5];               // indexed by GPU slot 0..4 (1.0 visible, 0.0 hidden)
uniform vec4 u_transforms[5];         // (posX, posY, scale, rotRad) indexed by GPU slot 0..4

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
uniform float u_wetGlaze;           // 0..1
uniform float u_blisters;           // 0..1
uniform float u_ageing;             // 0..1
uniform float u_seed;
uniform int u_lightMood;            // 0=Overcast, 1=Golden, 2=35mm Flash, 3=Sodium
uniform vec3 u_lightDir;
uniform int u_viewMode;             // 0=Full, 1=Split, 2=Z-Layers, 3=Debug
uniform int u_isolateLayer;         // -1=normal composite, 0..u_layerCount-1=transparent single sheet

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
  if (raw <= 0.002) { fibreN = 0.0; bevelVar = 0.5; return -0.5; }
  if (raw >= 0.998) { fibreN = 0.0; bevelVar = 0.5; return 0.5; }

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

  fibreN = (n1 * 0.36 + n2 * 0.25 + n3 * 0.19 + n4 * 0.12 + n5 * 0.08) - 0.5;
  vec2 bvP = uv * vec2(9.5, 12.5) + warp * 1.2;
  bevelVar = clamp(0.58 * vn(bvP) + 0.42 * vn(rot * bvP * 2.6 + vec2(5.2, 3.1)), 0.0, 1.0);

  float edgeEnv = smoothstep(0.004, 0.22, raw) * (1.0 - smoothstep(0.78, 0.996, raw));
  // Anisotropic MD/CD fracture: vertical MD rips cleaner; horizontal CD rips jagged.
  float jagAmp = mix(0.32, 0.72, crossGrain);
  return (raw + fibreN * jagAmp * edgeEnv) - 0.5;
}

vec2 screenToDocUv(vec2 screenUv, vec2 panOffset) {
  float viewAspect = u_res.x / max(u_res.y, 1.0);
  float baseH = 0.86;
  float baseW = baseH * u_sheetAspect / viewAspect;
  if (baseW > 0.88) {
    float s = 0.88 / baseW;
    baseW *= s;
    baseH *= s;
  }
  vec2 centered = screenUv - vec2(0.5) - panOffset;
  vec2 norm = centered / (vec2(baseW, baseH) * u_zoom);
  return vec2(norm.x + 0.5, 0.5 - norm.y);
}

bool inSheet(vec2 uv) {
  return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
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

float layerEdgeAlpha(vec2 layerUv, vec2 sheetSeed) {
  float eWob = (vn(layerUv * vec2(32.0, 42.0) + sheetSeed * 11.3) - 0.5) * 0.0022;
  float edgeDist = min(min(layerUv.x, 1.0 - layerUv.x), min(layerUv.y, 1.0 - layerUv.y)) + eWob;
  return smoothstep(0.0, 0.0022, edgeDist);
}

float boxSdf(vec2 p) {
  vec2 d = abs(p - 0.5) - 0.5;
  return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}

vec3 applyPerimeterShadow(vec3 belowCol, vec2 canvasUv, int slot, vec4 xf, vec3 L) {
  vec2 layerUv = canvasToLayerUv(canvasUv, xf);
  float distOut = boxSdf(layerUv);
  if (distOut > 0.032 || distOut < -0.015) return belowCol;

  float contact = 1.0 - smoothstep(0.0, 0.007, max(distOut, 0.0));
  float tearHere = texture(u_tearArray, vec3(clamp(layerUv, 0.0, 1.0), float(slot))).r;
  contact *= (1.0 - smoothstep(0.35, 0.65, tearHere));

  float castDist = 0.0045 + 0.0075 * clamp(1.0 - max(L.z, 0.25), 0.0, 1.0);
  vec2 castLayerUv = canvasToLayerUv(canvasUv + vec2(L.x, -L.y) * castDist, xf);
  float castBox = boxSdf(castLayerUv);
  float castTear = texture(u_tearArray, vec3(clamp(castLayerUv, 0.0, 1.0), float(slot))).r;
  float directional = (1.0 - smoothstep(-0.001, 0.013, castBox)) * (1.0 - smoothstep(0.35, 0.65, castTear));

  float outsideMask = smoothstep(-0.0015, 0.0015, distOut);
  float shadowAmt = clamp(max(contact * 0.34, directional * 0.38) * outsideMask, 0.0, 0.48);
  return belowCol * (1.0 - shadowAmt);
}

vec3 evalBackdrop(vec2 canvasUv, vec3 L, vec2 docDx, vec2 docDy) {
  if (u_backdropMode != 1) return BG_LIN;
  vec2 bUv = clamp(fitArtworkUv(canvasUv, u_sheetAspect, max(u_backdropAspect, 0.1), 0), 0.0, 1.0);
  vec3 wall = textureGrad(u_backdropTex, bUv, docDx, docDy).rgb;
  vec2 eps = vec2(0.0022, 0.0022);
  float lC = dot(wall, vec3(0.2126, 0.7152, 0.0722));
  float lR = dot(textureGrad(u_backdropTex, clamp(bUv + vec2(eps.x, 0.0), 0.0, 1.0), docDx, docDy).rgb, vec3(0.2126, 0.7152, 0.0722));
  float lU = dot(textureGrad(u_backdropTex, clamp(bUv - vec2(0.0, eps.y), 0.0, 1.0), docDx, docDy).rgb, vec3(0.2126, 0.7152, 0.0722));
  vec2 wallGrad = vec2(lR - lC, lU - lC) * 1.8;
  vec3 wallN = normalize(vec3(-wallGrad, 1.0));
  float ndotl = max(dot(wallN, L), 0.0) / max(L.z, 0.35);
  float raking = clamp(0.76 + 0.28 * ndotl, 0.62, 1.14);
  return clamp(wall * raking, 0.0, 1.0);
}

// 10-step jittered heightfield raymarch for real directional wrinkle self-shadowing.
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

vec3 shadeLayer(
  vec2 docUv,
  int slot,
  float imgAspect,
  int fitMode,
  float halftoneAmt,
  vec3 stockColLin,
  vec3 L,
  vec2 sheetSeed,
  float layerAge,
  vec2 docDx,
  vec2 docDy
) {
  vec2 misalign; float lapShadow; float lapLip; float inLap;
  evalLapSeams(docUv, u_seamMode, u_lapMm, u_caliperUm, L, misalign, lapShadow, lapLip, inLap);

  vec3 creaseS = texture(u_creaseTex, clamp(docUv, 0.0, 1.0)).rgb;
  vec2 surfUv = docUv * 1.4 + sheetSeed;
  float h0 = textureGrad(u_heightTex, surfUv, docDx * 1.4, docDy * 1.4).r;
  vec3 N = textureGrad(u_normalTex, surfUv, docDx * 1.4, docDy * 1.4).rgb * 2.0 - 1.0;

  // Dedicated GPU blister/air-tunnel heightfield: decouple smooth dome bulge from crisp pinch/grit detail.
  vec2 bUv = clamp(docUv, 0.0, 1.0);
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

  float gAng = fract(sheetSeed.y * 2.71 + u_seed * 0.63) * 6.2831853;
  float gc = cos(gAng);
  float gs = sin(gAng);
  mat2 gRot = mat2(gc, -gs, gs, gc);
  mat2 gRotT = mat2(gc, gs, -gs, gc);
  vec2 glazeOff = sheetSeed * 2.31 + vec2(fract(u_seed * 0.293), fract(u_seed * 0.179));
  vec2 glazeUv = gRot * ((docUv - 0.5) * 1.25) + 0.5 + glazeOff;
  vec2 gDx = gRot * (docDx * 1.25);
  vec2 gDy = gRot * (docDy * 1.25);
  float glazeH = textureGrad(u_glazeHeightTex, glazeUv, gDx, gDy).r;
  vec2 glazeN = gRotT * (textureGrad(u_glazeNormalTex, glazeUv, gDx, gDy).rg * 2.0 - 1.0);

  float lapStiff = mix(1.0, 0.58, inLap);
  vec4 macroT = evalMacroTension(docUv, sheetSeed, u_seed);
  float foldTilt = (creaseS.g - 0.5) * 2.0 * creaseS.r * (0.45 + u_creaseDepth);
  vec2 nTilt = N.xy * (0.20 + u_creaseDepth * 1.15 + creaseS.r * 1.5) * lapStiff
    + vec2(foldTilt * 0.22, foldTilt * 0.85);
  nTilt += macroT.yz * ((0.30 + u_creaseDepth * 0.72) * lapStiff);
  nTilt += domeGrad * (2.0 * u_blisters * lapStiff) + detailGrad * (1.8 * u_blisters * lapStiff);
  nTilt += glazeN.xy * (u_wetGlaze * 0.72 * lapStiff);
  N = normalize(vec3(nTilt, max(N.z, 0.25)));

  float glazeMask = clamp(smoothstep(0.32, 0.78, glazeH) + length(glazeN.xy) * 0.9, 0.0, 1.0) * u_wetGlaze;

  // Smooth dramatic 3D dome UV bulge strictly driven by domeGrad (zero sharp shards).
  vec2 wrinkleDisp = N.xy * (0.0038 * (0.25 + u_creaseDepth) * lapStiff);
  vec2 blisterDisp = vec2(domeGrad.x, -domeGrad.y) * (0.026 * u_blisters * lapStiff);
  vec2 blisterParallax = vec2(L.x, -L.y) * (bH * 0.009 * u_blisters);
  vec2 heightShift = vec2(L.x, -L.y) * ((h0 - 0.5) * 0.0018);
  vec2 artUv = clamp(docUv + misalign - wrinkleDisp - blisterDisp - blisterParallax - heightShift, 0.0, 1.0);
  vec2 uvFit = fitArtworkUv(artUv, u_sheetAspect, imgAspect, fitMode);

  // Low-frequency wood-pulp formation clouding for organic paper warmth variation.
  float cloud = vn(docUv * vec2(5.5, 7.5) + sheetSeed * 3.1) - 0.5;
  vec3 localStock = stockColLin * (1.0 + vec3(0.028, 0.020, -0.012) * cloud);

  vec3 artLin;
  if (uvFit.x < 0.0 || uvFit.x > 1.0 || uvFit.y < 0.0 || uvFit.y > 1.0) {
    artLin = localStock;
  } else {
    float fSlot = float(slot);
    // Sub-millimetre web-press RGB plate misregistration (restrained for clean 400% macro).
    vec2 plateShift = vec2(0.00012, -0.00008) * (0.5 + 0.5 * u_paperGrain + layerAge * 0.45);
    artLin = vec3(
      textureGrad(u_artArray, vec3(clamp(uvFit + plateShift, 0.0, 1.0), fSlot), docDx, docDy).r,
      textureGrad(u_artArray, vec3(uvFit, fSlot), docDx, docDy).g,
      textureGrad(u_artArray, vec3(clamp(uvFit - plateShift, 0.0, 1.0), fSlot), docDx, docDy).b
    );
  }

  float ageAmt = clamp(u_ageing + layerAge * 0.55, 0.0, 1.0);
  float peak = smoothstep(0.45, 0.90, creaseS.r);
  float crackBreak = (peak > 0.005) ? (0.55 + 0.45 * vn(docUv * vec2(95.0, 125.0))) : 0.0;
  float nLen = length(N.xy);
  float chafeScale = u_inkChafe + ageAmt * 0.42;
  float ridgeWear = (nLen > 0.42 && chafeScale > 0.01)
    ? smoothstep(0.42, 0.78, nLen) * vn(docUv * vec2(85.0, 115.0)) * chafeScale * 0.35
    : 0.0;
  float chafe = clamp((peak * crackBreak + bPinch * u_blisters * 0.75) * chafeScale * (0.55 + 0.25 * u_isBlueback) + ridgeWear, 0.0, 1.0);

  vec3 col = applyVelvetyInk(artLin, artUv, u_paperGrain, halftoneAmt, chafe, localStock);

  col = applyStreetAgeing(col, docUv, N, h0, ageAmt, localStock, sheetSeed, u_seed);

  vec3 pasteS = texture(u_pasteTex, clamp(docUv, 0.0, 1.0)).rgb;
  float starchHaze; float starchSheen;
  evalStarchBristles(docUv, pasteS, u_bristleSpacingMm, L, N, starchHaze, starchSheen);

  float cavityAO = 1.0 - clamp(length(N.xy) * 0.28, 0.0, 0.24);
  float jitter = texture(u_noiseTex, v_uv * (u_res / 256.0)).b;
  float hfShadow = evalHeightSelfShadow(surfUv, h0, L, u_creaseDepth * lapStiff, jitter);
  float safeLz = max(L.z, 0.28);
  vec2 bRay = vec2(L.x, -L.y) / safeLz;
  float blisterShadow = 0.0;
  if (u_blisters * lapStiff > 0.01) {
    for (int bi = 1; bi <= 5; bi++) {
      float fbi = float(bi) - 0.35 + jitter * 0.45;
      float sBH = texture(u_blisterTex, clamp(bUv + bRay * (fbi * 0.010), 0.0, 1.0)).r;
      float deltaB = sBH - (bH + fbi * 0.010 * safeLz * 1.45);
      if (deltaB > 0.0) blisterShadow = max(blisterShadow, clamp(deltaB * 3.1 * (1.0 - fbi / 6.2), 0.0, 0.62));
    }
    blisterShadow *= clamp(u_blisters * lapStiff * 1.15, 0.0, 1.0);
  }
  float dirShadow = clamp(max(hfShadow * 0.62, blisterShadow * 0.68), 0.0, 0.78);
  float ndotl = max(dot(N, L), 0.0) / safeLz;
  float ridgeLeeShade = 1.0 - macroT.w * 0.14 * u_creaseDepth * (1.0 - clamp(ndotl, 0.0, 1.0));
  vec3 moodKeyTint; vec3 moodFill; float moodFlash; float moodSpec; float moodVig;
  evalLightMood(u_lightMood, docUv, L, N, moodKeyTint, moodFill, moodFlash, moodSpec, moodVig);
  vec3 keyLight = moodKeyTint * moodFlash * clamp(0.46 + 0.74 * ndotl, 0.28, 1.38) * (1.0 - dirShadow) * ridgeLeeShade;
  vec3 fillLight = moodFill * cavityAO;
  vec3 microGI = localStock * (0.10 * dirShadow * cavityAO);
  col = col * (keyLight * cavityAO + fillLight + microGI);

  // Wet-glue darkening + clearcoat specular + analytical studio IBL + ridge gloss.
  col *= mix(1.0, 0.86, glazeMask);
  float inkDensity = clamp(1.0 - dot(artLin, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
  vec3 V = vec3(0.0, 0.0, 1.0);
  vec3 H = normalize(L + V);
  float ndoth = max(dot(N, H), 0.0);
  float ndotv = max(dot(N, V), 0.0);
  float fresnelSchlick = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
  vec3 iblSpec = evalStudioIBL(reflect(-V, N), mix(0.42, 0.14, glazeMask));
  float ridgeGloss = pow(ndoth, 52.0) * macroT.w * (0.24 + 0.48 * u_wetGlaze) * (0.45 + 0.55 * inkDensity) * moodSpec;
  col += vec3(1.00, 0.99, 0.97) * (pow(ndoth, 18.0) * inkDensity * 0.10 * moodSpec);
  col += vec3(1.00, 0.99, 0.98) * (pow(ndoth, 28.0) * glazeMask * 0.42 * moodSpec + ridgeGloss);
  col += iblSpec * (fresnelSchlick * (glazeMask * 0.55 + inkDensity * 0.16) * moodSpec);

  if (pasteS.r > 0.02) {
    col *= (1.0 - pasteS.r * 0.09);
  }
  col = mix(col, localStock * 0.96, starchHaze * 0.28) + vec3(starchSheen * 0.32);
  col *= (1.0 - lapShadow * 0.72);
  col += localStock * (lapLip * (0.24 + 0.24 * max(L.x + L.y, 0.0)));

  return clamp(applyTideRings(col, docUv, texture(u_tideTex, clamp(docUv, 0.0, 1.0)).rg), 0.0, 1.0);
}

// Composite one torn sheet over belowCol using an already-sampled SDF.
vec4 compositeSheetSdf(
  vec2 docUv,
  int slot,
  float sdf,
  float fN,
  float bVar,
  float velBevel,
  vec3 topCol,
  vec3 belowCol,
  vec3 stockCol,
  vec3 bluebackRev,
  vec3 L
) {
  float glueBond = texture(u_pasteTex, clamp(docUv, 0.0, 1.0)).r;
  float eps = 0.004;
  float fs = float(slot);
  float tC = texture(u_tearArray, vec3(clamp(docUv, 0.0, 1.0), fs)).r;
  float tR = texture(u_tearArray, vec3(clamp(docUv + vec2(eps, 0.0), 0.0, 1.0), fs)).r;
  float tU = texture(u_tearArray, vec3(clamp(docUv + vec2(0.0, eps), 0.0, 1.0), fs)).r;
  vec2 grad = vec2(tR - tC, tU - tC);
  float gLen = length(grad);
  vec2 tearN2 = (gLen > 1e-4) ? (grad / gLen) : vec2(0.0, 1.0);
  vec2 perpT = vec2(-tearN2.y, tearN2.x);

  // Linear physical UV distance clamped smoothly inside the valid tear ramp (zero 2.5mm cliff).
  float slopeUv = max(gLen / eps, 14.0);
  float distUv = (sdf > 1.5 || sdf < -1.5) ? sdf : (sdf / slopeUv);
  float asym = mix(0.35, 1.65, 0.5 + 0.5 * tearN2.y) * mix(0.55, 1.35, bVar);
  float baseUv = mix(0.0005, 0.0115, clamp((u_fibreBevelMm - 0.15) / 2.35, 0.0, 1.0));
  float localBevel = baseUv * asym * mix(0.72, 1.24, velBevel) * mix(0.90, 1.20, glueBond);
  float rampFade = smoothstep(0.94, 0.998, tC);
  if (distUv > 0.0 && distUv < 1.5) distUv = mix(distUv, localBevel, rampFade);

  if (sdf > 0.0) {
    float localH = texture(u_heightTex, docUv * 1.4).r;
    float hBoost = mix(0.84, 1.28, localH);
    float shN; float shBv; float shVb; float shCg;
    float shSdf = sampleTearSlot(docUv - L.xy * ((0.010 + 0.015 * u_tearShadow) * hBoost), slot, shN, shBv, shVb, shCg);
    float shBevel = (0.055 + u_fibreBevelMm * 0.085) * mix(0.32, 1.55, 0.5 + 0.5 * tearN2.y) * mix(0.35, 1.45, shBv) * mix(0.55, 1.35, shVb) * mix(0.85, 1.35, glueBond);
    // Offset dual-contrast drop shadow hugging the outer paper lip.
    float shadow = (1.0 - smoothstep(shBevel * 0.72, shBevel * 0.72 + 0.075 * hBoost, shSdf)) * u_tearShadow * clamp(0.76 * hBoost, 0.42, 0.88);
    vec3 outBelow = belowCol * (1.0 - shadow);

    // Cohesive-Zone glue-coupled pulp scabs inside the exposed cavity.
    if (sdf > localBevel * 0.6) {
      float scabBand = smoothstep(0.42, 0.06, sdf);
      if (scabBand > 0.01) {
        float sc1 = vn(docUv * vec2(26.0, 34.0) + vec2(fs * 5.3, 1.7));
        float sc2 = vn(docUv * vec2(92.0, 118.0) + vec2(sc1 * 3.0));
        float scabThresh = mix(0.76, 0.56, glueBond);
        float scab = smoothstep(scabThresh, scabThresh + 0.16, sc1 * 0.65 + sc2 * 0.35) * scabBand;
        vec3 scabCol = mix(stockCol, bluebackRev, u_isBlueback * 0.22) * (0.88 + 0.14 * sc2) * (1.0 - shadow * 0.5);
        vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
        scabCol += vec3(glueBond * 0.10 * pow(max(H.z, 0.0), 6.0));
        outBelow = mix(outBelow, scabCol, scab * mix(0.40, 0.82, glueBond));
      }
    }

    if (distUv <= localBevel) {
      float t = clamp(distUv / max(localBevel, 0.0005), 0.0, 1.0);
      // 2D Biplanar LOD-0 sampling across the real photographic tear band of torn_fibre_strip.png.
      float vStrip = mix(0.02, 0.98, t);
      vec4 stripH = textureLod(u_fibreStripTex, vec2(docUv.x * 3.2 + fN * 0.16, vStrip), 0.0);
      vec4 stripV = textureLod(u_fibreStripTex, vec2(docUv.y * 4.2 + fN * 0.16, vStrip), 0.0);
      float wH = smoothstep(0.38, 0.62, abs(tearN2.y));
      vec4 strip = mix(stripV, stripH, wH);
      strip.a = mix(stripV.a, stripH.a, wH);

      vec3 edgeCol;
      float edgeAlpha;
      evalTornFibreDeckle(
        docUv,
        tearN2,
        perpT,
        t,
        fN,
        vec3(0.0, 0.0, 1.0),
        0.0,
        topCol,
        stockCol,
        bluebackRev,
        u_isBlueback,
        L,
        vec3(0.0, 0.0, 1.0),
        strip,
        edgeCol,
        edgeAlpha
      );
      return vec4(mix(outBelow, edgeCol, edgeAlpha), edgeAlpha > 0.48 ? 1.0 : 0.0);
    }
    return vec4(outBelow, 0.0);
  }
  if (sdf > -0.065) {
    float rim = smoothstep(-0.065, -0.008, sdf) * (1.0 - smoothstep(-0.008, 0.0, sdf) * 0.15);
    float edgeLight = clamp(dot(-tearN2, L.xy), -1.0, 1.0);
    float pucker = sin(dot(docUv, perpT) * 140.0 + fN * 5.0) * rim * 0.032;
    float curlCatch = pow(rim, 2.0) * max(edgeLight, 0.0) * 0.14;
    float rimShade = 1.0 + rim * clamp(edgeLight * 0.18, -0.10, 0.16) + pucker + curlCatch;
    return vec4(clamp(topCol * rimShade, 0.0, 1.0), 1.0);
  }
  return vec4(topCol, 1.0);
}

// Composite one torn sheet over belowCol (returns alpha=1 inside surviving paper/bevel).
vec4 compositeSheet(
  vec2 docUv,
  int slot,
  vec3 topCol,
  vec3 belowCol,
  vec3 stockCol,
  vec3 bluebackRev,
  vec3 L
) {
  float fN; float bVar; float vBv; float cg;
  float sdf = sampleTearSlot(docUv, slot, fN, bVar, vBv, cg);
  return compositeSheetSdf(docUv, slot, sdf, fN, bVar, vBv, topCol, belowCol, stockCol, bluebackRev, L);
}

vec2 layerSeedFor(int slot) {
  float fs = float(slot);
  return vec2(fract(fs * 0.37 + u_seed * 0.13), fract(fs * 0.19 + u_seed * 0.29));
}

float layerAgeFor(int stackIdx, int count) {
  return (count > 1) ? (1.0 - float(stackIdx) / float(count - 1)) * 0.72 : 0.0;
}

vec3 debugHue(int idx) {
  if (idx == 0) return srgbToLin(vec3(0.918, 0.702, 0.031)); // Amber
  if (idx == 1) return srgbToLin(vec3(0.863, 0.149, 0.149)); // Signal Red
  if (idx == 2) return srgbToLin(vec3(0.145, 0.388, 0.922)); // Cobalt
  if (idx == 3) return srgbToLin(vec3(0.063, 0.725, 0.506)); // Emerald
  return srgbToLin(vec3(0.545, 0.361, 0.965));               // Violet
}

void main() {
  vec2 docDx = dFdx(v_docUv);
  vec2 docDy = dFdy(v_docUv);
  bool nearSheet = v_docUv.x >= -0.004 && v_docUv.x <= 1.004 && v_docUv.y >= -0.004 && v_docUv.y <= 1.004;
  if (u_viewMode != 2 && !nearSheet) {
    fragColor = (u_isolateLayer >= 0) ? vec4(0.0) : vec4(0.031, 0.031, 0.035, 1.0);
    return;
  }

  int count = clamp(u_layerCount, 1, 5);
  vec3 L = normalize(u_lightDir);
  vec3 bgCol = (u_backdropMode == 1 && (u_viewMode != 2 || inSheet(v_docUv)))
    ? evalBackdrop(v_docUv, L, docDx, docDy)
    : BG_LIN;
  vec3 stockCol = mix(STOCK_NEWS_LIN, STOCK_BB_LIN, u_isBlueback);
  vec3 bluebackRev = BB_REV_LIN;
  vec2 docUv = v_docUv;

  // Exploded Z-Layers view: bottom-to-top stack.
  if (u_viewMode == 2 && u_isolateLayer < 0) {
    vec3 col = bgCol;
    float midIdx = 0.5 * float(max(count - 1, 0));
    float zStep = (count <= 3) ? 0.15 : (0.34 / float(count - 1));
    for (int i = 0; i < 5; i++) {
      if (i >= count) break;
      int slot = clamp(u_order[i], 0, 4);
      if (u_vis[slot] <= 0.5) continue;
      vec2 zOff = vec2(zStep, -zStep * 0.2667) * (float(i) - midIdx);
      vec2 uvI = screenToDocUv(v_uv, u_pan + zOff);
      vec4 xf = u_transforms[slot];
      vec2 layerUv = canvasToLayerUv(uvI, xf);
      if (!inSheet(layerUv)) continue;
      vec2 lDx = transformDocDeriv(docDx, xf);
      vec2 lDy = transformDocDeriv(docDy, xf);
      vec3 L_layer = transformLightToLayer(L, xf);
      vec3 cI = shadeLayer(
        layerUv,
        slot,
        u_imgAspects[slot],
        u_fits[slot],
        u_halftones[slot],
        stockCol,
        L_layer,
        layerSeedFor(slot),
        layerAgeFor(i, count),
        lDx,
        lDy
      );
      vec4 mI = compositeSheet(layerUv, slot, cI, col, stockCol, bluebackRev, L_layer);
      float eAlpha = layerEdgeAlpha(layerUv, layerSeedFor(slot));
      if (mI.a > 0.5) col = mix(col, mI.rgb, eAlpha);
    }
    fragColor = vec4(linToSrgb(clamp(col, 0.0, 1.0)), 1.0);
    return;
  }

  if (!inSheet(docUv)) {
    fragColor = (u_isolateLayer >= 0) ? vec4(0.0) : vec4(linToSrgb(bgCol), 1.0);
    return;
  }

  // Transparent single-sheet isolation for Export Layers (0..u_layerCount-1 bottom-to-top).
  if (u_isolateLayer >= 0) {
    if (u_isolateLayer >= count) {
      fragColor = vec4(0.0);
      return;
    }
    int isoSlot = 0;
    for (int i = 0; i < 5; i++) {
      if (i == u_isolateLayer) {
        isoSlot = clamp(u_order[i], 0, 4);
        break;
      }
    }
    if (u_vis[isoSlot] <= 0.5) {
      fragColor = vec4(0.0);
      return;
    }
    vec4 xf = u_transforms[isoSlot];
    vec2 layerUv = canvasToLayerUv(docUv, xf);
    if (!inSheet(layerUv)) {
      fragColor = vec4(0.0);
      return;
    }
    vec2 lDx = transformDocDeriv(docDx, xf);
    vec2 lDy = transformDocDeriv(docDy, xf);
    vec3 L_layer = transformLightToLayer(L, xf);
    vec3 cIso = shadeLayer(
      layerUv,
      isoSlot,
      u_imgAspects[isoSlot],
      u_fits[isoSlot],
      u_halftones[isoSlot],
      stockCol,
      L_layer,
      layerSeedFor(isoSlot),
      layerAgeFor(u_isolateLayer, count),
      lDx,
      lDy
    );
    vec4 mIso = compositeSheet(layerUv, isoSlot, cIso, vec3(0.0), stockCol, bluebackRev, L_layer);
    float eAlpha = layerEdgeAlpha(layerUv, layerSeedFor(isoSlot));
    fragColor = vec4(linToSrgb(clamp(mIso.rgb, 0.0, 1.0)), mIso.a * eAlpha);
    return;
  }

  // Split view: left half flat original visible sheets.
  if (u_viewMode == 1 && v_uv.x < 0.5) {
    vec3 flatCol = bgCol;
    for (int i = 0; i < 5; i++) {
      if (i >= count) break;
      int s = clamp(u_order[i], 0, 4);
      if (u_vis[s] <= 0.5) continue;
      vec4 xf = u_transforms[s];
      vec2 layerUv = canvasToLayerUv(docUv, xf);
      if (!inSheet(layerUv)) continue;
      vec2 lDx = transformDocDeriv(docDx, xf);
      vec2 lDy = transformDocDeriv(docDy, xf);
      vec2 uvFit = fitArtworkUv(layerUv, u_sheetAspect, u_imgAspects[s], u_fits[s]);
      vec3 sheetFlat = stockCol;
      if (uvFit.x >= 0.0 && uvFit.x <= 1.0 && uvFit.y >= 0.0 && uvFit.y <= 1.0) {
        sheetFlat = textureGrad(u_artArray, vec3(uvFit, float(s)), lDx, lDy).rgb;
      }
      float eAlpha = layerEdgeAlpha(layerUv, layerSeedFor(s));
      flatCol = mix(flatCol, sheetFlat, eAlpha);
    }
    if (abs(v_uv.x - 0.5) < (1.5 / u_res.x)) flatCol = srgbToLin(vec3(0.88, 0.21, 0.11));
    fragColor = vec4(linToSrgb(clamp(flatCol, 0.0, 1.0)), 1.0);
    return;
  }

  // Debug block-colour layer view: 5 distinct hues expose tear/bevel/alpha artifacts instantly.
  if (u_viewMode == 3 && u_isolateLayer < 0) {
    vec3 dbgCol = bgCol;
    for (int i = 0; i < 5; i++) {
      if (i >= count) break;
      int slot = clamp(u_order[i], 0, 4);
      if (u_vis[slot] <= 0.5) continue;
      vec4 xf = u_transforms[slot];
      dbgCol = applyPerimeterShadow(dbgCol, docUv, slot, xf, L);
      vec2 layerUv = canvasToLayerUv(docUv, xf);
      if (!inSheet(layerUv)) continue;
      vec3 L_layer = transformLightToLayer(L, xf);
      vec4 mD = compositeSheet(layerUv, slot, debugHue(i), dbgCol, stockCol, bluebackRev, L_layer);
      float eAlpha = layerEdgeAlpha(layerUv, layerSeedFor(slot));
      dbgCol = mix(dbgCol, mD.rgb, eAlpha);
    }
    fragColor = vec4(linToSrgb(clamp(dbgCol, 0.0, 1.0)), 1.0);
    return;
  }

  // Full 1..5 layer bottom-to-top composite.
  vec3 col = bgCol;
  bool hasBelow = false;

  for (int i = 0; i < 5; i++) {
    if (i >= count) break;
    int slot = clamp(u_order[i], 0, 4);
    if (u_vis[slot] <= 0.5) continue;

    vec4 xf = u_transforms[slot];
    col = applyPerimeterShadow(col, docUv, slot, xf, L);

    vec2 layerUv = canvasToLayerUv(docUv, xf);
    if (!inSheet(layerUv)) continue;

    vec2 lDx = transformDocDeriv(docDx, xf);
    vec2 lDy = transformDocDeriv(docDy, xf);
    vec3 L_layer = transformLightToLayer(L, xf);
    vec2 sSeed = layerSeedFor(slot);

    float localWet = clamp(u_dampness + texture(u_tideTex, clamp(layerUv, 0.0, 1.0)).r * 0.55, 0.0, 1.0);
    float showT = evalDampShowThrough(localWet, u_caliperUm, u_isBlueback);

    float fN; float bVar; float vBv; float cg;
    float sdf = sampleTearSlot(layerUv, slot, fN, bVar, vBv, cg);
    vec3 cLayer = shadeLayer(
      layerUv,
      slot,
      u_imgAspects[slot],
      u_fits[slot],
      u_halftones[slot],
      stockCol,
      L_layer,
      sSeed,
      layerAgeFor(i, count),
      lDx,
      lDy
    );
    if (hasBelow && showT > 0.005) {
      cLayer = mix(cLayer, cLayer * (0.64 + 0.36 * col), showT * 0.52);
    }
    vec4 mLayer = compositeSheetSdf(layerUv, slot, sdf, fN, bVar, vBv, cLayer, col, stockCol, bluebackRev, L_layer);

    // Sub-millimetre hand-trimmed outer poster edge & perimeter drying-lift rim.
    float eWob = (vn(layerUv * vec2(32.0, 42.0) + sSeed * 11.3) - 0.5) * 0.0022;
    float edgeDist = min(min(layerUv.x, 1.0 - layerUv.x), min(layerUv.y, 1.0 - layerUv.y)) + eWob;
    float edgeAlpha = smoothstep(0.0, 0.0022, edgeDist);
    float liftBand = 1.0 - smoothstep(0.0, 0.016, max(edgeDist, 0.0));
    vec2 edgeNormal = vec2(
      step(0.984, layerUv.x) - step(layerUv.x, 0.016),
      step(0.984, layerUv.y) - step(layerUv.y, 0.016)
    );
    float cR = cos(xf.w);
    float sR = sin(xf.w);
    vec2 canvasEdgeN = mat2(cR, -sR, sR, cR) * edgeNormal;
    float liftShade = 1.0 + liftBand * clamp(dot(-canvasEdgeN, L.xy) * 0.16, -0.10, 0.14);

    vec3 shadedTop = mix(mLayer.rgb, clamp(mLayer.rgb * liftShade, 0.0, 1.0), mLayer.a);
    col = mix(col, shadedTop, edgeAlpha);
    if (edgeAlpha > 0.05) hasBelow = true;
  }

  if (u_viewMode == 1 && abs(v_uv.x - 0.5) < (1.5 / u_res.x)) {
    col = srgbToLin(vec3(0.88, 0.21, 0.11));
  }

  // Photographic soft-shoulder highlight roll-off to preserve paper tooth on bright crests.
  vec3 hiRoll = col / (1.0 + max(col - vec3(0.84), vec3(0.0)) * 0.55);

  fragColor = vec4(linToSrgb(clamp(hiRoll, 0.0, 1.0)), 1.0);
}
`;
