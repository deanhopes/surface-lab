export const SURFACE_MICRO_GLSL = /* glsl */ `
const vec2 SM_SHEET_MM = vec2(420.0, 560.0);

float _sm_hash21(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 34.53);
  return fract(p.x * p.y);
}

float _sm_vnoise(vec2 p) {
  return texture(u_noiseTex, (p + 0.5) / 256.0).r;
}

float _sm_fbm2(vec2 p) {
  float v = 0.0;
  float a = 0.52;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * _sm_vnoise(p);
    p = rot * p * 2.13 + vec2(2.3, 7.9);
    a *= 0.48;
  }
  return v;
}

float _sm_luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float _sm_halftoneChannel(vec2 mm, float valLin, float angleRad, float pitchMm) {
  float ca = cos(angleRad);
  float sa = sin(angleRad);
  mat2 rot = mat2(ca, -sa, sa, ca);
  vec2 st = rot * (mm / max(pitchMm, 0.25));

  // Continuous cosine lattice avoids fract() derivative spikes in fwidth().
  float screenField = 0.5 + 0.25 * (cos(6.2831853 * st.x) + cos(6.2831853 * st.y));
  float inkCov = clamp(1.0 - clamp(valLin, 0.0, 1.0), 0.0, 1.0);
  float thresh = 1.0 - inkCov;

  float aa = max(fwidth(screenField), 0.002);
  float edgeLo = thresh - aa;
  float edgeHi = thresh + aa;
  float dotMask = smoothstep(edgeLo, max(edgeHi, edgeLo + 1e-4), screenField);

  // Sub-pixel attenuation smoothly collapses unresolved screens to exact tone.
  float subpixelFade = smoothstep(0.18, 0.55, aa);
  float effCov = mix(dotMask, inkCov, subpixelFade);
  return 1.0 - effCov;
}

vec2 fitArtworkUv(vec2 docUv, float docAspect, float imgAspect, int fitMode) {
  float dAsp = max(docAspect, 1e-4);
  float iAsp = max(imgAspect, 1e-4);
  vec2 centered = docUv - 0.5;
  vec2 scale = vec2(1.0);

  if (fitMode == 1) {
    // Contain: fit full image inside sheet while locking physical aspect ratio.
    if (dAsp < iAsp) {
      scale = vec2(1.0, iAsp / dAsp);
    } else {
      scale = vec2(dAsp / iAsp, 1.0);
    }
  } else {
    // Cover: fill sheet edge-to-edge with zero stretching.
    if (dAsp < iAsp) {
      scale = vec2(dAsp / iAsp, 1.0);
    } else {
      scale = vec2(1.0, iAsp / dAsp);
    }
  }

  return 0.5 + centered * scale;
}

void evalLapSeams(
  vec2 docUv,
  int seamMode,
  float lapMm,
  float caliperUm,
  vec3 L,
  out vec2 misalign,
  out float lapShadow,
  out float lapLip,
  out float inLap
) {
  misalign = vec2(0.0);
  lapShadow = 0.0;
  lapLip = 0.0;
  inLap = 0.0;
  if (seamMode <= 0) {
    return;
  }

  vec2 grid = vec2(2.0, 1.0);
  if (seamMode == 2) {
    grid = vec2(2.0, 2.0);
  } else if (seamMode >= 3) {
    grid = vec2(3.0, 2.0);
  }

  vec2 docMm = docUv * SM_SHEET_MM;
  float lapW = max(lapMm, 0.5);
  float hMm = clamp(caliperUm, 40.0, 250.0) * 0.001;
  float hScale = clamp(hMm / 0.115, 0.55, 1.85);

  vec3 lightN = normalize(L + vec3(0.0, 0.0, 1e-4));
  float lz = max(lightN.z, 0.22);

  vec2 panelId = vec2(0.0);
  float shadowAcc = 0.0;
  float lipAcc = 0.0;
  float lapAcc = 0.0;

  // Vertical seams: right panel (dx >= 0) overlaps left panel across [0, lapW].
  for (int i = 1; i <= 2; i++) {
    if (float(i) < grid.x - 0.5) {
      float xSeam0 = (float(i) / grid.x) * SM_SHEET_MM.x;
      float wobbleX = (_sm_vnoise(vec2(docMm.y * 0.045, float(i) * 13.7)) - 0.5) * 0.34;
      float xSeam = xSeam0 + wobbleX;
      float dx = docMm.x - xSeam;

      if (dx >= 0.0) {
        panelId.x += 1.0;
      }

      float leftOfEdge = 1.0 - smoothstep(-0.08, 0.05, dx);
      float dShadow = max(-dx, 0.0);
      float castLenX = hMm * max(lightN.x, 0.0) / lz;
      float castMaskX = 1.0 - smoothstep(0.0, max(castLenX + 0.22, 0.14), dShadow);
      float dirWeightX = smoothstep(-0.08, 0.26, lightN.x);
      float aoX = 1.0 - smoothstep(0.0, 0.26, dShadow);

      float seamShX = max(castMaskX * dirWeightX * 0.56, aoX * 0.26) * leftOfEdge * hScale;

      // Subtle embossed ridge where the buried lower sheet ends at dx = lapW.
      float bDx = (dx - lapW) / 0.42;
      float buriedX = exp(-(bDx * bDx)) * (0.08 + 0.06 * abs(lightN.x)) * hScale;
      shadowAcc = max(shadowAcc, clamp(seamShX + buriedX, 0.0, 0.78));

      // Squeezed wheatpaste lip along the exposed step edge + paper-thickness catchlight.
      float pasteLipX = 0.0;
      if (dx > -1.65 && dx < 0.25) {
        float beadN = _sm_fbm2(vec2(docMm.y * 0.24, float(i) * 7.3)) * 0.68
                    + _sm_vnoise(vec2(docMm.y * 0.92, float(i) * 3.1)) * 0.32;
        float lipW = 0.42 + 1.15 * beadN;
        float lipLeft = 1.0 - smoothstep(0.0, lipW, dShadow);
        float lipRight = 1.0 - smoothstep(0.0, 0.22, max(dx, 0.0));
        pasteLipX = lipLeft * lipRight * smoothstep(0.28, 0.66, beadN) * 0.42;
      }
      float cDx = dx / 0.11;
      float cutCatchX = exp(-(cDx * cDx)) * clamp(-lightN.x, 0.0, 1.0) * 0.34 * hScale;
      lipAcc = max(lipAcc, clamp(pasteLipX + cutCatchX, 0.0, 0.65));

      float bandX = smoothstep(-0.05, 0.09, dx) * (1.0 - smoothstep(max(lapW - 0.25, 0.05), lapW + 0.25, dx));
      lapAcc = max(lapAcc, bandX);
    }
  }

  // Horizontal seams (shingle lap): upper panel (dy >= 0) overlaps lower panel across [0, lapW].
  if (grid.y > 1.5) {
    float ySeam0 = (1.0 / grid.y) * SM_SHEET_MM.y;
    float wobbleY = (_sm_vnoise(vec2(docMm.x * 0.045, 29.1)) - 0.5) * 0.34;
    float ySeam = ySeam0 + wobbleY;
    float dy = docMm.y - ySeam;

    if (dy >= 0.0) {
      panelId.y += 1.0;
    }

    float belowEdge = 1.0 - smoothstep(-0.08, 0.05, dy);
    float dShadowY = max(-dy, 0.0);
    float castLenY = hMm * max(lightN.y, 0.0) / lz;
    float castMaskY = 1.0 - smoothstep(0.0, max(castLenY + 0.22, 0.14), dShadowY);
    float dirWeightY = smoothstep(-0.08, 0.26, lightN.y);
    float aoY = 1.0 - smoothstep(0.0, 0.26, dShadowY);

    float seamShY = max(castMaskY * dirWeightY * 0.56, aoY * 0.26) * belowEdge * hScale;
    float bDy = (dy - lapW) / 0.42;
    float buriedY = exp(-(bDy * bDy)) * (0.08 + 0.06 * abs(lightN.y)) * hScale;
    shadowAcc = clamp(1.0 - (1.0 - shadowAcc) * (1.0 - clamp(seamShY + buriedY, 0.0, 0.78)), 0.0, 0.84);

    float pasteLipY = 0.0;
    if (dy > -1.65 && dy < 0.25) {
      float beadNY = _sm_fbm2(vec2(docMm.x * 0.24, 17.9)) * 0.68
                   + _sm_vnoise(vec2(docMm.x * 0.92, 9.4)) * 0.32;
      float lipWY = 0.42 + 1.15 * beadNY;
      float lipBelow = 1.0 - smoothstep(0.0, lipWY, dShadowY);
      float lipAbove = 1.0 - smoothstep(0.0, 0.22, max(dy, 0.0));
      pasteLipY = lipBelow * lipAbove * smoothstep(0.28, 0.66, beadNY) * 0.42;
    }
    float cDy = dy / 0.11;
    float cutCatchY = exp(-(cDy * cDy)) * clamp(-lightN.y, 0.0, 1.0) * 0.34 * hScale;
    lipAcc = max(lipAcc, clamp(pasteLipY + cutCatchY, 0.0, 0.65));

    float bandY = smoothstep(-0.05, 0.09, dy) * (1.0 - smoothstep(max(lapW - 0.25, 0.05), lapW + 0.25, dy));
    lapAcc = max(lapAcc, bandY);
  }

  vec2 panelOffsetMm = (vec2(
    _sm_hash21(panelId + vec2(3.1, 1.7)),
    _sm_hash21(panelId + vec2(7.7, 5.3))
  ) - 0.5) * 1.8;

  misalign = panelOffsetMm / SM_SHEET_MM;
  lapShadow = shadowAcc;
  lapLip = lipAcc;
  inLap = lapAcc;
}

vec3 applyVelvetyInk(
  vec3 artLin,
  vec2 docUv,
  float paperGrain,
  float halftoneAmt,
  float inkCrack,
  vec3 stockColLin
) {
  vec2 mm = docUv * SM_SHEET_MM;
  float grainAmt = clamp(paperGrain, 0.0, 1.5);
  vec3 art = clamp(artLin, 0.0, 1.0);

  // Optional fwidth-antialiased offset halftone: monochrome 45° on B&W ink, RGB rosette only on chromatic pixels.
  if (halftoneAmt > 0.01) {
    float pitchMm = 0.92;
    float chroma = max(max(art.r, art.g), art.b) - min(min(art.r, art.g), art.b);
    float monoDot = _sm_halftoneChannel(mm, _sm_luma(art), 0.7853982, pitchMm);
    vec3 screened = vec3(monoDot);
    if (chroma > 0.04) {
      vec3 rgbRosette = vec3(
        _sm_halftoneChannel(mm, art.r, 0.2617994, pitchMm), // 15 deg
        _sm_halftoneChannel(mm, art.g, 1.3089969, pitchMm), // 75 deg
        _sm_halftoneChannel(mm, art.b, 0.7853982, pitchMm)  // 45 deg
      );
      screened = mix(screened, rgbRosette, smoothstep(0.04, 0.22, chroma));
    }
    art = mix(art, screened, clamp(halftoneAmt, 0.0, 1.0));
  }

  // Fibre-scale ink uptake variation in physical mm coordinates.
  float formation = _sm_vnoise(mm * 0.34);
  float fibreIso = _sm_vnoise(mm * 3.85 + vec2(4.2, 1.9));
  float fibreAniso = _sm_vnoise(mm * vec2(2.1, 6.4) + vec2(11.3, 5.7));
  float fibreField = mix(fibreIso, fibreAniso, 0.45);
  float uptake = 1.0 + (formation - 0.5) * 0.12 * grainAmt + (fibreField - 0.5) * 0.18 * grainAmt;

  // Paper substrate filters ink reflectance; ink coverage modulates uptake.
  float inkLoad = clamp(1.0 - _sm_luma(art), 0.0, 1.0);
  vec3 inked = art * mix(vec3(1.0), stockColLin, 0.92);
  vec3 uptakeTint = inked * mix(1.0, clamp(uptake, 0.78, 1.22), 0.25 + 0.75 * inkLoad);

  // Velvety uncoated matte blacks: natural paper-tooth scatter floor (never crushed #000).
  vec3 velvetFloor = stockColLin * (0.011 + 0.006 * fibreField * grainAmt);
  vec3 col = velvetFloor + uptakeTint * (1.0 - velvetFloor);

  // Rare unprinted micro-pinholes (dual-channel single LUT fetch).
  vec2 pin = texture(u_noiseTex, (mm * 5.2 + 0.5) / 256.0).gb;
  float pinField = pin.x * pin.y;
  float pinhole = smoothstep(0.80, 0.90, pinField) * inkLoad * (0.25 + 0.75 * clamp(grainAmt, 0.0, 1.0));
  col = mix(col, stockColLin, clamp(pinhole, 0.0, 0.85));

  // Recycled-newsprint wood-pulp shives (sparse warm bark/lignin flecks).
  vec2 shive = texture(u_noiseTex, (mm * 2.8 + 0.5) / 256.0).ra;
  float shiveMask = smoothstep(0.92, 0.985, shive.x * shive.y) * (1.0 - inkLoad * 0.72);
  col = mix(col, stockColLin * vec3(0.58, 0.52, 0.44), shiveMask * 0.42 * clamp(grainAmt, 0.0, 1.0));

  // White-core crease micro-cracking along sharp folds.
  float crackClamped = clamp(inkCrack, 0.0, 1.0);
  float crackBreak = clamp(crackClamped * (0.76 + 0.48 * _sm_vnoise(mm * 4.6 + vec2(3.7, 9.1))), 0.0, 1.0);
  float crackMix = mix(crackClamped, crackBreak, 0.55 * (1.0 - crackClamped));
  col = mix(col, stockColLin, clamp(crackMix, 0.0, 1.0));

  return clamp(col, 0.0, 1.0);
}

float evalDampShowThrough(float wetness, float caliperUm, float isBlueback) {
  float w = clamp(wetness, 0.0, 1.0);
  float thickness = clamp(caliperUm, 40.0, 300.0) / 100.0;

  // Starch/water fills air-cellulose pores, lowering internal scattering sigma(wetness).
  float sigma = mix(4.8, 0.78, pow(max(w, 1e-5), 0.80));

  // Intact 115gsm_blueback barrier coating strongly blocks reverse show-through.
  if (isBlueback > 0.5) {
    sigma += 3.05;
  }

  return clamp(exp(-sigma * thickness), 0.0, 1.0);
}

vec3 applyTideRings(vec3 colLin, vec2 docUv, vec2 tideSample) {
  float interior = clamp(tideSample.r, 0.0, 1.0);
  float rimRaw = clamp(tideSample.g, 0.0, 1.0);
  if (interior <= 0.001 && rimRaw <= 0.001) {
    return colLin;
  }

  vec2 mm = docUv * SM_SHEET_MM;
  float fibreBreak = _sm_fbm2(mm * 0.52) * 0.65 + _sm_vnoise(mm * 2.75) * 0.35;

  // Broken nested ochre-grey capillary evaporation fronts.
  float brokenGate = smoothstep(0.24, 0.72, fibreBreak + rimRaw * 0.32);
  float nestedWave = 0.55 + 0.45 * sin(rimRaw * 18.84955 + fibreBreak * 5.4);
  float interiorClear = 1.0 - smoothstep(0.42, 0.95, interior) * 0.72;
  float rimMask = clamp(rimRaw * brokenGate * mix(0.62, 1.0, nestedWave) * interiorClear, 0.0, 1.0);

  // Cleaner washed interior tint vs darker ochre-grey capillary deposit rim.
  vec3 cleanInteriorTint = vec3(0.96, 0.94, 0.90);
  vec3 ochreGreyRimTint = vec3(0.52, 0.44, 0.33);

  vec3 outCol = colLin * mix(vec3(1.0), cleanInteriorTint, interior * 0.24 * (1.0 - rimMask));
  outCol *= mix(vec3(1.0), ochreGreyRimTint, rimMask * 0.84);

  return clamp(outCol, 0.0, 1.0);
}

void evalStarchBristles(
  vec2 docUv,
  vec3 pasteSample,
  float bristleSpacingMm,
  vec3 L,
  inout vec3 N,
  out float starchHaze,
  out float starchSheen
) {
  starchHaze = 0.0;
  starchSheen = 0.0;

  float deposit = clamp(pasteSample.r, 0.0, 1.0);
  if (deposit <= 0.005) {
    return;
  }

  // Decode swept brush direction (handles both [0,1]-encoded and [-1,1] cos/sin).
  vec2 rawGb = pasteSample.gb;
  bool isSigned = (min(rawGb.x, rawGb.y) < -0.02)
    || (abs(length(rawGb) - 1.0) < 0.02 && abs(length(rawGb - 0.5) - 0.5) > 0.08);
  vec2 dir = isSigned ? rawGb : (rawGb * 2.0 - 1.0);
  float dirLen = length(dir);
  vec2 strokeDir = (dirLen > 1e-3) ? (dir / dirLen) : vec2(1.0, 0.0);
  vec2 crossDir = vec2(-strokeDir.y, strokeDir.x);

  vec2 mm = docUv * SM_SHEET_MM;
  float alongMm = dot(mm, strokeDir);
  float acrossMm = dot(mm, crossDir);

  float clusterSpacing = clamp(bristleSpacingMm, 0.3, 2.0);
  float microPitch = clamp(clusterSpacing * 0.14, 0.05, 0.20); // 50-200 um channels

  float wander = (_sm_vnoise(vec2(alongMm * 0.08, acrossMm * 0.45)) - 0.5) * (0.28 * clusterSpacing);
  float uCluster = (acrossMm + wander) / clusterSpacing;
  float uMicro = (acrossMm + wander * 1.35) / microPitch;

  float clusterId = floor(uCluster);
  float microId = floor(uMicro);

  // Intermittent skips along the brush sweep.
  float skipC = _sm_vnoise(vec2(alongMm * 0.14, clusterId * 1.37 + 4.1));
  float skipM = _sm_vnoise(vec2(alongMm * 0.38, microId * 0.73 + 9.7));
  float clusterGate = smoothstep(0.28, 0.62, skipC + deposit * 0.25);
  float microGate = smoothstep(0.32, 0.68, skipM + deposit * 0.20);

  // Anti-alias sub-pixel bristle frequencies via fwidth().
  float fwC = max(fwidth(uCluster), 0.001);
  float visC = 1.0 - smoothstep(0.35, 0.85, fwC);
  float fwM = max(fwidth(uMicro), 0.001);
  float visM = 1.0 - smoothstep(0.25, 0.70, fwM);

  float jitterC = (_sm_hash21(vec2(clusterId, 3.7)) - 0.5) * 1.2;
  float phaseC = 6.2831853 * uCluster + jitterC;
  float phaseM = 6.2831853 * uMicro + (_sm_hash21(vec2(microId, 8.3)) - 0.5) * 0.9;

  float dCluster = cos(phaseC) * (6.2831853 / clusterSpacing) * clusterGate * visC;
  float dMicro = cos(phaseM) * (6.2831853 / microPitch) * microGate * visM;

  float skipSlope = (_sm_vnoise(vec2((alongMm + 0.5) * 0.14, clusterId * 1.37 + 4.1)) - skipC) * 0.012;
  float acrossSlope = (dCluster * 0.042 + dMicro * 0.014) * deposit;
  vec2 slopeXY = crossDir * acrossSlope + strokeDir * (skipSlope * deposit);

  vec3 nBase = (length(N) > 1e-4) ? normalize(N) : vec3(0.0, 0.0, 1.0);
  N = normalize(vec3(nBase.xy - slopeXY, max(nBase.z, 0.22)));

  // Subtle matte haze and restrained grazing sheen ONLY in dense starch deposits.
  float dense = smoothstep(0.45, 0.88, deposit);
  float ridgePeak = 0.5 + 0.5 * sin(phaseC);
  starchHaze = dense * (0.035 + 0.075 * ridgePeak) * (0.60 + 0.40 * clusterGate);

  vec3 lightN = normalize(L + vec3(0.0, 0.0, 1e-4));
  vec3 H = normalize(lightN + vec3(0.0, 0.0, 1.0));
  float ndoth = max(dot(N, H), 0.0);
  float grazing = smoothstep(0.15, 0.78, 1.0 - clamp(lightN.z, 0.0, 1.0));
  starchSheen = dense * grazing * pow(max(ndoth, 1e-4), 10.0) * (0.025 + 0.065 * clusterGate);
}

// Physical outdoor street-poster ageing: UV sun-bleaching, rain runoff, street grime,
// crisp crest abrasion, foxing speckles, and broken capillary tide rings.
vec3 applyStreetAgeing(
  vec3 col,
  vec2 docUv,
  vec3 N,
  float h0,
  float ageAmt,
  vec3 localStock,
  vec2 sheetSeed,
  float seed
) {
  float a = clamp(ageAmt, 0.0, 1.0);
  if (a <= 0.005) return col;

  vec2 sOff = sheetSeed * 5.7 + vec2(fract(seed * 0.17), fract(seed * 0.31)) * 4.0;
  float luma = _sm_luma(col);

  // 1. UV sun-bleaching: chromatic ink fades fast, blacks lift to chalky charcoal,
  //    subtle lignin warming hits ONLY bright paper highlights (never muddy sepia wash).
  float chroma = max(max(col.r, col.g), col.b) - min(min(col.r, col.g), col.b);
  float bleachPatch = 0.65 + 0.35 * _sm_fbm2(docUv * vec2(4.2, 5.6) + sOff);
  float desat = clamp(a * (0.28 + chroma * 0.85) * bleachPatch, 0.0, 0.78);
  vec3 outCol = mix(col, vec3(luma), desat);
  // Chalky charcoal black lift (strongest on dark ink).
  float darkMask = 1.0 - smoothstep(0.02, 0.38, luma);
  outCol = mix(outCol, outCol + vec3(0.048, 0.046, 0.044), darkMask * a * 0.62 * bleachPatch);
  // Subtle newsprint lignin warming strictly on unprinted paper highlights.
  float paperMask = smoothstep(0.55, 0.92, luma);
  outCol *= mix(vec3(1.0), vec3(0.97, 0.92, 0.81), paperMask * a * 0.58);

  // 2. Gravity rainwater runoff streaks + bottom/outer-edge street splash grime.
  float sWide = _sm_vnoise(vec2(docUv.x * 26.0 + sOff.x, docUv.y * 2.2 + sOff.y));
  float sFine = _sm_vnoise(vec2(docUv.x * 64.0 + sOff.x * 1.9, docUv.y * 5.5 + sOff.y * 0.8));
  float streakRaw = smoothstep(0.52, 0.88, sWide * 0.62 + sFine * 0.38);
  float topRunoff = smoothstep(0.85, 0.0, docUv.y) * 0.72 + 0.28;
  float rainStreak = streakRaw * topRunoff * a;

  float edgeDist = min(min(docUv.x, 1.0 - docUv.x), min(docUv.y, 1.0 - docUv.y));
  float splash = smoothstep(0.62, 1.0, docUv.y) * (0.45 + 0.55 * _sm_fbm2(docUv * vec2(12.0, 16.0) + sOff));
  float perimGrime = (1.0 - smoothstep(0.0, 0.14, edgeDist)) * (0.35 + 0.65 * _sm_vnoise(docUv * 22.0 + sOff));
  float grimeMask = clamp((rainStreak * 0.42 + splash * 0.48 + perimGrime * 0.38) * a, 0.0, 0.68);
  vec3 sootCol = vec3(0.38, 0.35, 0.31);
  outCol = mix(outCol, outCol * sootCol, grimeMask * 0.68);

  // 3. Crisp crest abrasion & ink flaking on highest wrinkle ridges / blister crests.
  float nLen = length(N.xy);
  float ridgeGate = smoothstep(0.26, 0.70, nLen) * smoothstep(0.46, 0.86, h0);
  float abradeTex = _sm_vnoise(docUv * vec2(120.0, 155.0) + sOff * 3.1);
  float abradeMask = ridgeGate * smoothstep(0.44, 0.82, abradeTex) * a * 0.72;
  outCol = mix(outCol, localStock * vec3(0.96, 0.93, 0.86), abradeMask * (0.45 + 0.55 * darkMask));

  // 4. Organic foxing mineral speckles & broken dried-rain capillary tide rings.
  float foxA = _sm_vnoise(docUv * vec2(78.0, 104.0) + sOff * 2.3);
  float foxB = _sm_vnoise(docUv * vec2(210.0, 260.0) - sOff * 1.7);
  float foxDot = smoothstep(0.84, 0.94, foxA * foxB) * paperMask * a;
  outCol = mix(outCol, vec3(0.48, 0.38, 0.25), foxDot * 0.55);

  float tideField = _sm_fbm2(docUv * vec2(5.2, 6.8) + sOff * 1.4);
  float tideRing = (1.0 - smoothstep(0.0, 0.028, abs(tideField - 0.56))) * smoothstep(0.35, 0.75, _sm_vnoise(docUv * 28.0 + sOff));
  outCol = mix(outCol, outCol * vec3(0.70, 0.61, 0.48), tideRing * a * 0.52);

  return clamp(outCol, 0.0, 1.0);
}

// Physical overcast street/studio hemisphere irradiance for realistic shadow colour depth.
vec3 evalIrradianceIBL(vec3 N) {
  float up = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 zenith = vec3(0.84, 0.90, 1.00);
  vec3 ground = vec3(0.42, 0.37, 0.32);
  vec3 hemi = mix(ground, zenith, smoothstep(0.10, 0.92, up));
  float keyBias = 0.85 + 0.15 * max(N.z, 0.0);
  return hemi * keyBias;
}

// Analytical studio softbox + overcast street sky reflection map for wet paste & dense ink.
vec3 evalStudioIBL(vec3 R, float roughness) {
  vec3 dir = normalize(R);
  float up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 skyCol = mix(vec3(0.28, 0.26, 0.24), vec3(0.74, 0.80, 0.90), smoothstep(0.20, 0.95, up));
  float horizon = exp(-abs(dir.y) * mix(9.0, 3.0, roughness)) * 0.22;
  // Overhead rectangular softbox strip reflection.
  float sx = smoothstep(0.62, 0.12, abs(dir.x - 0.18));
  float sy = smoothstep(0.55, 0.10, abs(dir.y - 0.48));
  float sz = smoothstep(0.05, 0.45, dir.z);
  float softbox = sx * sy * sz * mix(1.45, 0.38, roughness);
  // Subtle cool side fill card for raking glare.
  float card = smoothstep(0.52, 0.10, abs(dir.x + 0.55)) * smoothstep(0.0, 0.4, dir.z) * mix(0.45, 0.14, roughness);
  return skyCol * 0.35 + vec3(horizon) + vec3(1.02, 0.99, 0.95) * softbox + vec3(0.78, 0.86, 1.00) * card;
}

// Calibrated Narkowicz ACES filmic tone mapper so whites stay clean and wet highlights roll off.
vec3 acesFilm(vec3 x) {
  vec3 v = max(x * 0.94, vec3(0.0));
  return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0);
}

// Non-periodic broad paper billows + 2 sparse, tapered, wandering pinch creases.
// Returns vec4(macroH, gradX, gradY, ridgeCrest).
vec4 evalMacroTension(vec2 docUv, vec2 sheetSeed, float seed) {
  vec2 sOff = sheetSeed * 4.3 + vec2(fract(seed * 0.19), fract(seed * 0.37)) * 3.1;
  float bC = _sm_vnoise(docUv * vec2(2.2, 2.8) + sOff) * 0.65
           + _sm_vnoise(docUv * vec2(4.4, 5.6) + sOff * 1.7) * 0.35;
  float e = 0.014;
  float bR = _sm_vnoise((docUv + vec2(e, 0.0)) * vec2(2.2, 2.8) + sOff) * 0.65
           + _sm_vnoise((docUv + vec2(e, 0.0)) * vec2(4.4, 5.6) + sOff * 1.7) * 0.35;
  float bU = _sm_vnoise((docUv + vec2(0.0, e)) * vec2(2.2, 2.8) + sOff) * 0.65
           + _sm_vnoise((docUv + vec2(0.0, e)) * vec2(4.4, 5.6) + sOff * 1.7) * 0.35;
  vec2 billowGrad = vec2((bC - bR) / e, (bU - bC) / e) * 0.11;

  // Two sparse, non-periodic, slightly angled wandering crease spines with tapered ends.
  float ridgeSum = 0.0;
  float ridgeGradX = 0.0;
  float x0 = 0.18 + 0.24 * fract(sheetSeed.x * 3.1 + seed * 0.17);
  float x1 = 0.61 + 0.26 * fract(sheetSeed.y * 5.3 + seed * 0.29);
  for (int i = 0; i < 2; i++) {
    float fi = float(i);
    float baseX = (i == 0) ? x0 : x1;
    float tilt = (i == 0 ? 0.055 : -0.072) * (0.6 + 0.8 * fract(seed * (0.41 + fi * 0.23)));
    float wander = (_sm_vnoise(vec2(docUv.y * 2.4 + fi * 3.7, sOff.x + fi)) - 0.5) * 0.11
                 + (_sm_vnoise(vec2(docUv.y * 6.2 + fi * 5.1, sOff.y + fi * 2.0)) - 0.5) * 0.025;
    float cx = baseX + (docUv.y - 0.5) * tilt + wander;
    float d = docUv.x - cx;
    float w = 0.008 + 0.006 * _sm_vnoise(vec2(docUv.y * 3.5 + fi * 2.1, sOff.y));
    float w2 = max(w * w, 1e-5);
    float yStart = 0.06 + 0.18 * fi;
    float yEnd = 0.94 - 0.20 * (1.0 - fi);
    float env = smoothstep(yStart, yStart + 0.18, docUv.y)
              * (1.0 - smoothstep(yEnd - 0.18, yEnd, docUv.y))
              * (0.45 + 0.55 * _sm_vnoise(vec2(docUv.y * 4.2 + fi * 7.3, sOff.x)));
    float r = exp(-(d * d) / w2) * env;
    ridgeSum += r;
    ridgeGradX += (-2.0 * d / w2) * r * 0.0022;
  }

  float macroH = bC * 0.82 + clamp(ridgeSum, 0.0, 1.0) * 0.18;
  return vec4(macroH, billowGrad.x + ridgeGradX, billowGrad.y, clamp(ridgeSum, 0.0, 1.0));
}

// Street-camera lighting moods: 0=Overcast, 1=Golden, 2=35mm Flash, 3=Sodium Night.
void evalLightMood(
  int mood,
  vec2 canvasUv,
  vec3 L,
  vec3 N,
  out vec3 keyTint,
  out vec3 fillCol,
  out float flashGain,
  out float specBoost,
  out float vigExtra
) {
  if (mood == 1) {
    keyTint = vec3(1.26, 0.94, 0.66);
    fillCol = vec3(0.58, 0.68, 0.96) * 0.22;
    flashGain = 1.05;
    specBoost = 1.15;
    vigExtra = 0.05;
    return;
  }
  if (mood == 2) {
    vec2 flashCenter = vec2(0.5) + vec2(L.x, -L.y) * 0.42;
    vec2 d = canvasUv - flashCenter;
    float dist2 = dot(d, d);
    flashGain = 1.45 / (1.0 + dist2 * 3.8);
    keyTint = vec3(1.08, 1.06, 1.02);
    fillCol = vec3(0.08, 0.09, 0.11);
    specBoost = 2.15;
    vigExtra = 0.24;
    return;
  }
  if (mood == 3) {
    keyTint = vec3(1.36, 0.74, 0.30);
    fillCol = vec3(0.18, 0.30, 0.44) * 0.30;
    flashGain = 1.0;
    specBoost = 1.65;
    vigExtra = 0.16;
    return;
  }
  keyTint = vec3(1.06, 1.01, 0.94);
  fillCol = evalIrradianceIBL(N) * 0.24;
  flashGain = 1.0;
  specBoost = 1.0;
  vigExtra = 0.0;
}

// 35mm Kodak Portra daylight split-tone, ACES roll-off, gentle vignette & optical grain.
vec3 applyPortraFilmGrade(vec3 col, vec2 canvasUv, vec2 fragPx, float vigExtra) {
  float luma = _sm_luma(col);
  vec3 warmHi = vec3(1.035, 1.005, 0.945);
  vec3 coolSh = vec3(0.94, 0.975, 1.04);
  vec3 graded = col * mix(coolSh, warmHi, smoothstep(0.16, 0.76, luma));
  graded = acesFilm(graded * 1.04);

  vec2 d = canvasUv - vec2(0.5);
  float vig = 1.0 - smoothstep(0.30, 0.86, length(d)) * (0.10 + vigExtra);
  graded *= vig;

  float grain = (_sm_hash21(floor(fragPx) + vec2(17.3, 41.9)) - 0.5) * 0.022;
  graded += vec3(grain * (0.35 + 0.65 * smoothstep(0.02, 0.35, luma)));
  return clamp(graded, 0.0, 1.0);
}

// Photographic torn-paper deckle driven by u_fibreStripTex (torn_fibre_strip.png),
// 2D docUv fracture noise (zero curve-swirl static), and wrinkle-inheriting shading.
void evalTornFibreDeckle(
  vec2 docUv,
  vec2 tearN2,
  vec2 perpT,
  float tBevel,
  float fN,
  vec3 sheetN,
  float sheetShadow,
  vec3 topCol,
  vec3 stockCol,
  vec3 bluebackRev,
  float isBlueback,
  vec3 L,
  vec3 V,
  vec4 strip,
  out vec3 outCol,
  out float outAlpha
) {
  float aa = max(fwidth(tBevel), 0.010);

  // Beginning edge: crisp 2D docUv fracture lip (ink -> pulp), zero halo.
  float jagLo = (_sm_vnoise(docUv * vec2(34.0, 44.0) + fN * 2.1) - 0.5) * 0.14;
  float jagHi = (_sm_vnoise(docUv * vec2(120.0, 155.0) - fN * 1.7) - 0.5) * 0.06;
  float stepEdge = clamp(0.08 + jagLo + jagHi, 0.015, 0.24);
  float innerMix = smoothstep(stepEdge - aa, stepEdge + aa, tBevel);

  float fleckNoise = _sm_vnoise(docUv * vec2(220.0, 280.0) + fN * 3.1);
  float inkFleck = smoothstep(0.80, 0.92, fleckNoise)
                 * (1.0 - smoothstep(stepEdge, stepEdge + 0.09, tBevel))
                 * step(stepEdge, tBevel);

  // Middle: photographic fibre relief from strip.rgb without cool-grey outer fringe.
  float sLuma = _sm_luma(strip.rgb);
  float fibreTex = clamp((sLuma - 0.55) / 0.42, 0.0, 1.0);
  float midEdge = clamp(0.48 + jagLo * 0.9, 0.26, 0.68);
  float midStep = smoothstep(midEdge - aa * 1.25, midEdge + aa * 1.25, tBevel);
  float midStepBand = exp(-pow((tBevel - midEdge) / 0.032, 2.0));

  vec3 innerPly = stockCol * (0.93 + fibreTex * 0.11);
  vec3 outerPly = stockCol * (0.88 + fibreTex * 0.10);
  vec3 pulpBase = mix(innerPly, outerPly, midStep);

  if (isBlueback > 0.5) {
    float bbOuter = smoothstep(0.50, 0.92, tBevel) * 0.30;
    pulpBase = mix(pulpBase, mix(pulpBase, bluebackRev * 1.55, 0.50), bbOuter);
  }

  // Inherit real sheet wrinkles & raking self-shadows across the exposed inner plies.
  vec3 bevelN = normalize(mix(normalize(vec3(tearN2 * 0.24, 0.97)), normalize(sheetN), 0.72));
  float ndotl = max(dot(bevelN, L), 0.0);
  float stepLit = clamp(dot(tearN2, L.xy), -1.0, 1.0);
  float stepBand = exp(-pow((tBevel - stepEdge) / 0.024, 2.0));
  vec3 pulpLit = pulpBase * clamp(0.84 + 0.28 * ndotl, 0.68, 1.14) * (1.0 - clamp(sheetShadow, 0.0, 1.0) * 0.48);
  pulpLit *= (1.0 + stepBand * (0.10 * stepLit + 0.03));
  pulpLit *= (1.0 + midStepBand * (0.07 * stepLit - 0.03));

  outCol = mix(topCol, pulpLit, innerMix);
  outCol = mix(outCol, topCol, inkFleck * 0.75);

  // End edge: real photographic torn silhouette & hair-thin whiskers from torn_fibre_strip.png.
  float coreLock = 1.0 - smoothstep(0.18, 0.42, tBevel);
  float photoAlpha = smoothstep(0.08, 0.72, strip.a);
  float endFade = 1.0 - smoothstep(0.90, 1.00, tBevel);
  outAlpha = clamp(max(coreLock, photoAlpha) * endFade, 0.0, 1.0);
}
`;
