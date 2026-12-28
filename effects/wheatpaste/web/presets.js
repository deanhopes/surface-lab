function makeSolidSheetDataUrl(hex) {
  if (typeof document !== "undefined") {
    const c = document.createElement("canvas");
    c.width = 32;
    c.height = 32;
    const ctx = c.getContext("2d");
    if (ctx) {
      ctx.fillStyle = hex;
      ctx.fillRect(0, 0, 32, 32);
      return c.toDataURL("image/png");
    }
  }
  const encoded = encodeURIComponent(hex);
  return `data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='32' height='32'%3E%3Crect width='32' height='32' fill='${encoded}'/%3E%3C/svg%3E`;
}

export const POSTER_LIBRARY = [
  { name: "Warm Newsprint", hex: "#f0ebe1", url: makeSolidSheetDataUrl("#f0ebe1") },
  { name: "Cobalt", hex: "#2347b8", url: makeSolidSheetDataUrl("#2347b8") },
  { name: "Vermilion", hex: "#c8372d", url: makeSolidSheetDataUrl("#c8372d") },
  { name: "Ochre", hex: "#d9a426", url: makeSolidSheetDataUrl("#d9a426") },
  { name: "Charcoal", hex: "#1f1f1d", url: makeSolidSheetDataUrl("#1f1f1d") },
];

export const ASPECT_RATIOS = [
  { id: "3:4", label: "3:4", ratio: 0.75 },
  { id: "4:5", label: "4:5", ratio: 0.8 },
  { id: "1:1", label: "1:1", ratio: 1 },
  { id: "16:9", label: "16:9", ratio: 1.7778 },
  { id: "9:16", label: "9:16", ratio: 0.5625 },
];

export const BACKDROPS = [
  { id: "poster", label: "Poster", url: "assets/backdrops/poster.jpg" },
  { id: "concrete", label: "Concrete", url: "assets/backdrops/concrete.jpg" },
  { id: "brick", label: "Brick", url: "assets/backdrops/brick.jpg" },
  { id: "wood", label: "Wood", url: "assets/backdrops/wood.jpg" },
];

export const WEATHERING_PRESETS = {
  fresh: {
    id: "fresh",
    label: "Fresh",
    surface: "01_newsprint_crisp",
    tearLevel: "fresh",
    params: {
      wetGlaze: 0.85,
      blisters: 0.08,
      creaseDepth: 0.18,
      ageing: 0.05,
      tearBevel: 0.45,
    },
    ranges: {
      wetGlaze: [0.70, 0.96],
      blisters: [0.02, 0.16],
      creaseDepth: [0.08, 0.30],
      ageing: [0.00, 0.12],
      tearBevel: [0.25, 0.65],
    },
  },
  settled: {
    id: "settled",
    label: "Settled",
    surface: "sharp_wrinkles",
    tearLevel: "settled",
    params: {
      wetGlaze: 0.25,
      blisters: 0.25,
      creaseDepth: 0.62,
      ageing: 0.25,
      tearBevel: 0.95,
    },
    ranges: {
      wetGlaze: [0.15, 0.40],
      blisters: [0.15, 0.42],
      creaseDepth: [0.45, 0.78],
      ageing: [0.12, 0.38],
      tearBevel: [0.70, 1.20],
    },
  },
  blistered: {
    id: "blistered",
    label: "Blistered",
    surface: "sharp_wrinkles",
    tearLevel: "blistered",
    params: {
      wetGlaze: 0.12,
      blisters: 0.80,
      creaseDepth: 0.78,
      ageing: 0.52,
      tearBevel: 1.15,
    },
    ranges: {
      wetGlaze: [0.05, 0.22],
      blisters: [0.65, 0.95],
      creaseDepth: [0.62, 0.90],
      ageing: [0.38, 0.68],
      tearBevel: [0.90, 1.45],
    },
  },
  dirty: {
    id: "dirty",
    label: "Dirty",
    surface: "05_dried_pinch_pleats",
    tearLevel: "dirty",
    params: {
      wetGlaze: 0.04,
      blisters: 0.88,
      creaseDepth: 0.92,
      ageing: 0.88,
      tearBevel: 1.45,
    },
    ranges: {
      wetGlaze: [0.00, 0.10],
      blisters: [0.72, 1.00],
      creaseDepth: [0.80, 1.00],
      ageing: [0.72, 1.00],
      tearBevel: [1.15, 1.85],
    },
  },
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleRange(rand, [lo, hi], step = 0.01) {
  const raw = lo + rand() * (hi - lo);
  const snapped = Math.round(raw / step) * step;
  const clamped = Math.min(hi, Math.max(lo, snapped));
  return Number(clamped.toFixed(4));
}

export function randomisePreset(presetId, seed) {
  const preset = WEATHERING_PRESETS[presetId] || WEATHERING_PRESETS.settled;
  const resolvedSeed =
    seed === undefined || seed === null
      ? (Math.random() * 0xffffffff) >>> 0
      : seed >>> 0;
  const rand = mulberry32(resolvedSeed);
  const { ranges } = preset;

  return {
    surface: preset.surface,
    tearLevel: preset.tearLevel,
    seed: resolvedSeed,
    params: {
      wetGlaze: sampleRange(rand, ranges.wetGlaze, 0.01),
      blisters: sampleRange(rand, ranges.blisters, 0.01),
      creaseDepth: sampleRange(rand, ranges.creaseDepth, 0.01),
      ageing: sampleRange(rand, ranges.ageing, 0.01),
      tearBevel: sampleRange(rand, ranges.tearBevel, 0.05),
    },
  };
}
