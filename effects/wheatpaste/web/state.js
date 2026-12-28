export const DOC_WIDTH_MM = 420;
export const DOC_HEIGHT_MM = 560;
export const SHEET_ASPECT = 0.75;

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

const CENTRAL_FOCUS_U = 0.48;
const CENTRAL_FOCUS_V = 0.46;

/**
 * 2D sheet camera mapping canonical document UVs [0, 1]^2 to viewport pixels.
 */
export class Camera {
  constructor() {
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
  }

  _sheetFrac(viewW, viewH, sheetAspect = SHEET_ASPECT) {
    const safeW = Math.max(1, viewW);
    const safeH = Math.max(1, viewH);
    const viewAspect = safeW / safeH;
    const aspect = sheetAspect > 0 ? sheetAspect : SHEET_ASPECT;
    let baseH = 0.86;
    let baseW = (baseH * aspect) / viewAspect;
    if (baseW > 0.88) {
      const s = 0.88 / baseW;
      baseW *= s;
      baseH *= s;
    }
    return { safeW, safeH, baseW, baseH };
  }

  sheetPixelWidth(viewW, viewH, sheetAspect = SHEET_ASPECT) {
    const { safeW, baseW } = this._sheetFrac(viewW, viewH, sheetAspect);
    return baseW * safeW * this.zoom;
  }

  docToScreen(u, v, viewW, viewH, sheetAspect = SHEET_ASPECT) {
    const { safeW, safeH, baseW, baseH } = this._sheetFrac(viewW, viewH, sheetAspect);
    const x = (0.5 + this.panX + (u - 0.5) * baseW * this.zoom) * safeW;
    const y = (0.5 - this.panY - (0.5 - v) * baseH * this.zoom) * safeH;
    return { x, y };
  }

  screenToDoc(sx, sy, viewW, viewH, sheetAspect = SHEET_ASPECT) {
    const { safeW, safeH, baseW, baseH } = this._sheetFrac(viewW, viewH, sheetAspect);
    const screenU = sx / safeW;
    const screenV = 1.0 - sy / safeH;
    const u = (screenU - 0.5 - this.panX) / (baseW * this.zoom) + 0.5;
    const v = 0.5 - (screenV - 0.5 - this.panY) / (baseH * this.zoom);
    return { u, v };
  }

  zoomAt(factor, sx, sy, viewW, viewH, sheetAspect = SHEET_ASPECT) {
    if (!(factor > 0)) return;
    const anchor = this.screenToDoc(sx, sy, viewW, viewH, sheetAspect);
    this.zoom = clamp(this.zoom * factor, 0.5, 6.0);
    const { safeW, safeH, baseW, baseH } = this._sheetFrac(viewW, viewH, sheetAspect);
    const screenU = sx / safeW;
    const screenV = 1.0 - sy / safeH;
    this.panX = screenU - 0.5 - (anchor.u - 0.5) * baseW * this.zoom;
    this.panY = screenV - 0.5 - (0.5 - anchor.v) * baseH * this.zoom;
  }

  reset() {
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
  }

  setPreset(mode, viewW = 1, viewH = 1, sheetAspect = SHEET_ASPECT) {
    if (mode === "400") {
      this.zoom = 4.0;
      const { baseW, baseH } = this._sheetFrac(viewW, viewH, sheetAspect);
      this.panX = -(CENTRAL_FOCUS_U - 0.5) * baseW * this.zoom;
      this.panY = -(0.5 - CENTRAL_FOCUS_V) * baseH * this.zoom;
      return;
    }
    if (mode === "100") {
      this.zoom = 1.65;
      this.panX = 0;
      this.panY = 0;
      return;
    }
    if (mode === "fit") {
      this.reset();
    }
  }
}
