/**
 * Dedicated offscreen WebGL2 FBO exporter for composite PNG and separated transparent layers.
 */

function clampEvenDim(value, maxDim) {
  const maxEven = Math.max(2, maxDim - (maxDim % 2));
  const rounded = Math.round(value / 2) * 2;
  return Math.max(2, Math.min(maxEven, rounded));
}

export function resolveExportDimensions(sheetAspect, longEdge = 2880, maxTexSize = 4096) {
  const aspect = Number(sheetAspect) > 0 && Number.isFinite(Number(sheetAspect)) ? Number(sheetAspect) : 0.75;
  const rawMax = Math.floor(Number(maxTexSize));
  const maxDim = Number.isFinite(rawMax) && rawMax >= 2 ? rawMax : 4096;
  const rawLong = Math.round(Number(longEdge));
  const targetLong = Math.min(maxDim, Number.isFinite(rawLong) && rawLong >= 2 ? rawLong : 2880);

  let rawW;
  let rawH;
  if (aspect >= 1) {
    rawW = targetLong;
    rawH = targetLong / aspect;
  } else {
    rawH = targetLong;
    rawW = targetLong * aspect;
  }

  return {
    width: clampEvenDim(rawW, maxDim),
    height: clampEvenDim(rawH, maxDim),
  };
}

function getGpuMaxDim(gl) {
  if (!gl || typeof gl.getParameter !== "function") return 4096;
  const maxTex = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096;
  const maxRb = Number(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)) || 4096;
  return Math.max(2, Math.min(maxTex, maxRb));
}

function validateExportContext(gl, renderFn, width, height) {
  if (!gl || typeof gl.createFramebuffer !== "function" || gl.isContextLost?.()) {
    throw new Error("WebGL2 context is unavailable or lost.");
  }
  if (typeof renderFn !== "function") {
    throw new Error("A valid render function is required for export.");
  }
  const w = Math.round(Number(width));
  const h = Math.round(Number(height));
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 2 || h < 2) {
    throw new Error(`Invalid export dimensions (${width}×${height}); expected >= 2px.`);
  }
  const maxDim = getGpuMaxDim(gl);
  if (w > maxDim || h > maxDim) {
    throw new Error(`Export dimensions (${w}×${h}) exceed WebGL limit (${maxDim}px).`);
  }
  return { width: w, height: h };
}

function yieldFrame() {
  return new Promise((resolve) => {
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => setTimeout(resolve, 0));
    } else {
      setTimeout(resolve, 0);
    }
  });
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.download = filename;
  a.href = url;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function downloadPixels(pixels, width, height, filename) {
  const w = Math.round(Number(width));
  const h = Math.round(Number(height));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  if (!ctx) {
    return Promise.reject(new Error("2D canvas context unavailable for PNG encoding."));
  }
  const imgData = ctx.createImageData(w, h);
  // Flip Y because WebGL readPixels originates at bottom-left.
  for (let y = 0; y < h; y++) {
    const srcOff = (h - 1 - y) * w * 4;
    const dstOff = y * w * 4;
    imgData.data.set(pixels.subarray(srcOff, srcOff + w * 4), dstOff);
  }
  ctx.putImageData(imgData, 0, 0);

  return new Promise((resolve, reject) => {
    const finishDataUrl = () => {
      try {
        const a = document.createElement("a");
        a.download = filename;
        a.href = c.toDataURL("image/png");
        a.click();
        resolve();
      } catch (err) {
        reject(err);
      }
    };
    if (typeof c.toBlob === "function") {
      c.toBlob((blob) => {
        if (blob) {
          triggerBlobDownload(blob, filename);
          resolve();
        } else {
          finishDataUrl();
        }
      }, "image/png");
    } else {
      finishDataUrl();
    }
  });
}

function renderToFbo(gl, renderFn, width, height, isolateLayer) {
  const w = Math.round(Number(width));
  const h = Math.round(Number(height));
  const prevPackAlign = gl.getParameter(gl.PACK_ALIGNMENT);
  let fbo = null;
  let tex = null;
  let depth = null;

  try {
    fbo = gl.createFramebuffer();
    tex = gl.createTexture();
    depth = gl.createRenderbuffer();
    if (!fbo || !tex || !depth) {
      throw new Error("Failed to allocate WebGL2 offscreen framebuffer resources.");
    }

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);

    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error(`Offscreen export framebuffer incomplete (status 0x${status.toString(16)}).`);
    }

    renderFn({ width: w, height: h, isolateLayer, zoom: 1.0, panX: 0, panY: 0 });

    const pixels = new Uint8Array(w * h * 4);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    return pixels;
  } finally {
    gl.pixelStorei(gl.PACK_ALIGNMENT, prevPackAlign || 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    if (tex) gl.deleteTexture(tex);
    if (depth) gl.deleteRenderbuffer(depth);
    if (fbo) gl.deleteFramebuffer(fbo);
  }
}

function flipRgbaY(pixels, width, height) {
  const out = new Uint8Array(width * height * 4);
  const rowBytes = width * 4;
  for (let y = 0; y < height; y++) {
    const srcOff = (height - 1 - y) * rowBytes;
    out.set(pixels.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
  }
  return out;
}

function writePascalName(view, offset, name) {
  const len = Math.min(name.length, 255);
  view.setUint8(offset, len);
  for (let i = 0; i < len; i++) {
    view.setUint8(offset + 1 + i, name.charCodeAt(i) & 0x7f);
  }
  const padded = (len + 1 + 3) & ~3;
  return offset + padded;
}

function packPlanarChannels(rgba, width, height, channelOrder) {
  const count = width * height;
  const planes = channelOrder.map(() => new Uint8Array(count));
  for (let i = 0, s = 0; i < count; i++, s += 4) {
    for (let c = 0; c < channelOrder.length; c++) {
      planes[c][i] = rgba[s + channelOrder[c]];
    }
  }
  return planes;
}

/**
 * Encode and download an uncompressed 8-bit RGBA layered Adobe Photoshop (.psd) file
 * containing separated layers (bottom-to-top) and merged Composite.
 */
export async function exportLayeredPsd(
  gl,
  renderFn,
  layerNames = ["Layer 1"],
  width = 1200,
  height = 1600,
  opts = {},
) {
  try {
    if (!Array.isArray(layerNames) || layerNames.length === 0) {
      throw new Error("Cannot export layered PSD with zero layers.");
    }
    const { width: w, height: h } = validateExportContext(gl, renderFn, width, height);
    const filename = typeof opts?.filename === "string" && opts.filename.trim()
      ? opts.filename.trim()
      : "wheatpaste-layers.psd";

    const layerDefs = layerNames.map((name, idx) => ({
      isolateLayer: idx,
      name: String(name || `Layer ${idx + 1}`),
    }));

    await yieldFrame();

    const planeSize = w * h;
    const layers = layerDefs.map((def) => {
      const raw = renderToFbo(gl, renderFn, w, h, def.isolateLayer);
      const flipped = flipRgbaY(raw, w, h);
      return {
        name: def.name,
        // PSD layer channel order: A (-1), R (0), G (1), B (2)
        planes: packPlanarChannels(flipped, w, h, [3, 0, 1, 2]),
      };
    });
    const mergedRaw = renderToFbo(gl, renderFn, w, h, -1);
    const mergedFlipped = flipRgbaY(mergedRaw, w, h);
    const mergedPlanes = packPlanarChannels(mergedFlipped, w, h, [0, 1, 2, 3]);

    // Compute exact byte sizes for Layer Records + Channel Data.
    const layerRecSize = layers.reduce((acc, l) => {
      const nameLen = (Math.min(l.name.length, 255) + 1 + 3) & ~3;
      return acc + 16 + 2 + 4 * 6 + 4 + 4 + 1 + 1 + 1 + 1 + 4 + 4 + 4 + nameLen;
    }, 0);
    const layerDataSize = layers.length * 4 * (2 + planeSize);
    let layerInfoLen = 2 + layerRecSize + layerDataSize;
    if (layerInfoLen % 2 === 1) layerInfoLen += 1;
    const layerAndMaskLen = 4 + layerInfoLen + 4; // layerInfo + global mask (4)
    const mergedDataLen = 2 + 4 * planeSize;
    const totalBytes = 26 + 4 + 4 + 4 + layerAndMaskLen + mergedDataLen;

    const buf = new ArrayBuffer(totalBytes);
    const view = new DataView(buf);
    const u8 = new Uint8Array(buf);
    let p = 0;

    // Header (26 bytes): "8BPS", v1, 6 reserved, 4 channels (RGBA), height, width, 8-bit, RGB(3)
    u8.set([0x38, 0x42, 0x50, 0x53], p); p += 4;
    view.setUint16(p, 1, false); p += 2;
    p += 6;
    view.setUint16(p, 4, false); p += 2;
    view.setUint32(p, h, false); p += 4;
    view.setUint32(p, w, false); p += 4;
    view.setUint16(p, 8, false); p += 2;
    view.setUint16(p, 3, false); p += 2;

    // Color Mode Data (0), Image Resources (0)
    view.setUint32(p, 0, false); p += 4;
    view.setUint32(p, 0, false); p += 4;

    // Layer and Mask Info
    view.setUint32(p, layerAndMaskLen, false); p += 4;
    view.setUint32(p, layerInfoLen, false); p += 4;
    view.setInt16(p, -layers.length, false); p += 2;

    const chanIds = [-1, 0, 1, 2];
    for (const layer of layers) {
      view.setInt32(p, 0, false); p += 4; // top
      view.setInt32(p, 0, false); p += 4; // left
      view.setInt32(p, h, false); p += 4; // bottom
      view.setInt32(p, w, false); p += 4; // right
      view.setUint16(p, 4, false); p += 2; // channel count
      for (const cid of chanIds) {
        view.setInt16(p, cid, false); p += 2;
        view.setUint32(p, 2 + planeSize, false); p += 4;
      }
      u8.set([0x38, 0x42, 0x49, 0x4d], p); p += 4; // "8BIM"
      u8.set([0x6e, 0x6f, 0x72, 0x6d], p); p += 4; // "norm"
      view.setUint8(p++, 255); // opacity
      view.setUint8(p++, 0);   // clipping
      view.setUint8(p++, 0);   // flags
      view.setUint8(p++, 0);   // filler
      const namePadded = (Math.min(layer.name.length, 255) + 1 + 3) & ~3;
      view.setUint32(p, 4 + 4 + namePadded, false); p += 4; // extra data len
      view.setUint32(p, 0, false); p += 4; // layer mask data len
      view.setUint32(p, 0, false); p += 4; // blending ranges len
      p = writePascalName(view, p, layer.name);
    }

    for (const layer of layers) {
      for (const plane of layer.planes) {
        view.setUint16(p, 0, false); p += 2; // raw uncompressed
        u8.set(plane, p); p += planeSize;
      }
    }
    if ((p % 2) === 1) p += 1;
    view.setUint32(p, 0, false); p += 4; // Global layer mask info len

    // Merged composite RGBA Image Data
    view.setUint16(p, 0, false); p += 2; // raw uncompressed
    for (const plane of mergedPlanes) {
      u8.set(plane, p); p += planeSize;
    }

    const blob = new Blob([buf], { type: "image/vnd.adobe.photoshop" });
    triggerBlobDownload(blob, filename);

    const result = { width: w, height: h, filename };
    opts?.onComplete?.(result);
    return result;
  } catch (err) {
    opts?.onError?.(err);
    throw err;
  }
}

export async function exportCompositePng(
  gl,
  renderFn,
  width = 1800,
  height = 2400,
  opts = {},
) {
  try {
    const { width: w, height: h } = validateExportContext(gl, renderFn, width, height);
    const filename = typeof opts?.filename === "string" && opts.filename.trim()
      ? opts.filename.trim()
      : "wheatpaste-composite.png";

    await yieldFrame();

    const pixels = renderToFbo(gl, renderFn, w, h, -1);
    await downloadPixels(pixels, w, h, filename);

    const result = { width: w, height: h, filename };
    opts?.onComplete?.(result);
    return result;
  } catch (err) {
    opts?.onError?.(err);
    throw err;
  }
}

export async function exportSeparatedLayers(
  gl,
  renderFn,
  width = 1200,
  height = 1600,
  opts = {},
) {
  try {
    const { width: w, height: h } = validateExportContext(gl, renderFn, width, height);
    const jobs = [
      { isolateLayer: 2, name: "sheet-3-top.png" },
      { isolateLayer: 1, name: "sheet-2-mid.png" },
      { isolateLayer: 0, name: "sheet-1-base.png" },
    ];
    await yieldFrame();
    for (const job of jobs) {
      const pixels = renderToFbo(gl, renderFn, w, h, job.isolateLayer);
      await downloadPixels(pixels, w, h, job.name);
    }
    const result = { width: w, height: h, files: jobs.map((j) => j.name) };
    opts?.onComplete?.(result);
    return result;
  } catch (err) {
    opts?.onError?.(err);
    throw err;
  }
}
