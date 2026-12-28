"""Linear-light photographic compositor with type_guard, capillary ink bleed, & seam checks."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from surface_lab.types import CompositeParams, SurfaceMaps

_FONT_CANDIDATES = (
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Helvetica.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
)


def _load_font(size: int, index: int = 0) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size, index=index)
            except OSError:
                continue
    return ImageFont.load_default()


def _srgb_to_linear(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(arr, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308,
        clipped * 12.92,
        1.055 * (clipped ** (1.0 / 2.4)) - 0.055,
    ).astype(np.float32)


def make_test_poster(size: int = 2048) -> Image.Image:
    """Create a crisp Swiss/street-culture typographic poster for Gate 1 visual proof."""
    img = Image.new("RGB", (size, size), (248, 246, 241))
    draw = ImageDraw.Draw(img)

    margin = int(size * 0.065)
    black = (18, 18, 18)
    vermilion = (224, 54, 28)

    font_display = _load_font(int(size * 0.145), index=1)
    font_sub = _load_font(int(size * 0.042), index=0)
    font_micro = _load_font(int(size * 0.018), index=0)

    draw.line([(margin, margin), (size - margin, margin)], fill=black, width=max(2, size // 512))
    draw.text(
        (margin, margin + int(size * 0.016)),
        "SURFACE LAB  /  EDITION 01",
        fill=black,
        font=font_micro,
    )
    draw.text(
        (size - margin - int(size * 0.24), margin + int(size * 0.016)),
        "WET-PASTED PULP  ·  V2",
        fill=black,
        font=font_micro,
    )

    y = int(size * 0.13)
    draw.text((margin, y), "SURFACE", fill=black, font=font_display)
    y += int(size * 0.14)
    draw.text((margin, y), "01 / PULP", fill=black, font=font_display)

    bar_y = int(size * 0.455)
    bar_h = int(size * 0.095)
    draw.rectangle([(margin, bar_y), (size - margin, bar_y + bar_h)], fill=vermilion)
    draw.text(
        (margin + int(size * 0.024), bar_y + int(bar_h * 0.26)),
        "FLYPOSTER RIDGES  +  BLISTER RELIEF",
        fill=(248, 246, 241),
        font=font_sub,
    )

    blk_y = int(size * 0.59)
    blk_h = int(size * 0.26)
    draw.rectangle([(margin, blk_y), (size - margin, blk_y + blk_h)], fill=black)
    draw.text(
        (margin + int(size * 0.028), blk_y + int(size * 0.035)),
        "PHOTOGRAPHIC 16-BIT DISPLACE",
        fill=(248, 246, 241),
        font=font_sub,
    )
    draw.text(
        (margin + int(size * 0.028), blk_y + int(size * 0.105)),
        "LINEAR LIGHT  ·  TYPE GUARD  ·  ZERO SEAMS",
        fill=(210, 206, 198),
        font=font_micro,
    )
    draw.text(
        (margin + int(size * 0.028), blk_y + int(size * 0.145)),
        "CAPILLARY INK BLEED  ·  RGB X/Y PSD",
        fill=(210, 206, 198),
        font=font_micro,
    )

    foot_y = size - margin - int(size * 0.05)
    draw.line([(margin, foot_y), (size - margin, foot_y)], fill=black, width=max(2, size // 512))
    draw.text(
        (margin, foot_y + int(size * 0.015)),
        "AI SURFACE  ·  16-BIT PSD",
        fill=black,
        font=font_micro,
    )
    draw.text(
        (size - margin - int(size * 0.16), foot_y + int(size * 0.015)),
        "GATE 01 PROOF",
        fill=vermilion,
        font=font_micro,
    )
    return img


def _match_maps_size(
    maps: SurfaceMaps,
    target_h: int,
    target_w: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
    mh, mw = maps.height.shape
    if (mh, mw) == (target_h, target_w):
        return maps.dx, maps.dy, maps.tooth, maps.source_rgb

    yy = np.arange(target_h) % mh
    xx = np.arange(target_w) % mw
    idx = np.ix_(yy, xx)
    return maps.dx[idx], maps.dy[idx], maps.tooth[idx], maps.source_rgb[idx]


def apply_surface(
    artwork: Image.Image,
    maps: SurfaceMaps,
    params: CompositeParams,
) -> Image.Image:
    """Apply smooth macro displacement (Photoshop polarity), type guard, bleed & linear bond."""
    has_alpha = artwork.mode in ("RGBA", "LA") or (
        artwork.mode == "P" and "transparency" in artwork.info
    )
    rgba = np.asarray(artwork.convert("RGBA"), dtype=np.float32) / 255.0
    h, w, _ = rgba.shape
    dx, dy, tooth, source_rgb = _match_maps_size(maps, h, w)

    # DPI-normalised macro displacement bend.
    dpi_scale = max(h, w) / 2048.0
    bend_px = params.relief_bend_px * dpi_scale
    scale_denom = float(np.percentile(np.hypot(dx, dy), 99.5)) + 1e-6
    off_x = (dx / scale_denom) * bend_px
    off_y = (dy / scale_denom) * bend_px

    # Type Guard: attenuate displacement on high-frequency thin strokes so micro-type stays crisp.
    rgb_lin = _srgb_to_linear(rgba[:, :, :3])
    alpha = rgba[:, :, 3]
    art_luma = 0.2126 * rgb_lin[:, :, 0] + 0.7152 * rgb_lin[:, :, 1] + 0.0722 * rgb_lin[:, :, 2]
    ink_raw = np.clip(1.0 - art_luma, 0.0, 1.0) * alpha
    if params.type_guard > 0.0:
        local_bg = gaussian_filter(ink_raw, sigma=max(2.5, w * 0.004), mode="nearest")
        thin_contrast = np.abs(ink_raw - local_bg)
        thin_mask = np.clip(thin_contrast * 2.8, 0.0, 1.0)
        guard_factor = 1.0 - params.type_guard * thin_mask
        off_x = off_x * guard_factor
        off_y = off_y * guard_factor

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    # Match Photoshop Filter -> Distort -> Displace backward sampling polarity (x + off, y + off).
    sample_y = yy + off_y
    sample_x = xx + off_x

    premul = rgb_lin * alpha[:, :, None]
    disp_rgb = np.stack(
        [
            map_coordinates(premul[:, :, c], [sample_y, sample_x], order=3, mode="nearest")
            for c in range(3)
        ],
        axis=-1,
    )
    disp_alpha = np.clip(
        map_coordinates(alpha, [sample_y, sample_x], order=3, mode="nearest"),
        0.0,
        1.0,
    )
    safe_a = np.maximum(disp_alpha[:, :, None], 1e-4)
    disp_rgb = np.where(disp_alpha[:, :, None] > 1e-4, disp_rgb / safe_a, 0.0)
    disp_rgb = np.clip(disp_rgb, 0.0, 1.0)

    # Capillary ink bleed in paper surface space (edge-only, modulated by micro-tooth valleys).
    disp_luma = 0.2126 * disp_rgb[:, :, 0] + 0.7152 * disp_rgb[:, :, 1] + 0.0722 * disp_rgb[:, :, 2]
    ink_mask = np.clip(1.0 - disp_luma, 0.0, 1.0) * disp_alpha
    if params.ink_bleed_px > 0.0:
        blur_sigma = max(0.7, params.ink_bleed_px * dpi_scale)
        blurred_rgb = np.stack(
            [
                gaussian_filter(disp_rgb[:, :, c], sigma=blur_sigma, mode="nearest")
                for c in range(3)
            ],
            axis=-1,
        )
        edge_band = np.clip(
            np.abs(ink_mask - gaussian_filter(ink_mask, sigma=blur_sigma, mode="nearest")) * 3.0,
            0.0,
            1.0,
        )
        valley_wick = np.clip(tooth * 0.45 + 0.35, 0.0, 1.0) * edge_band * 0.55
        disp_rgb = (
            disp_rgb * (1.0 - valley_wick[:, :, None]) + blurred_rgb * (valley_wick[:, :, None])
        )

    # Linear-light Multiply + subtle valley pigment pooling.
    paper_lin = _srgb_to_linear(source_rgb.astype(np.float32) / 255.0)
    paper_luma = (
        0.2126 * paper_lin[:, :, 0] + 0.7152 * paper_lin[:, :, 1] + 0.0722 * paper_lin[:, :, 2]
    )
    med = float(np.median(paper_luma)) + 1e-4
    paper_norm = np.clip(paper_lin / max(med * 1.02, 0.2), 0.0, 1.25)
    s_eff = 1.0 - params.ink_absorption * (1.0 - paper_norm)
    tooth_pool = 1.0 - 0.08 * params.ink_absorption * ink_mask * np.clip(tooth, 0.0, 2.0)
    body_lin = np.clip(disp_rgb * tooth_pool[:, :, None] * s_eff, 0.0, 1.0)

    # Linear-light Screen crest sheen (Screen naturally weights toward dark ink).
    highlights = np.clip((paper_luma - med) / 0.22, 0.0, 1.0)
    sheen_lin = (highlights * params.crest_sheen)[:, :, None]
    out_lin = 1.0 - (1.0 - body_lin) * (1.0 - sheen_lin)
    out_srgb = np.clip(np.rint(_linear_to_srgb(out_lin) * 255.0), 0, 255).astype(np.uint8)

    if has_alpha:
        out_a = np.clip(np.rint(disp_alpha * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(np.dstack([out_srgb, out_a]), mode="RGBA")
    return Image.fromarray(out_srgb, mode="RGB")


def save_macro_crop(
    applied: Image.Image,
    maps: SurfaceMaps,
    out_path: Path,
    crop_size: int = 640,
) -> Path:
    """Save a 100% macro crop centred on high photographic relief overlapping artwork ink."""
    arr = np.asarray(applied.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    crop = min(crop_size, h, w)
    grad = np.hypot(maps.dx, maps.dy)
    if grad.shape != (h, w):
        grad = grad[:h, :w]

    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    ink_mask = np.clip(1.0 - luma, 0.0, 1.0)
    score = grad * (0.25 + ink_mask)

    half = crop // 2
    valid = score[half : h - half, half : w - half]
    if valid.size == 0:
        cy, cx = h // 2, w // 2
    else:
        vy, vx = divmod(int(np.argmax(valid)), valid.shape[1])
        cy, cx = vy + half, vx + half

    cropped = applied.crop((cx - half, cy - half, cx - half + crop, cy - half + crop))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(out_path)
    return out_path


def save_before_after(original: Image.Image, applied: Image.Image, out_path: Path) -> Path:
    """Save a crisp 50/50 split comparison image."""
    orig_rgb = original.convert("RGB")
    app_rgb = applied.convert("RGB")
    w, h = orig_rgb.size
    split = w // 2

    canvas = app_rgb.copy()
    canvas.paste(orig_rgb.crop((0, 0, split, h)), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(split, 0), (split, h)], fill=(224, 54, 28), width=max(3, w // 512))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def save_tile_2x2_check(maps: SurfaceMaps, out_path: Path, output_size: int = 1024) -> Path:
    """Tile the seamless source photograph 2x2 to expose any edge seam."""
    tiled = np.tile(maps.source_rgb, (2, 2, 1))
    img = Image.fromarray(tiled, mode="RGB").resize(
        (output_size, output_size), Image.Resampling.LANCZOS
    )
    draw = ImageDraw.Draw(img)
    mid = output_size // 2
    tick = max(12, output_size // 48)
    color = (224, 54, 28)
    draw.line([(mid, 0), (mid, tick)], fill=color, width=2)
    draw.line([(mid, output_size - tick), (mid, output_size)], fill=color, width=2)
    draw.line([(0, mid), (tick, mid)], fill=color, width=2)
    draw.line([(output_size - tick, mid), (output_size, mid)], fill=color, width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
