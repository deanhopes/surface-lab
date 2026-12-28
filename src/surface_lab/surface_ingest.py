"""AI-first photographic surface generation (gemini-api) and frequency-separated PBR extract."""

import os
import subprocess
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import gaussian_filter

from surface_lab.types import IngestParams, SurfaceMaps, SurfacePromptParams

_PAPER_STOCK_MAP = {
    "80gsm_newsprint": "80gsm thin lightweight uncoated off-white newsprint bond paper pulp",
    "120gsm_offset": "120gsm uncoated off-white offset paper pulp",
    "135gsm_blueback": "135gsm wet-strength uncoated matte poster paper pulp",
    "raw_kraft": "raw pale-grey uncoated kraft cellulose pulp",
}

_PASTE_LOAD_MAP = {
    "light": (
        "thin translucent starch paste film with soft wide bristle drag marks, "
        "predominantly dry matte chalky pulp"
    ),
    "medium": (
        "coarse pig-bristle wheatpaste brush striations in gentle varied sweeps, "
        "slightly raised translucent dried starch ridges, subtle semi-matte paste sheen"
    ),
    "heavy": (
        "heavy translucent wheatpaste saturation creating soft damp wet-out darkening "
        "halos and pronounced dried starch bristle ridges with satin glaze in troughs"
    ),
}

_BLISTER_DENSITY_MAP = {
    "sparse": (
        "a few isolated smooth trapped-air paper blisters 20-40mm wide with delicate "
        "tension halos across a mostly flat bonded plane"
    ),
    "medium": (
        "scattered organic trapped air-pocket blisters of varied 15-45mm scale, "
        "smooth rounded domes rising cleanly from the bonded paper"
    ),
    "dense": (
        "evenly distributed clusters of small 8-25mm trapped air blisters and "
        "micro-bubbles with fine radiating paper tension creases"
    ),
}

_WRINKLE_SHARPNESS_MAP = {
    "soft_waves": "gentle broad moisture-buckled paper undulations and soft low-amplitude waves",
    "crisp_creases": (
        "crisp hand-smoothed paper creases and fine directional tension folds "
        "with moderate ridge sharpness"
    ),
    "sharp_pinch_folds": (
        "sharp knife-edge dried paper pleats and tight radial pinch-folds "
        "concentrated along tension axes and blister rims"
    ),
}

_WEATHERING_MAP = {
    "fresh_clean": "clean freshly dried matte paper with uniform neutral uncoated pulp tone",
    "dried_tide_lines": (
        "24-hour dried taut paper with subtle faint starch tide lines and slight "
        "warm yellowing along paste margins"
    ),
    "aged_ghosted": (
        "sun-dried aged paper with faint mineral rain streaks and indistinct, "
        "completely illegible diffuse greyscale tonal mottling absorbed in damp fibres"
    ),
}


def build_surface_prompt(params: SurfacePromptParams | None = None) -> str:
    """Build an orthographic copy-stand blank-surface prompt from the 5 surface knobs."""
    p = params or SurfacePromptParams()
    stock = _PAPER_STOCK_MAP.get(p.paper_stock, _PAPER_STOCK_MAP["80gsm_newsprint"])
    paste = _PASTE_LOAD_MAP.get(p.paste_load, _PASTE_LOAD_MAP["medium"])
    blisters = _BLISTER_DENSITY_MAP.get(p.blister_density, _BLISTER_DENSITY_MAP["medium"])
    wrinkles = _WRINKLE_SHARPNESS_MAP.get(
        p.wrinkle_sharpness, _WRINKLE_SHARPNESS_MAP["crisp_creases"]
    )
    weathering = _WEATHERING_MAP.get(p.weathering, _WEATHERING_MAP["fresh_clean"])

    return (
        f"Orthographic reprographic copy-stand macro photograph of a continuous, completely "
        f"blank, unprinted {stock} surface bonded flat to an unseen smooth rigid backing plane, "
        f"captured with a telecentric flat-field 100mm macro lens stopped down to f/11, "
        f"focus-stacked pan-focus. Camera optical axis strictly perpendicular at a 90-degree "
        f"overhead nadir angle, sensor parallel to the surface, zero perspective convergence or "
        f"keystoning. The continuous paper plane extends uninterrupted past all four frame edges "
        f"with no sheet boundaries, no borders, no margins, and no surrounding background.\n\n"
        f"Surface material and physical relief: visible matte uncoated cellulose paper pulp "
        f"tooth with fine irregular micro-fibres. {paste}. {blisters}. {wrinkles}. {weathering}. "
        f"Neutral warm off-white uncoated pulp tone, 5500K daylight white balance.\n\n"
        f"Lighting and exposure: single directional low-angle raking studio key light skimming "
        f"at 15 degrees above the surface plane from the upper left, cross-polarised to suppress "
        f"wet specular glare while sculpting crisp diffuse tonal micro-shadows along every ridge, "
        f"crease, and blister rim. Uniform flat-field illumination corner to corner, zero lens "
        f"falloff, zero corner vignette, zero clipped highlights.\n\n"
        f"Spatial continuity: statistically uniform feature density across the entire plane so "
        f"it tiles seamlessly in all directions; no single crease, blister, or brush stroke "
        f"larger than one-third of the frame width; no central focal motif.\n\n"
        f"Strictly blank unprinted surface: no text, no letters, no numbers, no typography, "
        f"no logos, no graphics, no watermarks, no borders, no sheet edges, no tape, no pins, "
        f"no walls, no bricks, no painted impasto, no thick plaster, no liquid puddles."
    )


def generate_ai_surface(
    out_path: Path,
    prompt_params: SurfacePromptParams | None = None,
    prompt: str | None = None,
    image_size: str = "2K",
    aspect_ratio: str = "1:1",
    timeout_sec: int | None = 90,
) -> Path:
    """Generate a photographic blank surface via gemini-api using the keychain API key."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)

    final_prompt = prompt if prompt is not None else build_surface_prompt(prompt_params)
    cmd = [
        "gemini-api",
        "image",
        final_prompt,
        "--aspect-ratio",
        aspect_ratio,
        "--image-size",
        image_size,
        "--out",
        str(out_path),
    ]
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"gemini-api image failed (exit {proc.returncode}): {detail}")
    if not out_path.exists():
        raise RuntimeError(f"gemini-api succeeded but output file not found: {out_path}")
    return out_path


def _srgb_to_linear(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(arr, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308,
        clipped * 12.92,
        1.055 * (clipped ** (1.0 / 2.4)) - 0.055,
    ).astype(np.float32)


def make_toroidal_seamless(
    img_f32: NDArray[np.float32],
    blend_ratio: float = 0.08,
) -> NDArray[np.float32]:
    """Blend wrapped half-shift edges with a smooth cosine feather for seamless tiling."""
    h, w = img_f32.shape[:2]
    bw_y = max(4, int(h * blend_ratio))
    bw_x = max(4, int(w * blend_ratio))

    shifted = np.roll(img_f32, shift=(h // 2, w // 2), axis=(0, 1))
    y = np.arange(h, dtype=np.float32)
    x = np.arange(w, dtype=np.float32)
    dy = np.minimum(y, h - 1 - y)
    dx = np.minimum(x, w - 1 - x)

    wy = np.where(dy < bw_y, 0.5 - 0.5 * np.cos(np.pi * (dy / max(bw_y, 1))), 1.0)
    wx = np.where(dx < bw_x, 0.5 - 0.5 * np.cos(np.pi * (dx / max(bw_x, 1))), 1.0)
    mask = (wy[:, None] * wx[None, :]).astype(np.float32)
    if img_f32.ndim == 3:
        mask = mask[:, :, None]

    return (img_f32 * mask + shifted * (1.0 - mask)).astype(np.float32)


def _normalize_01(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    lo = float(np.percentile(arr, 0.5))
    hi = float(np.percentile(arr, 99.5))
    if hi - lo < 1e-6:
        return np.full_like(arr, 0.5, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _remove_plane(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    """Subtract best-fit linear plane a + bx + cy so global tilt never shears typography."""
    h, w = arr.shape
    ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)
    xs = np.linspace(-0.5, 0.5, w, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    design = np.column_stack([np.ones(h * w, dtype=np.float32), xx.ravel(), yy.ravel()])
    coeffs, *_ = np.linalg.lstsq(design, arr.ravel(), rcond=None)
    plane = (coeffs[0] + coeffs[1] * xx + coeffs[2] * yy).astype(np.float32)
    return (arr - plane).astype(np.float32)


def extract_surface_maps(image_path: Path, params: IngestParams) -> SurfaceMaps:
    """Extract frequency-separated Albedo, Height, Tooth, smooth X/Y Displace, Normal & Rough."""
    raw_u8 = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    img_f32 = raw_u8.astype(np.float32) / 255.0

    if params.make_seamless:
        img_f32 = make_toroidal_seamless(img_f32, params.border_blend_ratio)

    source_rgb = np.clip(np.rint(img_f32 * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = img_f32.shape

    # 1. Log-linear delighting to strip vignette/global lighting gradient.
    lin = _srgb_to_linear(img_f32)
    luma_lin = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    log_luma = np.log(np.maximum(luma_lin, 1e-4))
    delight_sigma = max(24.0, min(h, w) * 0.14)
    bg_log = gaussian_filter(log_luma, sigma=delight_sigma, mode="wrap")
    shading_ratio = np.exp(bg_log - float(np.median(bg_log))).astype(np.float32)
    albedo_lin = np.clip(lin / np.maximum(shading_ratio[:, :, None], 0.15), 0.0, 1.0)
    albedo = np.clip(np.rint(_linear_to_srgb(albedo_lin) * 255.0), 0, 255).astype(np.uint8)

    # 2. Clean non-overlapping heightfield with global tilt removed.
    delit_luma = (
        0.2126 * albedo_lin[:, :, 0] + 0.7152 * albedo_lin[:, :, 1] + 0.0722 * albedo_lin[:, :, 2]
    )
    height = _normalize_01(_remove_plane(delit_luma))

    # 3. Frequency separation:
    #    - Macro folds/blisters -> smooth, strain-clamped (dx, dy) for crisp typography bending.
    #    - Micro tooth -> zero-mean cavity map for capillary bleed & valley ink pooling.
    disp_sigma = max(12.0, min(h, w) * params.macro_disp_sigma_frac)
    smooth_h = gaussian_filter(height, sigma=disp_sigma, mode="wrap")
    dx = ((np.roll(smooth_h, -1, axis=1) - np.roll(smooth_h, 1, axis=1)) * 0.5).astype(np.float32)
    dy = ((np.roll(smooth_h, -1, axis=0) - np.roll(smooth_h, 1, axis=0)) * 0.5).astype(np.float32)

    grad_mag = np.hypot(dx, dy) + 1e-8
    cap = float(np.percentile(grad_mag, 99.5)) * (params.max_disp_strain / 0.08)
    clamp_scale = np.minimum(1.0, cap / grad_mag)
    dx = (dx * clamp_scale).astype(np.float32)
    dy = (dy * clamp_scale).astype(np.float32)

    tooth_raw = height - gaussian_filter(height, sigma=params.tooth_sigma_px, mode="wrap")
    tooth_std = float(np.std(tooth_raw)) + 1e-6
    tooth = np.clip(tooth_raw / tooth_std, -3.0, 3.0).astype(np.float32)

    # 4. Full-detail periodic tangent-space normal map.
    norm_scale = params.normal_strength * (max(h, w) / 512.0)
    nx = -((np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5) * norm_scale
    ny = -((np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5) * norm_scale
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-10)
    normal_rgb = np.stack(
        [
            (nx * inv_len * 0.5 + 0.5) * 255.0,
            (ny * inv_len * 0.5 + 0.5) * 255.0,
            (nz * inv_len * 0.5 + 0.5) * 255.0,
        ],
        axis=-1,
    )
    normal = np.clip(np.rint(normal_rgb), 0, 255).astype(np.uint8)

    # 5. Roughness: matte pulp (~0.84), slightly smoother sheen on bright paste crests.
    med_luma = float(np.median(delit_luma))
    sheen = np.clip((delit_luma - med_luma) / 0.16, 0.0, 1.0)
    rough_f = np.clip(0.84 - 0.28 * sheen, 0.35, 0.96)
    roughness = np.clip(np.rint(rough_f * 255.0), 0, 255).astype(np.uint8)

    return SurfaceMaps(
        source_rgb=source_rgb,
        height=height,
        tooth=tooth,
        dx=dx,
        dy=dy,
        normal=normal,
        albedo=albedo,
        roughness=roughness,
    )
