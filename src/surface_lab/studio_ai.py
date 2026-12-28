"""AI Studio backend: on-demand PBR AOV map synthesis (#2) and frequency-locked polish (#1/#5)."""

from __future__ import annotations

import base64
import binascii
import io
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as nd_shift

from surface_lab.surface_ingest import extract_surface_maps, generate_ai_surface
from surface_lab.types import IngestParams, SurfacePromptParams

_AI_TIMEOUT_SEC = 90


class AiError(RuntimeError):
    """Base structured error for AI Studio operations."""

    status_code: int = 500
    code: str = "AI_FAILED"
    hint: str = "Check server logs and try again."

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        if hint is not None:
            self.hint = hint


class AiUnavailableError(AiError):
    status_code = 503
    code = "AI_UNAVAILABLE"
    hint = "Install gemini-api and ensure it is available on PATH."


class AiTimeoutError(AiError):
    status_code = 504
    code = "AI_TIMEOUT"
    hint = "The AI request timed out after 90 seconds. Try again."


class AiInputError(AiError):
    status_code = 400
    code = "INVALID_INPUT"
    hint = "Provide a valid image and request payload."


class AiExecutionError(AiError):
    status_code = 500
    code = "AI_FAILED"
    hint = "Check gemini-api configuration and try again."

_SUPPORTED_RATIOS: tuple[tuple[str, float], ...] = (
    ("1:1", 1.0),
    ("3:4", 0.75),
    ("4:5", 0.8),
    ("4:3", 4.0 / 3.0),
    ("16:9", 16.0 / 9.0),
    ("9:16", 9.0 / 16.0),
)


def _closest_aspect_ratio(width: int, height: int) -> str:
    ratio = width / max(height, 1)
    best_label = "3:4"
    best_diff = float("inf")
    for label, value in _SUPPORTED_RATIOS:
        diff = abs(ratio - value)
        if diff < best_diff:
            best_diff = diff
            best_label = label
    return best_label


def _safe_float(payload: dict[str, Any], key: str, default: float) -> float:
    raw = payload.get(key, default)
    if raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise AiInputError(f"Invalid numeric value for {key}: {raw!r}") from exc
    if not math.isfinite(val):
        raise AiInputError(f"Non-finite numeric value for {key}: {raw!r}")
    return val


def _map_prompt_params(payload: dict[str, Any]) -> SurfacePromptParams:
    stock_raw = str(payload.get("stock", "80gsm_newsprint"))
    stock = "135gsm_blueback" if "blueback" in stock_raw else "80gsm_newsprint"

    wet = _safe_float(payload, "wetGlaze", 0.25)
    paste_load = "heavy" if wet >= 0.55 else ("light" if wet <= 0.15 else "medium")

    blisters_val = _safe_float(payload, "blisters", 0.25)
    blister_density = (
        "dense" if blisters_val >= 0.65 else ("sparse" if blisters_val <= 0.22 else "medium")
    )

    wrinkles_default = _safe_float(payload, "creaseDepth", 0.62)
    wrinkles_val = _safe_float(payload, "wrinkles", wrinkles_default)
    wrinkle_sharpness = (
        "sharp_pinch_folds"
        if wrinkles_val >= 0.72
        else ("soft_waves" if wrinkles_val <= 0.30 else "crisp_creases")
    )

    age_val = _safe_float(payload, "ageing", 0.25)
    weathering_id = str(payload.get("weathering", "settled"))
    if age_val >= 0.65 or weathering_id == "dirty":
        weathering = "aged_ghosted"
    elif age_val >= 0.22 or weathering_id in {"settled", "blistered"}:
        weathering = "dried_tide_lines"
    else:
        weathering = "fresh_clean"

    return SurfacePromptParams(
        paper_stock=stock,
        paste_load=paste_load,
        blister_density=blister_density,
        wrinkle_sharpness=wrinkle_sharpness,
        weathering=weathering,
    )


def frequency_lock_composite(
    orig_rgb: NDArray[np.float32],
    ai_rgb: NDArray[np.float32],
    sigma: float = 3.2,
    hi_weight: float = 0.92,
    lo_weight: float = 0.42,
) -> NDArray[np.float32]:
    """Blend AI high-frequency paper/tear micro-detail onto original RGB, locking typography."""
    orig = np.asarray(orig_rgb, dtype=np.float32)
    ai = np.asarray(ai_rgb, dtype=np.float32)
    if orig.shape != ai.shape:
        raise ValueError(f"Shape mismatch: orig {orig.shape} vs ai {ai.shape}")

    orig_lo = gaussian_filter(orig, sigma=(sigma, sigma, 0.0)).astype(np.float32)
    ai_lo = gaussian_filter(ai, sigma=(sigma, sigma, 0.0)).astype(np.float32)
    ai_hi = ai - ai_lo
    out = orig + ai_hi * hi_weight + (ai_lo - orig_lo) * lo_weight
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _wheatpaste_ref_paths(web_dir: Path) -> list[Path]:
    """Return blank dry wheatpaste paper reference only (prevents artwork/face bleed)."""
    ref_blank = web_dir.parent / "refs" / "ref_24.jpg"
    return [ref_blank] if ref_blank.exists() else []


def _require_gemini_cli() -> None:
    if not shutil.which("gemini-api"):
        raise AiUnavailableError("gemini-api CLI not found on PATH")


def synthesise_pbr_surface(web_dir: Path, payload: dict[str, Any]) -> dict[str, str]:
    """Generate a seamless AI wheatpaste surface and extract normal + height PBR maps."""
    _require_gemini_cli()
    if not isinstance(payload, dict):
        raise AiInputError("Payload must be a JSON object")
    params = _map_prompt_params(payload)

    ts = int(time.time() * 1000)
    run_id = f"ai_{ts}"
    out_dir = web_dir / "assets" / "surfaces" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "source.jpg"

    from surface_lab.cli import save_maps

    try:
        ref_blank = web_dir.parent / "refs" / "ref_24.jpg"
        if ref_blank.exists():
            env = os.environ.copy()
            env.pop("GEMINI_API_KEY", None)
            prompt = (
                "Match the exact physical texture, dead-matte uncoated 80gsm newsprint grain, "
                "and fine dry horizontal/organic wheatpaste crinkles of the attached blank poster "
                "reference photo. Output a flat-field, evenly lit, top-down macro photograph of "
                "pure blank white wheatpasted paper with NO text, NO borders, NO shadows from "
                "objects, and uniform overcast diffuse lighting suitable for PBR height/normal "
                "map extraction."
            )
            cmd = [
                "gemini-api",
                "image",
                prompt,
                "-i",
                str(ref_blank),
                "--aspect-ratio",
                "1:1",
                "--image-size",
                "1K",
                "--out",
                str(raw_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=_AI_TIMEOUT_SEC,
                )
            except subprocess.TimeoutExpired as exc:
                raise AiTimeoutError("gemini-api surface synthesis timed out") from exc

            if proc.returncode != 0 or not raw_path.exists():
                try:
                    generate_ai_surface(
                        raw_path, prompt_params=params, image_size="1K", aspect_ratio="1:1"
                    )
                except subprocess.TimeoutExpired as exc:
                    raise AiTimeoutError("gemini-api surface synthesis timed out") from exc
        else:
            try:
                generate_ai_surface(
                    raw_path, prompt_params=params, image_size="1K", aspect_ratio="1:1"
                )
            except subprocess.TimeoutExpired as exc:
                raise AiTimeoutError("gemini-api surface synthesis timed out") from exc

        maps = extract_surface_maps(raw_path, IngestParams(make_seamless=True))
        save_maps(maps, out_dir, str(raw_path))
    except Exception as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        if isinstance(exc, AiError):
            raise
        raise AiExecutionError(str(exc)) from exc

    base_url = f"assets/surfaces/{run_id}"
    return {
        "id": run_id,
        "normalUrl": f"{base_url}/normal.png",
        "heightUrl": f"{base_url}/height_16bit.png",
        "sourceUrl": f"{base_url}/source.jpg",
    }


def _load_fal_key() -> str | None:
    """Return FAL_KEY from process env or repo .env, if present."""
    key = os.environ.get("FAL_KEY", "").strip()
    if key:
        return key
    for env_path in (Path.cwd() / ".env",):
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("FAL_KEY="):
                val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return None


def get_ai_status() -> dict[str, Any]:
    """Report which AI backend is currently available."""
    has_fal = _load_fal_key() is not None
    cli_found = bool(shutil.which("gemini-api"))
    return {
        "engine": "fal" if has_fal else "nano-banana",
        "label": "FAL REALTIME" if has_fal else "NANO BANANA",
        "available": cli_found,
        "cliFound": cli_found,
        "reason": "" if cli_found else "gemini-api CLI not found on PATH",
    }


def _decode_data_url(data_url: str) -> bytes:
    if "," not in data_url:
        raise AiInputError("Invalid imageDataUrl: missing base64 header")
    _, b64 = data_url.split(",", 1)
    if not b64.strip():
        raise AiInputError("Invalid imageDataUrl: empty base64 payload")
    try:
        return base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AiInputError(f"Invalid imageDataUrl base64 encoding: {exc}") from exc


def _detect_poster_bbox(
    orig_f32: NDArray[np.float32],
    threshold: float = 0.045,
    pad: int = 2,
) -> tuple[int, int, int, int]:
    """Return tight (x0, y0, x1, y1) bbox of non-black poster pixels, or full frame."""
    h, w, _ = orig_f32.shape
    mask = orig_f32.max(axis=2) > threshold
    ys, xs = np.nonzero(mask)
    if xs.size == 0 or ys.size == 0:
        return (0, 0, w, h)
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    bw, bh = x1 - x0, y1 - y0
    if bw < w * 0.05 or bh < h * 0.05 or (bw * bh) > (w * h * 0.96):
        return (0, 0, w, h)
    return (x0, y0, x1, y1)


def _align_crop_translation(
    orig_crop: NDArray[np.float32],
    ai_crop: NDArray[np.float32],
    max_shift: int = 16,
) -> NDArray[np.float32]:
    """Align AI crop to original crop using Hann-windowed 2D FFT phase correlation."""
    h, w, _ = orig_crop.shape
    luma_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    a = np.tensordot(orig_crop, luma_w, axes=([-1], [0]))
    b = np.tensordot(ai_crop, luma_w, axes=([-1], [0]))
    a -= float(a.mean())
    b -= float(b.mean())

    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa = np.fft.fft2(a * win)
    fb = np.fft.fft2(b * win)
    cross = fa * np.conj(fb)
    denom = np.abs(cross) + 1e-8
    corr = np.fft.ifft2(cross / denom).real
    corr = np.fft.fftshift(corr)

    cy, cx = h // 2, w // 2
    y_lo, y_hi = max(0, cy - max_shift), min(h, cy + max_shift + 1)
    x_lo, x_hi = max(0, cx - max_shift), min(w, cx + max_shift + 1)
    window = corr[y_lo:y_hi, x_lo:x_hi]
    py, px = np.unravel_index(int(np.argmax(window)), window.shape)
    iy, ix = y_lo + int(py), x_lo + int(px)

    # Sub-pixel parabolic peak refinement.
    dy_sub = 0.0
    if 0 < iy < h - 1:
        den = corr[iy - 1, ix] - 2.0 * corr[iy, ix] + corr[iy + 1, ix]
        if abs(den) > 1e-8:
            dy_sub = float(np.clip(0.5 * (corr[iy - 1, ix] - corr[iy + 1, ix]) / den, -0.5, 0.5))
    dx_sub = 0.0
    if 0 < ix < w - 1:
        den = corr[iy, ix - 1] - 2.0 * corr[iy, ix] + corr[iy, ix + 1]
        if abs(den) > 1e-8:
            dx_sub = float(np.clip(0.5 * (corr[iy, ix - 1] - corr[iy, ix + 1]) / den, -0.5, 0.5))

    dy = float(np.clip((iy - cy) + dy_sub, -max_shift, max_shift))
    dx = float(np.clip((ix - cx) + dx_sub, -max_shift, max_shift))
    if abs(dy) < 0.05 and abs(dx) < 0.05:
        return ai_crop

    shifted = np.empty_like(ai_crop)
    for c in range(ai_crop.shape[2]):
        shifted[..., c] = nd_shift(ai_crop[..., c], shift=(dy, dx), order=1, mode="nearest")
    return np.clip(shifted, 0.0, 1.0).astype(np.float32)


def run_ai_polish(web_dir: Path, payload: dict[str, Any]) -> dict[str, str]:
    """Run an image-conditioned photographic wheatpaste polish pass + frequency-locked residual."""
    _require_gemini_cli()
    if not isinstance(payload, dict):
        raise AiInputError("Payload must be a JSON object")

    raw_url = payload.get("imageDataUrl")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise AiInputError("imageDataUrl is required")

    raw_bytes = _decode_data_url(raw_url)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            orig_img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise AiInputError(f"Invalid imageDataUrl image: {exc}") from exc

    ts = int(time.time() * 1000)
    run_id = f"polish_{ts}"
    out_dir = web_dir / "assets" / "ai_cache" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        orig_path = out_dir / "input.jpg"
        orig_img.save(orig_path, quality=94)

        orig_f32 = np.asarray(orig_img, dtype=np.float32) / 255.0
        x0, y0, x1, y1 = _detect_poster_bbox(orig_f32)
        is_cropped = (x0, y0, x1, y1) != (0, 0, orig_img.width, orig_img.height)
        crop_img = orig_img.crop((x0, y0, x1, y1)) if is_cropped else orig_img
        crop_path = out_dir / "input_crop.jpg"
        crop_img.save(crop_path, quality=94)

        ai_path = out_dir / "polished_raw.jpg"
        aspect = _closest_aspect_ratio(crop_img.width, crop_img.height)
        ref_paths = _wheatpaste_ref_paths(web_dir)
        prompt = (
            "Image 1 is the exact poster artwork, typography, layout, tears, and zoom framing to "
            "preserve 1:1 with zero zoom, zero crop, zero layout drift, and zero added imagery. "
            "Image 2 is a blank white reference photograph of real dry wheatpasted newsprint: "
            "sample ONLY its dead-matte uncoated 80gsm paper grain, fine dry horizontal and "
            "organic wheatpaste crinkles, and subtle dried starch texture, and apply them onto "
            "Image 1. Use flat, even overcast documentary daylight (NOT cinematic sunset lighting, "
            "NOT glossy plastic sheen, NOT dramatic HDR), with crisp matte white delaminated "
            "backing fibres along the existing tear edges and honest natural ink absorption."
        )

        env = os.environ.copy()
        env.pop("GEMINI_API_KEY", None)
        cmd = [
            "gemini-api",
            "image",
            prompt,
            "-i",
            str(crop_path),
        ]
        for ref_p in ref_paths:
            cmd.extend(["-i", str(ref_p)])
        cmd.extend([
            "--aspect-ratio",
            aspect,
            "--image-size",
            "1K",
            "--out",
            str(ai_path),
        ])
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=_AI_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired as exc:
            raise AiTimeoutError("gemini-api polish timed out") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise AiExecutionError(f"gemini-api polish failed (exit {proc.returncode}): {detail}")
        if not ai_path.exists():
            raise AiExecutionError(f"gemini-api polish output missing: {ai_path}")

        crop_w, crop_h = crop_img.size
        with Image.open(ai_path) as raw_ai_img:
            ai_img = raw_ai_img.convert("RGB")
        if ai_img.size != (crop_w, crop_h):
            ai_img = ai_img.resize((crop_w, crop_h), Image.Resampling.LANCZOS)

        orig_crop_f32 = orig_f32[y0:y1, x0:x1]
        ai_crop_f32 = np.asarray(ai_img, dtype=np.float32) / 255.0
        ai_crop_aligned = _align_crop_translation(orig_crop_f32, ai_crop_f32)

        # Mask empty margins (for rotated/3D views) so AI cannot outpaint into black borders.
        crop_max = orig_crop_f32.max(axis=2, keepdims=True)
        margin_mask = (crop_max > 0.055).astype(np.float32)
        margin_mask = gaussian_filter(margin_mask, sigma=(1.2, 1.2, 0.0)).astype(np.float32)

        ai_crop_masked = orig_crop_f32 * (1.0 - margin_mask) + ai_crop_aligned * margin_mask
        full_polished = orig_f32.copy()
        full_polished[y0:y1, x0:x1] = ai_crop_masked

        polished_path = out_dir / "polished.jpg"
        ai_u8 = np.round(np.clip(full_polished, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(ai_u8, mode="RGB").save(polished_path, quality=92)

        locked_crop = frequency_lock_composite(
            orig_crop_f32,
            ai_crop_masked,
            sigma=3.2,
            hi_weight=0.95,
            lo_weight=0.45,
        )
        locked_crop_masked = orig_crop_f32 * (1.0 - margin_mask) + locked_crop * margin_mask
        full_residual = orig_f32.copy()
        full_residual[y0:y1, x0:x1] = locked_crop_masked

        residual_path = out_dir / "residual.jpg"
        locked_u8 = np.round(np.clip(full_residual, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(locked_u8, mode="RGB").save(residual_path, quality=92)
    except Exception as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        if isinstance(exc, AiError):
            raise
        raise AiExecutionError(str(exc)) from exc

    base_url = f"assets/ai_cache/{run_id}"
    return {
        "id": run_id,
        "polishedUrl": f"{base_url}/polished.jpg",
        "residualUrl": f"{base_url}/residual.jpg",
    }


def _clamp_uv(val: Any, default: float = 0.5) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return float(max(0.02, min(0.98, f)))


def _clamp_range(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return float(max(lo, min(hi, f)))


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise AiExecutionError(f"AI Weather returned non-JSON output: {raw_text[:240]}")
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise AiExecutionError(f"AI Weather returned invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise AiExecutionError("AI Weather JSON root must be an object")
    return obj


def _sanitise_polyline(raw_pts: Any, min_pts: int = 2, max_pts: int = 7) -> list[list[float]]:
    if not isinstance(raw_pts, list):
        return []
    out: list[list[float]] = []
    for pt in raw_pts[:max_pts]:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out.append([_clamp_uv(pt[0]), _clamp_uv(pt[1])])
    return out if len(out) >= min_pts else []


def plan_ai_weathering(web_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Inspect poster artwork with Gemini Vision and emit a live WebGL2 weathering plan."""
    _require_gemini_cli()
    if not isinstance(payload, dict):
        raise AiInputError("Payload must be a JSON object")

    raw_url = payload.get("imageDataUrl")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise AiInputError("imageDataUrl is required")

    raw_bytes = _decode_data_url(raw_url)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            poster_img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise AiInputError(f"Invalid imageDataUrl image: {exc}") from exc

    poster_f32 = np.asarray(poster_img, dtype=np.float32) / 255.0
    x0, y0, x1, y1 = _detect_poster_bbox(poster_f32)
    if (x0, y0, x1, y1) != (0, 0, poster_img.width, poster_img.height):
        poster_img = poster_img.crop((x0, y0, x1, y1))

    max_dim = 768
    w, h = poster_img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        poster_img = poster_img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )

    ts = int(time.time() * 1000)
    out_dir = web_dir / "assets" / "ai_cache" / f"weather_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / "poster.jpg"

    layer_count = int(_clamp_range(payload.get("layerCount"), 1.0, 5.0, 2.0))
    max_depth = max(0, layer_count - 2)
    variation = int(_clamp_range(payload.get("variation"), 1.0, 999.0, 1.0))
    variation_hints = (
        "Focus tears on the bottom-right and upper-left open corners.",
        "Focus tears along the left and right outer margins with one diagonal lower rip.",
        "Focus tears on the bottom edge and top-right corner with heavier mid-sheet blisters.",
        "Focus tears in two asymmetric edge notches plus a small corner peel.",
    )
    var_hint = variation_hints[(variation - 1) % len(variation_hints)]

    prompt = (
        "This image is the current live [0,1] x [0,1] wheatpaste poster state (zero outer "
        "borders): (0,0) is top-left, (1,1) is bottom-right. It may already have manual tears, "
        "blisters, or exposed under-layers. Add complementary wheatpaste weathering ON TOP of "
        "what is already there — do not describe preserving anything, and never repeat existing "
        "blank holes. "
        f"Variation #{variation}: {var_hint} "
        "Return STRICT JSON ONLY (no markdown fences, no commentary) matching this exact "
        "schema:\n"
        "{\n"
        '  "rationale": "One short sentence naming what you added (e.g. Added upper-right '
        'blisters, two diagonal creases, and a lower-left secondary tear).",\n'
        f'  "tears": [{{"points": [[u,v], ...4-7 pts], "brushMm": 18-44, '
        f'"depth": 0..{max_depth}}}],\n'
        '  "blisters": [{"points": [[u,v], ...2-4 pts], "brushMm": 24-52, '
        '"intensity": 0.22-0.48}],\n'
        '  "creases": [{"x0": u, "y0": v, "x1": u, "y1": v, "sharpness": 0.45-0.85}],\n'
        '  "paste": [{"points": [[u,v], ...2-4 pts], "brushMm": 32-60, "load": 0.45-0.85}]\n'
        "}\n"
        "Include 1-2 new tears (complementing existing rips), 3-5 blisters, 2-4 creases, "
        "and 2-3 paste streaks."
    )

    try:
        poster_img.save(tmp_path, quality=88)
        env = os.environ.copy()
        env.pop("GEMINI_API_KEY", None)
        cmd = ["gemini-api", "analyze", "-i", str(tmp_path), prompt]
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=45,
            )
        except subprocess.TimeoutExpired as exc:
            raise AiTimeoutError("gemini-api analyze timed out after 45s") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise AiExecutionError(f"gemini-api analyze failed (exit {proc.returncode}): {detail}")

        parsed = _extract_json_object(proc.stdout)

        tears: list[dict[str, Any]] = []
        for item in (parsed.get("tears") or [])[:5]:
            if not isinstance(item, dict):
                continue
            pts = _sanitise_polyline(item.get("points"), min_pts=2, max_pts=7)
            if not pts:
                continue
            if "depth" in item:
                depth = int(_clamp_range(item.get("depth"), 0.0, float(max_depth), 0.0))
            else:
                depth = 1 if (item.get("layer") == "second" and max_depth >= 1) else 0
            tears.append(
                {
                    "points": pts,
                    "brushMm": _clamp_range(item.get("brushMm"), 14.0, 56.0, 28.0),
                    "depth": depth,
                    "layer": "top" if depth == 0 else "second",
                }
            )

        blisters: list[dict[str, Any]] = []
        for item in (parsed.get("blisters") or [])[:6]:
            if not isinstance(item, dict):
                continue
            pts = _sanitise_polyline(item.get("points"), min_pts=2, max_pts=5)
            if not pts:
                continue
            blisters.append(
                {
                    "points": pts,
                    "brushMm": _clamp_range(item.get("brushMm"), 20.0, 60.0, 36.0),
                    "intensity": _clamp_range(item.get("intensity"), 0.12, 0.55, 0.30),
                }
            )

        creases: list[dict[str, Any]] = []
        for item in (parsed.get("creases") or [])[:5]:
            if not isinstance(item, dict):
                continue
            creases.append(
                {
                    "x0": _clamp_uv(item.get("x0")),
                    "y0": _clamp_uv(item.get("y0")),
                    "x1": _clamp_uv(item.get("x1")),
                    "y1": _clamp_uv(item.get("y1")),
                    "sharpness": _clamp_range(item.get("sharpness"), 0.30, 0.92, 0.65),
                }
            )

        paste: list[dict[str, Any]] = []
        for item in (parsed.get("paste") or [])[:4]:
            if not isinstance(item, dict):
                continue
            pts = _sanitise_polyline(item.get("points"), min_pts=2, max_pts=5)
            if not pts:
                continue
            paste.append(
                {
                    "points": pts,
                    "brushMm": _clamp_range(item.get("brushMm"), 24.0, 68.0, 44.0),
                    "load": _clamp_range(item.get("load"), 0.25, 0.92, 0.62),
                }
            )

        if not (tears or blisters or creases or paste):
            raise AiExecutionError("AI Weather returned zero valid weathering operations")

        rationale = str(parsed.get("rationale") or "Applied composition-aware weathering.").strip()
        return {
            "id": f"weather_{ts}",
            "rationale": rationale[:220],
            "tears": tears,
            "blisters": blisters,
            "creases": creases,
            "paste": paste,
        }
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
