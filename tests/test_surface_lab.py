"""Tests for prompt builder, photographic ingest, PSD writer, and linear compositor."""

from pathlib import Path

import numpy as np
from PIL import Image

from surface_lab.compositor import apply_surface, make_test_poster
from surface_lab.psd_writer import (
    COLOR_MODE_GRAYSCALE,
    COLOR_MODE_RGB,
    read_psd_header,
    write_psd_gray16,
    write_psd_rgb8,
    write_psd_rgb16,
)
from surface_lab.surface_ingest import (
    build_surface_prompt,
    extract_surface_maps,
    make_toroidal_seamless,
)
from surface_lab.types import CompositeParams, IngestParams, SurfacePromptParams


def _write_fixture_photo(path: Path, size: int = 256) -> Path:
    rng = np.random.default_rng(12)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    wave = 0.08 * np.sin(xx * 18.0 + 2.0 * np.cos(yy * 7.0))
    grain = rng.normal(0.0, 0.02, (size, size)).astype(np.float32)
    base = np.clip(0.88 + wave + grain, 0.0, 1.0)
    rgb = np.stack([base, base * 0.99, base * 0.96], axis=-1)
    Image.fromarray(np.rint(rgb * 255.0).astype(np.uint8), mode="RGB").save(path)
    return path


def test_build_surface_prompt_injects_knobs() -> None:
    prompt = build_surface_prompt(
        SurfacePromptParams(
            paper_stock="135gsm_blueback",
            paste_load="heavy",
            blister_density="dense",
            wrinkle_sharpness="sharp_pinch_folds",
            weathering="aged_ghosted",
        )
    )
    assert "135gsm" in prompt
    assert "wet-out darkening" in prompt
    assert "8-25mm trapped air blisters" in prompt
    assert "pinch-folds" in prompt
    assert "illegible diffuse greyscale" in prompt
    assert "telecentric flat-field 100mm macro lens" in prompt


def test_make_toroidal_seamless_reduces_boundary_jump() -> None:
    size = 128
    ramp = np.linspace(0.2, 0.9, size, dtype=np.float32)[None, :].repeat(size, axis=0)
    img = np.stack([ramp, ramp, ramp], axis=-1)
    raw_jump = float(np.mean(np.abs(img[:, 0] - img[:, -1])))
    seamless = make_toroidal_seamless(img, blend_ratio=0.08)
    new_jump = float(np.mean(np.abs(seamless[:, 0] - seamless[:, -1])))
    assert new_jump < raw_jump * 0.25


def test_extract_surface_maps_tooth_and_shapes(tmp_path: Path) -> None:
    fixture = _write_fixture_photo(tmp_path / "photo.png", size=256)
    maps = extract_surface_maps(fixture, IngestParams(make_seamless=True))
    assert maps.source_rgb.shape == (256, 256, 3)
    assert maps.height.shape == (256, 256)
    assert maps.tooth.shape == (256, 256)
    assert maps.normal.shape == (256, 256, 3)
    assert maps.albedo.shape == (256, 256, 3)
    assert maps.roughness.shape == (256, 256)
    assert abs(float(np.mean(maps.tooth))) < 0.05
    assert np.isfinite(maps.dx).all() and np.isfinite(maps.dy).all()


def test_psd_writer_headers_and_payload(tmp_path: Path) -> None:
    h, w = 32, 48
    r = np.full((h, w), 0.5, dtype=np.float32)
    g = np.linspace(0.0, 1.0, h * w, dtype=np.float32).reshape(h, w)
    b = np.full((h, w), 0.5, dtype=np.float32)

    p_gray = tmp_path / "gray16.psd"
    p_rgb16 = tmp_path / "rgb16.psd"
    p_rgb8 = tmp_path / "rgb8.psd"
    write_psd_gray16(p_gray, g)
    write_psd_rgb16(p_rgb16, r, g, b)
    write_psd_rgb8(p_rgb8, r, g, b)

    hg = read_psd_header(p_gray)
    assert hg["signature"] == b"8BPS"
    assert hg["channels"] == 1
    assert hg["depth"] == 16
    assert hg["color_mode"] == COLOR_MODE_GRAYSCALE
    assert hg["layer_mask_len"] == 0
    assert p_gray.stat().st_size == 40 + h * w * 2

    h16 = read_psd_header(p_rgb16)
    assert h16["channels"] == 3
    assert h16["depth"] == 16
    assert h16["color_mode"] == COLOR_MODE_RGB
    assert h16["layer_mask_len"] == 0
    assert p_rgb16.stat().st_size == 40 + h * w * 3 * 2

    h8 = read_psd_header(p_rgb8)
    assert h8["channels"] == 3
    assert h8["depth"] == 8
    assert h8["color_mode"] == COLOR_MODE_RGB
    assert h8["layer_mask_len"] == 0
    assert p_rgb8.stat().st_size == 40 + h * w * 3


def test_compositor_type_guard_bleed_and_alpha(tmp_path: Path) -> None:
    fixture = _write_fixture_photo(tmp_path / "photo.png", size=256)
    maps = extract_surface_maps(fixture, IngestParams(make_seamless=True))
    poster = make_test_poster(size=256)

    out_full = apply_surface(
        poster,
        maps,
        CompositeParams(relief_bend_px=6.0, type_guard=0.0, ink_bleed_px=0.0),
    )
    out_guard = apply_surface(
        poster,
        maps,
        CompositeParams(relief_bend_px=6.0, type_guard=0.9, ink_bleed_px=0.8),
    )
    assert out_full.mode == "RGB" and out_full.size == (256, 256)
    assert out_guard.mode == "RGB" and out_guard.size == (256, 256)
    diff = float(
        np.mean(
            np.abs(np.asarray(out_full, dtype=np.float32) - np.asarray(out_guard, dtype=np.float32))
        )
    )
    assert diff > 0.1

    rgba = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    rgba.paste((20, 20, 20, 255), (64, 64, 192, 192))
    out_rgba = apply_surface(rgba, maps, CompositeParams(relief_bend_px=6.0))
    assert out_rgba.mode == "RGBA" and out_rgba.size == (256, 256)


def test_no_left_accent_bars_in_web_css() -> None:
    import re

    repo_root = Path(__file__).resolve().parent.parent
    patterns = (
        re.compile(
            r"box-shadow\s*:[^;]*\binset\s+[1-9][\d.]*(?:px|rem|em)\s+0(?:px)?\s+0(?:px)?",
            re.I,
        ),
        re.compile(r"border-left(?:-width)?\s*:\s*[2-9][\d.]*(?:px|rem|em)", re.I),
    )
    hits: list[str] = []
    for css_path in sorted(repo_root.glob("effects/*/web/*.css")):
        for lineno, line in enumerate(css_path.read_text(encoding="utf-8").splitlines(), start=1):
            if any(p.search(line) for p in patterns):
                hits.append(f"{css_path.relative_to(repo_root)}:{lineno}: {line.strip()}")
    assert not hits, (
        "Left accent bars are banned in studio CSS; "
        "use tonal surface fill + uniform border instead.\n" + "\n".join(hits)
    )
