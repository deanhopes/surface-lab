"""Tests for prompt builder, photographic ingest, PSD writer, and linear compositor."""

import base64
import functools
import http.client
import http.server
import io
import json
import shutil
import socket
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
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


def test_frequency_lock_composite_preserves_shape_and_low_freq() -> None:
    from surface_lab.studio_ai import frequency_lock_composite

    h, w = 64, 64
    orig = np.full((h, w, 3), 0.2, dtype=np.float32)
    orig[:, w // 2 :, :] = 0.85

    rng = np.random.default_rng(7)
    ai_detail = rng.normal(0.0, 0.06, size=(h, w, 3)).astype(np.float32)
    ai = np.clip(orig + ai_detail, 0.0, 1.0)

    out = frequency_lock_composite(orig, ai, sigma=3.2)
    assert out.shape == orig.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert abs(float(out[:, :16, :].mean()) - 0.2) < 0.03
    assert abs(float(out[:, 48:, :].mean()) - 0.85) < 0.03
    assert float(out[:, :16, :].std()) > 0.01


def test_detect_poster_bbox_crops_letterbox() -> None:
    from surface_lab.studio_ai import _detect_poster_bbox

    frame = np.zeros((200, 160, 3), dtype=np.float32)
    frame[40:160, 30:130, :] = 0.8
    x0, y0, x1, y1 = _detect_poster_bbox(frame, threshold=0.045, pad=2)
    assert (x0, y0, x1, y1) == (28, 38, 132, 162)


def test_align_crop_translation_recovers_shift() -> None:
    from scipy.ndimage import shift as nd_shift

    from surface_lab.studio_ai import _align_crop_translation

    rng = np.random.default_rng(42)
    base = np.zeros((128, 128, 3), dtype=np.float32)
    base[24:104, 24:104, :] = 0.25
    base[44:84, 44:84, :] = 0.9
    base += rng.normal(0.0, 0.015, size=base.shape).astype(np.float32)
    base = np.clip(base, 0.0, 1.0)

    shifted = np.empty_like(base)
    for c in range(3):
        shifted[..., c] = nd_shift(base[..., c], shift=(5.0, -4.0), order=1, mode="nearest")

    aligned = _align_crop_translation(base, shifted, max_shift=16)
    raw_mse = float(np.mean((base[16:-16, 16:-16] - shifted[16:-16, 16:-16]) ** 2))
    aligned_mse = float(np.mean((base[16:-16, 16:-16] - aligned[16:-16, 16:-16]) ** 2))
    assert aligned_mse < raw_mse * 0.15


def test_get_ai_status_reports_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    from surface_lab.studio_ai import get_ai_status

    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/local/bin/gemini-api")
    status = get_ai_status()
    assert status["engine"] in {"fal", "nano-banana"}
    assert bool(status["label"])
    assert status["cliFound"] is True
    assert status["available"] is True
    assert status["reason"] == ""

    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    missing = get_ai_status()
    assert missing["engine"] in {"fal", "nano-banana"}
    assert bool(missing["label"])
    assert missing["cliFound"] is False
    assert missing["available"] is False
    assert "gemini-api" in missing["reason"]


def _make_png_data_url(size: int = 32) -> str:
    img = Image.new("RGB", (size, size), (210, 200, 190))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_synthesise_pbr_surface_requires_cli_before_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from surface_lab import studio_ai

    web_dir = tmp_path / "web"
    web_dir.mkdir()
    fallback_called = False

    def _fail_if_called(*args: object, **kwargs: object) -> Path:
        nonlocal fallback_called
        fallback_called = True
        raise AssertionError("generate_ai_surface fallback must not run when gemini-api is missing")

    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setattr(studio_ai, "generate_ai_surface", _fail_if_called)

    with pytest.raises(studio_ai.AiUnavailableError) as exc_info:
        studio_ai.synthesise_pbr_surface(web_dir, {})

    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "AI_UNAVAILABLE"
    assert not fallback_called
    assert not (web_dir / "assets" / "surfaces").exists()


def test_synthesise_pbr_surface_timeout_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from surface_lab import studio_ai

    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    _write_fixture_photo(refs_dir / "ref_24.jpg", size=32)
    web_dir = tmp_path / "web"
    web_dir.mkdir()

    seen_timeouts: list[object] = []

    def _timeout_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_timeouts.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd="gemini-api", timeout=90)

    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/local/bin/gemini-api")
    monkeypatch.setattr(studio_ai.subprocess, "run", _timeout_run)

    with pytest.raises(studio_ai.AiTimeoutError) as exc_info:
        studio_ai.synthesise_pbr_surface(web_dir, {})

    assert exc_info.value.status_code == 504
    assert exc_info.value.code == "AI_TIMEOUT"
    assert seen_timeouts == [90]
    surfaces_dir = web_dir / "assets" / "surfaces"
    assert not surfaces_dir.exists() or list(surfaces_dir.iterdir()) == []


def test_synthesise_pbr_surface_fallback_timeout_cleans_out_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from surface_lab import studio_ai, surface_ingest

    web_dir = tmp_path / "web"
    web_dir.mkdir()
    seen_timeouts: list[object] = []

    def _subprocess_timeout(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_timeouts.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd="gemini-api", timeout=90)

    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/local/bin/gemini-api")
    monkeypatch.setattr(surface_ingest.subprocess, "run", _subprocess_timeout)

    with pytest.raises(studio_ai.AiTimeoutError) as exc_info:
        studio_ai.synthesise_pbr_surface(web_dir, {})

    assert exc_info.value.status_code == 504
    assert exc_info.value.code == "AI_TIMEOUT"
    assert seen_timeouts == [90]
    surfaces_dir = web_dir / "assets" / "surfaces"
    assert list(surfaces_dir.iterdir()) == []

    # Also verify fallback after non-zero direct gemini-api call passes timeout=90
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    _write_fixture_photo(refs_dir / "ref_24.jpg", size=32)
    calls: list[tuple[str, object]] = []

    def _dispatch_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        cmd = args[0] if args else kwargs.get("args", [])
        if isinstance(cmd, list) and "-i" in cmd:
            calls.append(("direct", kwargs.get("timeout")))
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="failed")
        calls.append(("fallback", kwargs.get("timeout")))
        raise subprocess.TimeoutExpired(cmd="gemini-api", timeout=90)

    monkeypatch.setattr(subprocess, "run", _dispatch_run)

    with pytest.raises(studio_ai.AiTimeoutError):
        studio_ai.synthesise_pbr_surface(web_dir, {})

    assert calls == [("direct", 90), ("fallback", 90)]
    assert list(surfaces_dir.iterdir()) == []


def test_run_ai_polish_validation_timeout_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from surface_lab import studio_ai

    web_dir = tmp_path / "web"
    web_dir.mkdir()

    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    with pytest.raises(studio_ai.AiUnavailableError):
        studio_ai.run_ai_polish(web_dir, {"imageDataUrl": _make_png_data_url()})

    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/local/bin/gemini-api")

    with pytest.raises(studio_ai.AiInputError) as exc_missing:
        studio_ai.run_ai_polish(web_dir, {})
    assert exc_missing.value.code == "INVALID_INPUT"

    with pytest.raises(studio_ai.AiInputError) as exc_b64:
        studio_ai.run_ai_polish(web_dir, {"imageDataUrl": "data:image/png;base64,!!!not-b64!!!"})
    assert exc_b64.value.code == "INVALID_INPUT"

    bad_bytes = base64.b64encode(b"not an image").decode("ascii")
    with pytest.raises(studio_ai.AiInputError) as exc_img:
        studio_ai.run_ai_polish(web_dir, {"imageDataUrl": f"data:image/png;base64,{bad_bytes}"})
    assert exc_img.value.code == "INVALID_INPUT"

    seen_timeouts: list[object] = []

    def _timeout_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_timeouts.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd="gemini-api", timeout=90)

    monkeypatch.setattr(studio_ai.subprocess, "run", _timeout_run)
    with pytest.raises(studio_ai.AiTimeoutError) as exc_to:
        studio_ai.run_ai_polish(web_dir, {"imageDataUrl": _make_png_data_url()})
    assert exc_to.value.status_code == 504
    assert exc_to.value.code == "AI_TIMEOUT"
    assert seen_timeouts == [90]

    cache_dir = web_dir / "assets" / "ai_cache"
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []


def _start_test_studio_server(web_dir: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    from surface_lab.cli import _NoCacheHandler

    handler = functools.partial(_NoCacheHandler, directory=str(web_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, int(server.server_address[1])


def _post_raw(port: int, path: str, body: bytes) -> tuple[int, dict[str, object]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        return resp.status, data
    finally:
        conn.close()


def test_studio_http_handler_validation_errors_and_query_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from surface_lab import studio_ai

    web_dir = tmp_path / "web"
    web_dir.mkdir()
    server, port = _start_test_studio_server(web_dir)

    try:
        monkeypatch.setattr(shutil, "which", lambda cmd: None)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ai-status?t=42") as resp:
            assert resp.status == 200
            status_data = json.loads(resp.read().decode("utf-8"))
        assert status_data["available"] is False
        assert status_data["cliFound"] is False
        assert "gemini-api" in status_data["reason"]

        # Query-string normalization on POST reaches /api/ai-surface -> 503 AI_UNAVAILABLE
        code, body = _post_raw(port, "/api/ai-surface?t=99", b"{}")
        assert code == 503
        assert body["code"] == "AI_UNAVAILABLE"
        assert body["hint"]

        # Invalid JSON -> 400 INVALID_INPUT
        code, body = _post_raw(port, "/api/ai-surface", b"{not-json")
        assert code == 400
        assert body["code"] == "INVALID_INPUT"

        # Non-dict JSON -> 400 INVALID_INPUT
        code, body = _post_raw(port, "/api/ai-polish", b'["array"]')
        assert code == 400
        assert body["code"] == "INVALID_INPUT"

        # Bad image payload -> 400 INVALID_INPUT
        monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/local/bin/gemini-api")
        code, body = _post_raw(
            port,
            "/api/ai-polish?v=1",
            json.dumps({"imageDataUrl": "data:image/png;base64,not_valid_base64!"}).encode("utf-8"),
        )
        assert code == 400
        assert body["code"] == "INVALID_INPUT"

        # Timeout mapping -> 504 AI_TIMEOUT
        monkeypatch.setattr(
            studio_ai.subprocess,
            "run",
            lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("gemini-api", 90)),
        )
        code, body = _post_raw(
            port,
            "/api/ai-polish",
            json.dumps({"imageDataUrl": _make_png_data_url()}).encode("utf-8"),
        )
        assert code == 504
        assert body["code"] == "AI_TIMEOUT"

        # Oversize Content-Length -> 413 INVALID_INPUT (checked before reading body)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            req = (
                "POST /api/ai-polish HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Content-Length: 25000001\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            sock.sendall(req)
            raw_resp = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                raw_resp += chunk
        header_part, _, json_part = raw_resp.partition(b"\r\n\r\n")
        assert b"413" in header_part.splitlines()[0]
        oversize_body = json.loads(json_part.decode("utf-8"))
        assert oversize_body["code"] == "INVALID_INPUT"
    finally:
        server.shutdown()
        server.server_close()


def test_studio_http_handler_ignores_broken_pipe() -> None:
    from surface_lab.cli import _NoCacheHandler

    class _DummyWfile:
        def write(self, data: bytes) -> int:
            raise BrokenPipeError("client disconnected")

    handler = _NoCacheHandler.__new__(_NoCacheHandler)
    handler.wfile = _DummyWfile()
    handler.send_response = lambda code: None  # type: ignore[method-assign]
    handler.send_header = lambda k, v: None  # type: ignore[method-assign]
    handler.end_headers = lambda: None  # type: ignore[method-assign]

    handler._send_json(200, {"ok": True})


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
