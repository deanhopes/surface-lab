"""CLI entry point for surface-lab (10 knobs across ingest, apply, and gate1)."""

import argparse
import functools
import http.server
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from surface_lab.compositor import (
    apply_surface,
    make_test_poster,
    save_before_after,
    save_macro_crop,
    save_tile_2x2_check,
)
from surface_lab.psd_writer import write_psd_gray16, write_psd_rgb8, write_psd_rgb16
from surface_lab.surface_ingest import extract_surface_maps, generate_ai_surface
from surface_lab.types import CompositeParams, IngestParams, SurfaceMaps, SurfacePromptParams


def save_maps(maps: SurfaceMaps, out_dir: Path, source_path: str) -> dict[str, str]:
    """Write all PBR maps and Photoshop Displace PSD files to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)

    source_out = out_dir / "source_seamless.png"
    albedo_path = out_dir / "albedo.png"
    normal_path = out_dir / "normal.png"
    rough_path = out_dir / "roughness.png"
    height_png_path = out_dir / "height_16bit.png"
    height_psd_path = out_dir / "height_16bit.psd"
    disp16_path = out_dir / "displace_xy_16bit.psd"
    disp8_path = out_dir / "displace_xy_8bit.psd"
    tile_path = out_dir / "tile_2x2_check.png"
    manifest_path = out_dir / "manifest.json"

    Image.fromarray(maps.source_rgb, mode="RGB").save(source_out)
    Image.fromarray(maps.albedo, mode="RGB").save(albedo_path)
    Image.fromarray(maps.normal, mode="RGB").save(normal_path)
    Image.fromarray(maps.roughness, mode="L").save(rough_path)

    height_u16 = np.clip(np.rint(maps.height * 65535.0), 0, 65535).astype(np.uint16)
    Image.fromarray(height_u16).save(height_png_path)
    write_psd_gray16(height_psd_path, maps.height)

    grad_scale = float(np.percentile(np.hypot(maps.dx, maps.dy), 99.5)) * 2.2 + 1e-6
    r_disp = np.clip(0.5 + maps.dx / grad_scale, 0.0, 1.0).astype(np.float32)
    g_disp = np.clip(0.5 + maps.dy / grad_scale, 0.0, 1.0).astype(np.float32)
    b_disp = np.full_like(r_disp, 0.5, dtype=np.float32)
    write_psd_rgb16(disp16_path, r_disp, g_disp, b_disp)
    write_psd_rgb8(disp8_path, r_disp, g_disp, b_disp)

    save_tile_2x2_check(maps, tile_path)

    h, w = maps.height.shape
    files = {
        "source_seamless_png": str(source_out),
        "albedo_png": str(albedo_path),
        "height_16bit_png": str(height_png_path),
        "height_16bit_psd": str(height_psd_path),
        "displace_xy_16bit_psd": str(disp16_path),
        "displace_xy_8bit_psd": str(disp8_path),
        "normal_png": str(normal_path),
        "roughness_png": str(rough_path),
        "tile_2x2_check_png": str(tile_path),
    }
    manifest = {"source": source_path, "width": w, "height": h, "files": files}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files["manifest_json"] = str(manifest_path)
    return files


def _load_maps_for_apply(maps_dir: Path, params: IngestParams | None = None) -> SurfaceMaps:
    p = params or IngestParams()
    source_rgb = np.asarray(
        Image.open(maps_dir / "source_seamless.png").convert("RGB"), dtype=np.uint8
    )
    albedo = np.asarray(Image.open(maps_dir / "albedo.png").convert("RGB"), dtype=np.uint8)
    normal = np.asarray(Image.open(maps_dir / "normal.png").convert("RGB"), dtype=np.uint8)
    roughness = np.asarray(Image.open(maps_dir / "roughness.png").convert("L"), dtype=np.uint8)
    height_u16 = np.asarray(Image.open(maps_dir / "height_16bit.png"), dtype=np.uint16)
    height = (height_u16.astype(np.float32) / 65535.0).astype(np.float32)

    h, w = height.shape
    disp_sigma = max(12.0, min(h, w) * p.macro_disp_sigma_frac)
    smooth_h = gaussian_filter(height, sigma=disp_sigma, mode="wrap")
    dx = ((np.roll(smooth_h, -1, axis=1) - np.roll(smooth_h, 1, axis=1)) * 0.5).astype(np.float32)
    dy = ((np.roll(smooth_h, -1, axis=0) - np.roll(smooth_h, 1, axis=0)) * 0.5).astype(np.float32)

    tooth_raw = height - gaussian_filter(height, sigma=p.tooth_sigma_px, mode="wrap")
    tooth = np.clip(tooth_raw / (float(np.std(tooth_raw)) + 1e-6), -3.0, 3.0).astype(np.float32)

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


def _run_apply(
    maps: SurfaceMaps,
    out_dir: Path,
    artwork_path: str,
    comp_params: CompositeParams,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    artwork = (
        Image.open(artwork_path) if artwork_path else make_test_poster(size=maps.height.shape[0])
    )

    applied = apply_surface(artwork, maps, comp_params)
    orig_path = out_dir / "poster_original.png"
    applied_path = out_dir / "poster_applied.png"
    macro_path = out_dir / "macro_crop.png"
    split_path = out_dir / "before_after.png"

    artwork.save(orig_path)
    applied.save(applied_path)
    save_macro_crop(applied, maps, macro_path)
    save_before_after(artwork, applied, split_path)

    return {
        "poster_original_png": str(orig_path),
        "poster_applied_png": str(applied_path),
        "macro_crop_png": str(macro_path),
        "before_after_png": str(split_path),
    }


def _add_surface_knobs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--paper-stock", type=str, default="80gsm_newsprint")
    parser.add_argument("--paste-load", type=str, default="medium")
    parser.add_argument("--blister-density", type=str, default="medium")
    parser.add_argument("--wrinkle-sharpness", type=str, default="crisp_creases")
    parser.add_argument("--weathering", type=str, default="fresh_clean")


def _add_bond_knobs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--relief-bend", type=float, default=5.5)
    parser.add_argument("--type-guard", type=float, default=0.65)
    parser.add_argument("--ink-absorption", type=float, default=0.85)
    parser.add_argument("--crest-sheen", type=float, default=0.30)
    parser.add_argument("--ink-bleed", type=float, default=0.65)


MAX_STUDIO_POST_BYTES = 25_000_000


class _NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        super().end_headers()

    def copyfile(self, source: Any, outputfile: Any) -> None:
        try:
            super().copyfile(source, outputfile)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send_json(self, code: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:
        from surface_lab.studio_ai import get_ai_status

        if self.path.split("?", 1)[0] == "/api/ai-status":
            self._send_json(200, get_ai_status())
            return
        try:
            super().do_GET()
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self) -> None:
        from surface_lab.studio_ai import (
            AiError,
            plan_ai_weathering,
            run_ai_polish,
            synthesise_pbr_surface,
        )

        path = self.path.split("?", 1)[0]
        if path not in {"/api/ai-surface", "/api/ai-polish", "/api/ai-weather"}:
            self._send_json(
                404,
                {
                    "error": f"Unknown endpoint: {path}",
                    "code": "INVALID_INPUT",
                    "hint": "Use /api/ai-surface, /api/ai-polish, or /api/ai-weather.",
                },
            )
            return

        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError:
            self._send_json(
                400,
                {
                    "error": f"Invalid Content-Length: {raw_length!r}",
                    "code": "INVALID_INPUT",
                    "hint": "Send a valid integer Content-Length header.",
                },
            )
            return

        if length < 0:
            self._send_json(
                400,
                {
                    "error": "Negative Content-Length is not allowed",
                    "code": "INVALID_INPUT",
                    "hint": "Send a non-negative Content-Length header.",
                },
            )
            return

        if length > MAX_STUDIO_POST_BYTES:
            self._send_json(
                413,
                {
                    "error": f"Payload too large ({length} bytes; max {MAX_STUDIO_POST_BYTES})",
                    "code": "INVALID_INPUT",
                    "hint": "Keep request payloads below 25 MB.",
                },
            )
            return

        try:
            raw = self.rfile.read(length) if length > 0 else b"{}"
        except (BrokenPipeError, ConnectionResetError):
            return

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(
                400,
                {
                    "error": f"Invalid JSON payload: {exc}",
                    "code": "INVALID_INPUT",
                    "hint": "Send a UTF-8 encoded JSON object.",
                },
            )
            return

        if not isinstance(data, dict):
            self._send_json(
                400,
                {
                    "error": "JSON payload must be an object",
                    "code": "INVALID_INPUT",
                    "hint": "Send a JSON object payload (e.g. {}).",
                },
            )
            return

        web_dir = Path(self.directory)
        try:
            if path == "/api/ai-surface":
                result = synthesise_pbr_surface(web_dir, data)
            elif path == "/api/ai-weather":
                result = plan_ai_weathering(web_dir, data)
            else:
                result = run_ai_polish(web_dir, data)
            self._send_json(200, result)
        except AiError as exc:
            self._send_json(
                exc.status_code,
                {"error": str(exc), "code": exc.code, "hint": exc.hint},
            )
        except ValueError as exc:
            self._send_json(
                400,
                {
                    "error": str(exc),
                    "code": "INVALID_INPUT",
                    "hint": "Check the request parameters and try again.",
                },
            )
        except Exception as exc:
            self._send_json(
                500,
                {
                    "error": str(exc),
                    "code": "AI_FAILED",
                    "hint": "Check server logs and try again.",
                },
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="surface-lab", description="AI-first print surface engine"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Extract PBR & Photoshop PSD maps from a surface photo")
    p_ing.add_argument("--input", type=Path, required=True)
    p_ing.add_argument("--out", type=Path, required=True)
    p_ing.add_argument("--no-seamless", action="store_true")
    p_ing.add_argument("--json", action="store_true")

    p_app = sub.add_parser("apply", help="Apply extracted maps onto artwork")
    p_app.add_argument("--maps", type=Path, required=True)
    p_app.add_argument("--artwork", type=str, default="")
    p_app.add_argument("--out", type=Path, required=True)
    _add_bond_knobs(p_app)
    p_app.add_argument("--json", action="store_true")

    p_g1 = sub.add_parser("gate1", help="Generate AI flyposter surface and render Gate 1 proof")
    p_g1.add_argument("--input", type=str, default="")
    p_g1.add_argument("--size", type=str, default="2K")
    p_g1.add_argument("--artwork", type=str, default="")
    p_g1.add_argument("--out", type=Path, default=Path("out/gate1_flyposter_v2"))
    _add_surface_knobs(p_g1)
    _add_bond_knobs(p_g1)
    p_g1.add_argument("--json", action="store_true")

    p_stu = sub.add_parser("studio", help="Serve the realtime WebGL2 studio instrument")
    p_stu.add_argument("--effect", type=str, default="wheatpaste")
    p_stu.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    if args.command == "studio":
        root_dir = Path(__file__).resolve().parents[2]
        web_dir = root_dir / "effects" / args.effect / "web"
        if not web_dir.is_dir():
            raise FileNotFoundError(f"Effect web directory not found: {web_dir}")

        handler = functools.partial(_NoCacheHandler, directory=str(web_dir))
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
            print(
                f"Surface Lab ({args.effect}) live at http://localhost:{args.port}",
                flush=True,
            )
            httpd.serve_forever()
        return
    if args.command == "ingest":
        params = IngestParams(make_seamless=not args.no_seamless)
        maps = extract_surface_maps(args.input, params)
        result = save_maps(maps, args.out, str(args.input))
    elif args.command == "apply":
        maps = _load_maps_for_apply(args.maps)
        comp = CompositeParams(
            relief_bend_px=args.relief_bend,
            type_guard=args.type_guard,
            ink_absorption=args.ink_absorption,
            crest_sheen=args.crest_sheen,
            ink_bleed_px=args.ink_bleed,
        )
        result = _run_apply(maps, args.out, args.artwork, comp)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        if args.input:
            raw_path = Path(args.input)
        else:
            raw_path = args.out / "surface_raw.png"
            prompt_params = SurfacePromptParams(
                paper_stock=args.paper_stock,
                paste_load=args.paste_load,
                blister_density=args.blister_density,
                wrinkle_sharpness=args.wrinkle_sharpness,
                weathering=args.weathering,
            )
            generate_ai_surface(raw_path, prompt_params=prompt_params, image_size=args.size)

        maps = extract_surface_maps(raw_path, IngestParams(make_seamless=True))
        map_files = save_maps(maps, args.out, str(raw_path))
        comp = CompositeParams(
            relief_bend_px=args.relief_bend,
            type_guard=args.type_guard,
            ink_absorption=args.ink_absorption,
            crest_sheen=args.crest_sheen,
            ink_bleed_px=args.ink_bleed,
        )
        poster_files = _run_apply(maps, args.out, args.artwork, comp)
        result = {"surface_raw_png": str(raw_path), **map_files, **poster_files}

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for key, value in result.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
