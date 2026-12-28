"""Thin stdio MCP server exposing the 10-knob AI-first surface-lab engine."""

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from surface_lab.cli import _load_maps_for_apply, _run_apply, save_maps
from surface_lab.surface_ingest import extract_surface_maps, generate_ai_surface
from surface_lab.types import CompositeParams, IngestParams, SurfacePromptParams

mcp = FastMCP("surface-lab")


@mcp.tool()
def generate_ai_flyposter_surface(
    out_dir: str,
    paper_stock: str = "80gsm_newsprint",
    paste_load: str = "medium",
    blister_density: str = "medium",
    wrinkle_sharpness: str = "crisp_creases",
    weathering: str = "fresh_clean",
    image_size: str = "2K",
) -> str:
    """Generate a photographic blank surface via gemini-api and extract seamless PBR/PSD maps."""
    out = Path(out_dir)
    raw_path = out / "surface_raw.png"
    prompt_params = SurfacePromptParams(
        paper_stock=paper_stock,
        paste_load=paste_load,
        blister_density=blister_density,
        wrinkle_sharpness=wrinkle_sharpness,
        weathering=weathering,
    )
    generate_ai_surface(raw_path, prompt_params=prompt_params, image_size=image_size)
    maps = extract_surface_maps(raw_path, IngestParams(make_seamless=True))
    files = save_maps(maps, out, str(raw_path))
    return json.dumps({"surface_raw_png": str(raw_path), **files}, indent=2)


@mcp.tool()
def ingest_surface_image(
    input_path: str,
    out_dir: str,
    make_seamless: bool = True,
) -> str:
    """Extract PBR and Photoshop Displace PSD maps from any real macro photo or LoRA output."""
    maps = extract_surface_maps(Path(input_path), IngestParams(make_seamless=make_seamless))
    files = save_maps(maps, Path(out_dir), input_path)
    return json.dumps(files, indent=2)


@mcp.tool()
def apply_surface_to_poster(
    maps_dir: str,
    out_dir: str,
    artwork_path: str = "",
    relief_bend_px: float = 5.5,
    type_guard: float = 0.65,
    ink_absorption: float = 0.85,
    crest_sheen: float = 0.30,
    ink_bleed_px: float = 0.65,
) -> str:
    """Apply saved photographic surface maps onto artwork with linear light & type guard."""
    maps = _load_maps_for_apply(Path(maps_dir))
    comp = CompositeParams(
        relief_bend_px=relief_bend_px,
        type_guard=type_guard,
        ink_absorption=ink_absorption,
        crest_sheen=crest_sheen,
        ink_bleed_px=ink_bleed_px,
    )
    files = _run_apply(maps, Path(out_dir), artwork_path, comp)
    return json.dumps(files, indent=2)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
