"""Public exports for surface-lab."""

from surface_lab.compositor import apply_surface, make_test_poster
from surface_lab.surface_ingest import (
    build_surface_prompt,
    extract_surface_maps,
    generate_ai_surface,
)
from surface_lab.types import CompositeParams, IngestParams, SurfaceMaps, SurfacePromptParams

__all__ = [
    "CompositeParams",
    "IngestParams",
    "SurfaceMaps",
    "SurfacePromptParams",
    "apply_surface",
    "build_surface_prompt",
    "extract_surface_maps",
    "generate_ai_surface",
    "make_test_poster",
]
