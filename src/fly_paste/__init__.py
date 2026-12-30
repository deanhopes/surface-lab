"""Public exports for fly-paste."""

from fly_paste.compositor import apply_surface, make_test_poster
from fly_paste.surface_ingest import (
    build_surface_prompt,
    extract_surface_maps,
    generate_ai_surface,
)
from fly_paste.types import CompositeParams, IngestParams, SurfaceMaps, SurfacePromptParams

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
