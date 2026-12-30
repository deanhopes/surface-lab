"""Frozen dataclasses for the 10-knob AI-first physical-surface engine."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SurfacePromptParams:
    paper_stock: str = "80gsm_newsprint"
    paste_load: str = "medium"
    blister_density: str = "medium"
    wrinkle_sharpness: str = "crisp_creases"
    weathering: str = "fresh_clean"


@dataclass(frozen=True)
class IngestParams:
    make_seamless: bool = True
    border_blend_ratio: float = 0.08
    macro_disp_sigma_frac: float = 0.018
    tooth_sigma_px: float = 3.0
    max_disp_strain: float = 0.08
    normal_strength: float = 2.8


@dataclass(frozen=True)
class SurfaceMaps:
    source_rgb: NDArray[np.uint8]
    height: NDArray[np.float32]
    tooth: NDArray[np.float32]
    dx: NDArray[np.float32]
    dy: NDArray[np.float32]
    normal: NDArray[np.uint8]
    albedo: NDArray[np.uint8]
    roughness: NDArray[np.uint8]


@dataclass(frozen=True)
class CompositeParams:
    relief_bend_px: float = 5.5
    type_guard: float = 0.65
    ink_absorption: float = 0.85
    crest_sheen: float = 0.30
    ink_bleed_px: float = 0.65
