"""Zero-dependency Adobe Photoshop PSD writer for flattened Displace & height maps."""

import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

PSD_SIGNATURE = b"8BPS"
COLOR_MODE_GRAYSCALE = 1
COLOR_MODE_RGB = 3


def _write_psd(
    path: Path,
    channels_data: list[bytes],
    width: int,
    height: int,
    depth: int,
    color_mode: int,
) -> None:
    if depth not in (8, 16):
        raise ValueError(f"Unsupported PSD bit depth: {depth}")
    num_channels = len(channels_data)
    if num_channels not in (1, 3):
        raise ValueError(f"Unsupported PSD channel count: {num_channels}")

    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        ">4sH6sHIIHH",
        PSD_SIGNATURE,
        1,  # Version 1 (standard PSD)
        b"\x00" * 6,
        num_channels,
        height,
        width,
        depth,
        color_mode,
    )
    # Empty Color Mode Data, Image Resources, and Layer/Mask sections (flattened PSD).
    empty_sections = struct.pack(">III", 0, 0, 0)
    compression_raw = struct.pack(">H", 0)

    with path.open("wb") as f:
        f.write(header)
        f.write(empty_sections)
        f.write(compression_raw)
        for ch in channels_data:
            f.write(ch)


def _to_u16_be(array_f32: NDArray[np.float32]) -> bytes:
    clipped = np.clip(array_f32, 0.0, 1.0)
    return np.rint(clipped * 65535.0).astype(">u2").tobytes()


def _to_u8(array_f32: NDArray[np.float32]) -> bytes:
    clipped = np.clip(array_f32, 0.0, 1.0)
    return np.rint(clipped * 255.0).astype(np.uint8).tobytes()


def write_psd_gray16(path: Path, array_f32: NDArray[np.float32]) -> None:
    """Write a flattened 16-bit Grayscale PSD with values in [0, 1]."""
    height, width = array_f32.shape
    _write_psd(path, [_to_u16_be(array_f32)], width, height, 16, COLOR_MODE_GRAYSCALE)


def write_psd_rgb16(
    path: Path,
    r_f32: NDArray[np.float32],
    g_f32: NDArray[np.float32],
    b_f32: NDArray[np.float32],
) -> None:
    """Write a flattened 16-bit RGB PSD (e.g. X/Y displacement in R/G centred at 0.5)."""
    height, width = r_f32.shape
    if g_f32.shape != (height, width) or b_f32.shape != (height, width):
        raise ValueError("RGB channels must have identical shapes")
    _write_psd(
        path,
        [_to_u16_be(r_f32), _to_u16_be(g_f32), _to_u16_be(b_f32)],
        width,
        height,
        16,
        COLOR_MODE_RGB,
    )


def write_psd_rgb8(
    path: Path,
    r_f32: NDArray[np.float32],
    g_f32: NDArray[np.float32],
    b_f32: NDArray[np.float32],
) -> None:
    """Write a flattened 8-bit RGB PSD fallback for Photoshop Displace."""
    height, width = r_f32.shape
    if g_f32.shape != (height, width) or b_f32.shape != (height, width):
        raise ValueError("RGB channels must have identical shapes")
    _write_psd(
        path,
        [_to_u8(r_f32), _to_u8(g_f32), _to_u8(b_f32)],
        width,
        height,
        8,
        COLOR_MODE_RGB,
    )


def read_psd_header(path: Path) -> dict[str, int | bytes]:
    """Read header and section lengths from a PSD file for verification."""
    with path.open("rb") as f:
        header = f.read(26)
        if len(header) != 26:
            raise ValueError("File too short to be a valid PSD")
        sig, version, _reserved, channels, height, width, depth, color_mode = struct.unpack(
            ">4sH6sHIIHH", header
        )
        color_len = struct.unpack(">I", f.read(4))[0]
        f.seek(color_len, 1)
        res_len = struct.unpack(">I", f.read(4))[0]
        f.seek(res_len, 1)
        layer_len = struct.unpack(">I", f.read(4))[0]
        f.seek(layer_len, 1)
        compression = struct.unpack(">H", f.read(2))[0]

    return {
        "signature": sig,
        "version": version,
        "channels": channels,
        "height": height,
        "width": width,
        "depth": depth,
        "color_mode": color_mode,
        "color_mode_len": color_len,
        "resources_len": res_len,
        "layer_mask_len": layer_len,
        "compression": compression,
    }
