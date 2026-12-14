"""Shared color lookup tables (LUTs) and sampling helpers for 64x32 LED effects."""

from __future__ import annotations

from typing import Final

import numpy as np

from .base import FRAME_HEIGHT


def interpolate_lut(
    stops: list[tuple[float, tuple[int, int, int]]],
    steps: int = FRAME_HEIGHT,
) -> np.ndarray:
    """Build a (steps, 3) uint8 RGB lookup table from normalized color stops [0..1]."""
    positions = np.array([s[0] for s in stops], dtype=np.float32)
    colors = np.array([s[1] for s in stops], dtype=np.float32)
    sample_t = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    lut = np.empty((steps, 3), dtype=np.uint8)
    for ch in range(3):
        vals = np.interp(sample_t, positions, colors[:, ch])
        lut[:, ch] = np.clip(np.round(vals), 0, 255).astype(np.uint8)
    return lut


COLORMAPS: Final[dict[str, tuple[np.ndarray, tuple[int, int, int]]]] = {
    "neon": (
        interpolate_lut(
            [
                (0.00, (0, 210, 255)),    # Electric cyan at base
                (0.45, (30, 255, 110)),   # Vivid green mid
                (0.75, (255, 220, 0)),    # Bright yellow upper-mid
                (1.00, (255, 30, 90)),    # Hot neon red-pink top
            ]
        ),
        (255, 255, 255),
    ),
    "fire": (
        interpolate_lut(
            [
                (0.00, (120, 0, 0)),      # Deep crimson
                (0.40, (235, 55, 0)),     # Bright red-orange
                (0.75, (255, 165, 0)),    # Amber orange
                (1.00, (255, 245, 120)),  # Hot yellow
            ]
        ),
        (255, 255, 230),
    ),
    "cyan_magenta": (
        interpolate_lut(
            [
                (0.00, (20, 40, 255)),    # Deep electric blue
                (0.45, (0, 230, 255)),    # Bright cyan
                (0.75, (180, 40, 255)),   # Vivid violet
                (1.00, (255, 20, 190)),   # Hot magenta
            ]
        ),
        (255, 230, 255),
    ),
    "matrix": (
        interpolate_lut(
            [
                (0.00, (0, 70, 25)),      # Dark emerald
                (0.50, (0, 210, 70)),     # Classic matrix green
                (0.85, (110, 255, 120)),  # Bright lime
                (1.00, (210, 255, 210)),  # Pale white-green
            ]
        ),
        (235, 255, 235),
    ),
    "aurora": (
        interpolate_lut(
            [
                (0.00, (42, 24, 145)),
                (0.24, (0, 190, 145)),
                (0.52, (0, 235, 255)),
                (0.78, (175, 70, 255)),
                (1.00, (255, 248, 255)),
            ]
        ),
        (255, 248, 255),
    ),
    "synthwave": (
        interpolate_lut(
            [
                (0.00, (48, 12, 110)),
                (0.35, (175, 20, 145)),
                (0.62, (255, 40, 125)),
                (0.84, (255, 125, 30)),
                (1.00, (255, 225, 70)),
            ]
        ),
        (255, 245, 200),
    ),
    "sunset_gold": (
        interpolate_lut(
            [
                (0.00, (110, 15, 95)),
                (0.35, (235, 55, 80)),
                (0.70, (255, 165, 30)),
                (1.00, (255, 245, 190)),
            ]
        ),
        (255, 255, 240),
    ),
}

COLORMAP_LABELS: Final[dict[str, str]] = {
    "neon": "Neon Spectrum",
    "fire": "Fire",
    "cyan_magenta": "Cyan-Magenta",
    "matrix": "Matrix Green",
    "aurora": "Aurora",
    "synthwave": "Synthwave",
    "sunset_gold": "Sunset Gold",
}


def get_colormap(name: str) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Return (lut, peak_color) for a colormap name, falling back to 'neon'."""
    return COLORMAPS.get(name, COLORMAPS["neon"])


def sample_colormap(
    name: str,
    values: np.ndarray,
    *,
    black_floor: float = 0.0,
) -> np.ndarray:
    """Sample RGB uint8 colors for normalized [0..1] values, optionally fading low levels to black."""
    lut, _ = get_colormap(name)
    vals = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    indices = np.clip(np.round(vals * (len(lut) - 1)), 0, len(lut) - 1).astype(np.intp)
    rgb = lut[indices].astype(np.float32)
    if black_floor > 0.0:
        intensity = np.where(vals < black_floor, 0.0, np.power(vals, 0.7)).astype(np.float32)
        rgb = rgb * intensity[..., np.newaxis]
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


__all__ = [
    "COLORMAPS",
    "COLORMAP_LABELS",
    "get_colormap",
    "interpolate_lut",
    "sample_colormap",
]
