"""Test pattern generators for hardware bring-up and UDP protocol verification."""

from __future__ import annotations

import math
from typing import Final

import numpy as np

from .transport import MATRIX_HEIGHT, MATRIX_WIDTH

PATTERN_NAMES: Final[tuple[tuple[str, str], ...]] = (
    ("color_bars", "Color Bars + Scanline"),
    ("gradient", "Animated RGB Gradient"),
    ("chunk_check", "Chunk Alignment Check"),
)


def generate_test_pattern(pattern: str, elapsed_sec: float = 0.0) -> np.ndarray:
    """Generate a (32, 64, 3) uint8 test pattern frame."""
    if pattern == "gradient":
        return _pattern_gradient(elapsed_sec)
    if pattern == "chunk_check":
        return _pattern_chunk_check(elapsed_sec)
    return _pattern_color_bars(elapsed_sec)


def _pattern_color_bars(elapsed_sec: float) -> np.ndarray:
    """8 vertical color bars with a moving horizontal white scanline."""
    frame = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH, 3), dtype=np.uint8)
    bar_colors = (
        (255, 255, 255),  # White
        (255, 255, 0),    # Yellow
        (0, 255, 255),    # Cyan
        (0, 255, 0),      # Green
        (255, 0, 255),    # Magenta
        (255, 0, 0),      # Red
        (0, 0, 255),      # Blue
        (32, 32, 48),     # Dark reference
    )
    bar_width = MATRIX_WIDTH // len(bar_colors)
    for idx, color in enumerate(bar_colors):
        x0 = idx * bar_width
        x1 = x0 + bar_width
        frame[:, x0:x1, :] = color

    # Moving horizontal scanline to verify frame rate & vertical orientation (y=0 top)
    scan_y = int(elapsed_sec * 16.0) % MATRIX_HEIGHT
    frame[scan_y, :, :] = (255, 255, 255)
    # Top-left bright red corner marker (x=0..1, y=0..1)
    frame[0:2, 0:2, :] = (255, 0, 0)
    return frame


def _pattern_gradient(elapsed_sec: float) -> np.ndarray:
    """Smooth animated RGB gradient across X and Y."""
    xs = np.linspace(0.0, 1.0, MATRIX_WIDTH, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, MATRIX_HEIGHT, dtype=np.float32)[:, None]

    phase = float(elapsed_sec) * 1.5
    r = np.broadcast_to(xs, (MATRIX_HEIGHT, MATRIX_WIDTH))
    g = np.broadcast_to(ys, (MATRIX_HEIGHT, MATRIX_WIDTH))
    b = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xs + ys) + phase)

    frame = np.stack((r, g, b), axis=-1)
    return np.clip(np.round(frame * 255.0), 0, 255).astype(np.uint8)


def _pattern_chunk_check(elapsed_sec: float) -> np.ndarray:
    """Color-coded 8-row bands matching UDP chunks 0..3 with moving cursor."""
    frame = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH, 3), dtype=np.uint8)
    chunk_colors = (
        (180, 30, 30),   # Chunk 0: y=0..7  (Red)
        (30, 180, 30),   # Chunk 1: y=8..15 (Green)
        (30, 60, 220),   # Chunk 2: y=16..23 (Blue)
        (200, 160, 20),  # Chunk 3: y=24..31 (Yellow)
    )
    for idx, color in enumerate(chunk_colors):
        y0 = idx * 8
        y1 = y0 + 8
        frame[y0:y1, :, :] = color
        # Subtle dark separator on bottom row of each chunk
        frame[y1 - 1, :, :] = (16, 16, 16)

    # Moving vertical cursor across all 4 chunks to verify tear-free sync
    cursor_x = int(elapsed_sec * 32.0) % MATRIX_WIDTH
    frame[:, cursor_x, :] = (255, 255, 255)
    return frame
