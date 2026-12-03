"""Scrolling waterfall spectrogram visualization effect."""

from __future__ import annotations

import numpy as np

from .base import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    Effect,
    EffectContext,
    register_effect,
)
from .colormaps import COLORMAPS, sample_colormap


@register_effect
class WaterfallEffect(Effect):
    """Time-scrolling spectrogram where newest spectrum row enters at the bottom."""

    effect_id = "waterfall"
    display_name = "Waterfall Spectrogram"
    supported_colormaps = tuple(COLORMAPS.keys())

    def __init__(self, black_floor: float = 0.02) -> None:
        self._black_floor = max(0.0, float(black_floor))
        self._history = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

    def reset(self) -> None:
        self._history.fill(0)

    def render(self, ctx: EffectContext) -> np.ndarray:
        spectrum = np.asarray(ctx.spectrum, dtype=np.float32).reshape(-1)
        if spectrum.size == 0:
            cols = np.zeros(FRAME_WIDTH, dtype=np.float32)
        elif spectrum.size == FRAME_WIDTH:
            cols = spectrum
        else:
            x_old = np.linspace(0.0, 1.0, spectrum.size, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, FRAME_WIDTH, dtype=np.float32)
            cols = np.interp(x_new, x_old, spectrum).astype(np.float32)

        gain = max(0.0, float(ctx.gain))
        levels = np.clip(cols * gain, 0.0, 1.0)
        new_row = sample_colormap(ctx.colormap, levels, black_floor=self._black_floor)

        self._history[:-1] = self._history[1:]
        self._history[-1] = new_row
        return self._history.copy()


__all__ = ["WaterfallEffect"]
