"""Oscilloscope waveform visualization effect with rising zero-cross trigger."""

from __future__ import annotations

import numpy as np

from .base import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    Effect,
    EffectContext,
    register_effect,
)
from .colormaps import COLORMAPS, get_colormap


@register_effect
class OscilloscopeEffect(Effect):
    """Time-domain waveform trace with rising zero-crossing trigger and phosphor decay."""

    effect_id = "oscilloscope"
    display_name = "Oscilloscope Waveform"
    supported_colormaps = tuple(COLORMAPS.keys())

    def __init__(self, window_samples: int = 256, decay_base: float = 0.65) -> None:
        self._window_samples = max(FRAME_WIDTH, int(window_samples))
        self._decay_base = max(0.0, min(0.99, float(decay_base)))
        self._trail = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.float32)

    def reset(self) -> None:
        self._trail.fill(0.0)

    @staticmethod
    def _find_rising_zero_crossing(samples: np.ndarray, window_len: int) -> int:
        search_limit = samples.size - window_len
        for idx in range(1, search_limit + 1):
            if samples[idx - 1] <= 0.0 < samples[idx]:
                return idx
        return 0

    def render(self, ctx: EffectContext) -> np.ndarray:
        decay = float(self._decay_base ** max(0.0, float(ctx.dt) * 30.0))
        self._trail *= decay

        if ctx.waveform is None:
            samples = np.zeros(self._window_samples, dtype=np.float32)
        else:
            samples = np.asarray(ctx.waveform, dtype=np.float32).reshape(-1)
            if samples.size == 0:
                samples = np.zeros(self._window_samples, dtype=np.float32)

        window_len = min(self._window_samples, samples.size)
        trigger_idx = self._find_rising_zero_crossing(samples, window_len)
        segment = samples[trigger_idx : trigger_idx + window_len]

        x_old = np.linspace(0.0, 1.0, segment.size, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, FRAME_WIDTH, dtype=np.float32)
        wave = np.interp(x_new, x_old, segment).astype(np.float32)

        lut, _ = get_colormap(ctx.colormap)
        gain = max(0.0, float(ctx.gain))

        y_prev = 0
        for x in range(FRAME_WIDTH):
            scaled = float(np.clip(wave[x] * gain * 0.45, -0.5, 0.5))
            y = int(np.clip(round((0.5 - scaled) * (FRAME_HEIGHT - 1)), 0, FRAME_HEIGHT - 1))
            if x == 0:
                y_prev = y
            y0 = min(y_prev, y)
            y1 = max(y_prev, y)

            color_val = abs(scaled) * 2.0
            lut_idx = int(np.clip(round(color_val * (len(lut) - 1)), 0, len(lut) - 1))
            color = lut[lut_idx].astype(np.float32)
            self._trail[y0 : y1 + 1, x, :] = np.maximum(
                self._trail[y0 : y1 + 1, x, :], color
            )
            y_prev = y

        return np.clip(np.round(self._trail), 0, 255).astype(np.uint8)


__all__ = ["OscilloscopeEffect"]
