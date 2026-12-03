"""MVP visualization effect: frequency spectrum bars with gravity-falling peak dots."""

from __future__ import annotations

from typing import Final

import numpy as np

from .base import (
    EFFECT_REGISTRY,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    Effect,
    EffectContext,
    register_effect,
)
from .colormaps import COLORMAP_LABELS, COLORMAPS, get_colormap


@register_effect
class PeakBarsEffect(Effect):
    """32/64-band vertical spectrum bars with hold-and-fall peak indicator dots."""

    effect_id = "peak_bars"
    display_name = "Peak Hold Bars"
    supported_colormaps = tuple(COLORMAPS.keys())

    def __init__(
        self,
        hold_time: float = 0.25,
        gravity: float = 1.8,
        peak_threshold: float = 0.015,
    ) -> None:
        self._hold_time = max(0.0, float(hold_time))
        self._gravity = max(0.05, float(gravity))
        self._peak_threshold = max(0.0, float(peak_threshold))

        self._num_bands = 0
        self._peaks = np.zeros(0, dtype=np.float32)
        self._hold_timers = np.zeros(0, dtype=np.float32)
        self._velocities = np.zeros(0, dtype=np.float32)

    @property
    def peaks(self) -> np.ndarray:
        """Current peak heights per band in [0.0, 1.0]."""
        return self._peaks.copy()

    def reset(self) -> None:
        self._peaks.fill(0.0)
        self._hold_timers.fill(0.0)
        self._velocities.fill(0.0)

    def _ensure_band_state(self, num_bands: int) -> None:
        if num_bands != self._num_bands:
            self._num_bands = num_bands
            self._peaks = np.zeros(num_bands, dtype=np.float32)
            self._hold_timers = np.zeros(num_bands, dtype=np.float32)
            self._velocities = np.zeros(num_bands, dtype=np.float32)

    def _update_peaks(self, levels: np.ndarray, dt: float) -> None:
        safe_dt = max(0.0, min(0.5, float(dt)))
        for idx, level in enumerate(levels):
            val = float(level)
            if val >= self._peaks[idx]:
                self._peaks[idx] = val
                self._hold_timers[idx] = self._hold_time
                self._velocities[idx] = 0.0
            else:
                if self._hold_timers[idx] > 0.0:
                    self._hold_timers[idx] = max(0.0, self._hold_timers[idx] - safe_dt)
                else:
                    self._velocities[idx] += self._gravity * safe_dt
                    next_peak = self._peaks[idx] - self._velocities[idx] * safe_dt
                    if next_peak <= val:
                        self._peaks[idx] = val
                        self._velocities[idx] = 0.0
                    else:
                        self._peaks[idx] = max(0.0, next_peak)

    def render(self, ctx: EffectContext) -> np.ndarray:
        spectrum = np.asarray(ctx.spectrum, dtype=np.float32).reshape(-1)
        if spectrum.size == 0:
            return np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

        # Normalize to supported column layout (32 or 64 bands map cleanly to 64 cols)
        if spectrum.size in (32, 64):
            bands = spectrum
        else:
            x_old = np.linspace(0.0, 1.0, spectrum.size, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, FRAME_WIDTH, dtype=np.float32)
            bands = np.interp(x_new, x_old, spectrum).astype(np.float32)

        gain = max(0.0, float(ctx.gain))
        levels = np.clip(bands * gain, 0.0, 1.0)

        self._ensure_band_state(levels.size)
        self._update_peaks(levels, ctx.dt)

        lut, peak_color = get_colormap(ctx.colormap)
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

        col_width = FRAME_WIDTH // levels.size  # 2 px for 32 bands, 1 px for 64 bands
        for idx in range(levels.size):
            x0 = idx * col_width
            x1 = x0 + col_width
            bar_h = int(round(float(levels[idx]) * FRAME_HEIGHT))
            if bar_h > 0:
                y_start = FRAME_HEIGHT - bar_h
                # Bottom row (y=31) maps to lut[0], top row (y=0) maps to lut[31]
                for y in range(y_start, FRAME_HEIGHT):
                    lut_idx = (FRAME_HEIGHT - 1) - y
                    frame[y, x0:x1, :] = lut[lut_idx]

            peak_val = float(self._peaks[idx])
            if peak_val > self._peak_threshold:
                peak_y = int(round((1.0 - peak_val) * (FRAME_HEIGHT - 1)))
                peak_y = max(0, min(FRAME_HEIGHT - 1, peak_y))
                frame[peak_y, x0:x1, :] = peak_color

        return frame


__all__ = [
    "COLORMAPS",
    "COLORMAP_LABELS",
    "EFFECT_REGISTRY",
    "PeakBarsEffect",
    "get_colormap",
]
