"""Vertically mirrored spectrum bars with symmetric peak hold dots."""

from __future__ import annotations

from typing import Final

import numpy as np

from .base import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    Effect,
    EffectContext,
    register_effect,
)
from .colormaps import COLORMAPS, get_colormap

HALF_HEIGHT: Final[int] = FRAME_HEIGHT // 2


@register_effect
class MirrorBarsEffect(Effect):
    """32/64-band spectrum bars expanding symmetrically up and down from center."""

    effect_id = "mirror_bars"
    display_name = "Mirror Spectrum"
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
            elif self._hold_timers[idx] > 0.0:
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

        col_width = FRAME_WIDTH // levels.size
        for idx in range(levels.size):
            x0 = idx * col_width
            x1 = x0 + col_width
            bar_h = int(round(float(levels[idx]) * HALF_HEIGHT))
            for dy in range(bar_h):
                lut_idx = min(
                    FRAME_HEIGHT - 1,
                    int(dy * (FRAME_HEIGHT - 1) / max(1, HALF_HEIGHT - 1)),
                )
                color = lut[lut_idx]
                frame[HALF_HEIGHT - 1 - dy, x0:x1, :] = color
                frame[HALF_HEIGHT + dy, x0:x1, :] = color

            peak_val = float(self._peaks[idx])
            if peak_val >= self._peak_threshold:
                peak_dy = min(
                    HALF_HEIGHT - 1,
                    int(round(peak_val * (HALF_HEIGHT - 1))),
                )
                frame[HALF_HEIGHT - 1 - peak_dy, x0:x1, :] = peak_color
                frame[HALF_HEIGHT + peak_dy, x0:x1, :] = peak_color

        return frame


__all__ = ["MirrorBarsEffect"]
