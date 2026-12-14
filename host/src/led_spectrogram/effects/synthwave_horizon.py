"""Synthwave Horizon: slatted pulsing sun, horizon skyline, and 3D perspective grid."""

from __future__ import annotations

import math
from typing import Final

import numpy as np

from .base import (
    FRAME_HEIGHT,
    FRAME_SHAPE,
    FRAME_WIDTH,
    Effect,
    EffectContext,
    register_effect,
)
from .colormaps import COLORMAPS, get_colormap

HORIZON_Y: Final[int] = 18
SUN_CX: Final[float] = 31.5
SUN_CY: Final[float] = 18.0
SLIT_ROWS: Final[tuple[int, ...]] = (12, 14, 16)
VANISHING_Y: Final[float] = 15.0
RADIAL_SPACING: Final[float] = 8.0
SILENCE_THRESHOLD: Final[float] = 1e-4
GATE_SNAP_THRESHOLD: Final[float] = 0.012
HALF_WIDTH: Final[int] = FRAME_WIDTH // 2


def _sample_lut(lut: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Sample float32 RGB colors from a (N, 3) uint8 LUT for normalized values [0..1]."""
    max_idx = len(lut) - 1
    t_arr = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)
    indices = np.clip(np.round(t_arr * max_idx), 0, max_idx).astype(np.intp)
    return lut[indices].astype(np.float32)


@register_effect
class SynthwaveHorizonEffect(Effect):
    """Audio-reactive retro synthwave sun, skyline crest, and scrolling 3D grid."""

    effect_id = "synthwave_horizon"
    display_name = "Synthwave Horizon"
    supported_colormaps = tuple(COLORMAPS.keys())

    def __init__(self) -> None:
        self._gate_env: float = 0.0
        self._bass_env: float = 0.0
        self._prev_bass: float = 0.0
        self._beat_flash: float = 0.0
        self._mid_high_env: float = 0.0
        self._grid_phase: float = 0.0
        self._mountain_profile = np.zeros(HALF_WIDTH, dtype=np.float32)

        # Precompute sky coordinates (y=0..17)
        y_sky, x_sky = np.mgrid[0:HORIZON_Y, 0:FRAME_WIDTH]
        self._y_sky = y_sky.astype(np.float32)
        self._sun_dist = np.hypot(
            x_sky.astype(np.float32) - SUN_CX,
            self._y_sky - SUN_CY,
        ).astype(np.float32)

        slit_mask = np.zeros((HORIZON_Y, 1), dtype=bool)
        for row in SLIT_ROWS:
            if 0 <= row < HORIZON_Y:
                slit_mask[row, 0] = True
        self._slit_mask = slit_mask

        # Precompute mountain framing window across columns (depressed in front of sun)
        x_cols = np.arange(FRAME_WIDTH, dtype=np.float32)
        self._x_cols = x_cols
        self._flank_window = np.clip(
            (np.abs(x_cols - SUN_CX) - 5.0) / 8.0,
            0.12,
            1.0,
        ).astype(np.float32)

        # Precompute 3D perspective ground coordinates (y=18..31)
        y_ground, x_ground = np.mgrid[HORIZON_Y:FRAME_HEIGHT, 0:FRAME_WIDTH]
        dy = y_ground.astype(np.float32) - VANISHING_Y
        self._ground_z = (12.0 / dy).astype(np.float32)
        self._horizon_fade = np.clip((dy - 2.2) / 3.5, 0.25, 1.0).astype(np.float32)

        dy_bottom = float(FRAME_HEIGHT - 1) - VANISHING_Y
        x_proj = SUN_CX + (x_ground.astype(np.float32) - SUN_CX) * (dy_bottom / dy)
        dx_bottom = np.abs(
            ((x_proj - SUN_CX + 0.5 * RADIAL_SPACING) % RADIAL_SPACING)
            - 0.5 * RADIAL_SPACING
        )
        dist_px = dx_bottom * (dy / dy_bottom)
        self._radial_lines = np.power(
            np.clip(1.0 - dist_px / 0.88, 0.0, 1.0),
            1.3,
        ).astype(np.float32)
        self._ground_t_base = np.linspace(
            0.05,
            0.52,
            FRAME_HEIGHT - HORIZON_Y,
            dtype=np.float32,
        )[:, np.newaxis]

    def reset(self) -> None:
        """Reset all animation envelopes and phase state."""
        self._gate_env = 0.0
        self._bass_env = 0.0
        self._prev_bass = 0.0
        self._beat_flash = 0.0
        self._mid_high_env = 0.0
        self._grid_phase = 0.0
        self._mountain_profile.fill(0.0)

    def _extract_audio(
        self,
        ctx: EffectContext,
        dt: float,
    ) -> tuple[float, float, np.ndarray]:
        """Extract normalized bass, mid-high, and 32-bin half-skyline target."""
        spectrum = np.asarray(ctx.spectrum, dtype=np.float32).reshape(-1)
        gain = max(0.0, float(ctx.gain))
        if spectrum.size == 0 or gain <= 0.0:
            return 0.0, 0.0, np.zeros(HALF_WIDTH, dtype=np.float32)

        clean = np.nan_to_num(spectrum, nan=0.0, posinf=1.0, neginf=0.0)
        levels = np.clip(clean * gain, 0.0, 1.0)
        n = levels.size

        bass_end = max(1, n // 5)
        bass_slice = levels[:bass_end]
        bass_raw = float(0.65 * np.mean(bass_slice) + 0.35 * np.max(bass_slice))

        mid_start = min(n - 1, max(1, n // 4))
        mid_slice = levels[mid_start:]
        mid_high_raw = float(np.mean(mid_slice))

        if mid_slice.size == HALF_WIDTH:
            half_target = mid_slice.astype(np.float32)
        elif mid_slice.size == 1:
            half_target = np.full(HALF_WIDTH, float(mid_slice[0]), dtype=np.float32)
        else:
            x_old = np.linspace(0.0, 1.0, mid_slice.size, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, HALF_WIDTH, dtype=np.float32)
            half_target = np.interp(x_new, x_old, mid_slice).astype(np.float32)

        # Light spatial smoothing for a cohesive skyline silhouette
        padded = np.pad(half_target, 1, mode="edge")
        half_target = (0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]).astype(
            np.float32
        )

        instant_energy = float(0.6 * np.mean(levels) + 0.4 * np.max(levels))
        return instant_energy, bass_raw, half_target if instant_energy > SILENCE_THRESHOLD else np.zeros(HALF_WIDTH, dtype=np.float32)

    def _update_envelopes(
        self,
        instant_energy: float,
        bass_raw: float,
        mid_high_raw: float,
        half_target: np.ndarray,
        dt: float,
    ) -> bool:
        """Update smooth attack/decay envelopes; return False when gated off (silence)."""
        if instant_energy <= SILENCE_THRESHOLD:
            decay_gate = math.exp(-dt / 0.16)
            self._gate_env *= decay_gate
            if self._gate_env < GATE_SNAP_THRESHOLD:
                self._gate_env = 0.0
                self._bass_env = 0.0
                self._prev_bass = 0.0
                self._beat_flash = 0.0
                self._mid_high_env = 0.0
                self._mountain_profile.fill(0.0)
                return False
        else:
            # Instant first-frame firing when waking from silence; fast attack otherwise
            if self._gate_env == 0.0:
                self._gate_env = min(1.0, max(0.35, instant_energy))
            else:
                attack_gate = 1.0 - math.exp(-dt / 0.015)
                target_gate = min(1.0, max(0.35, instant_energy))
                if target_gate >= self._gate_env:
                    self._gate_env += (target_gate - self._gate_env) * attack_gate
                else:
                    self._gate_env *= math.exp(-dt / 0.18)

        # Bass envelope + beat impulse
        if bass_raw >= self._bass_env:
            if self._bass_env == 0.0:
                self._bass_env = bass_raw
            else:
                self._bass_env += (bass_raw - self._bass_env) * (
                    1.0 - math.exp(-dt / 0.015)
                )
        else:
            self._bass_env *= math.exp(-dt / 0.16)

        bass_delta = max(0.0, bass_raw - self._prev_bass)
        onset_impulse = 0.65 * bass_raw if self._prev_bass == 0.0 and bass_raw > 0.05 else 0.0
        beat_impulse = min(1.0, bass_delta * 3.2 + onset_impulse)
        self._beat_flash = max(self._beat_flash * math.exp(-dt / 0.14), beat_impulse)
        self._prev_bass = bass_raw

        # Mid-high and mountain skyline envelope
        if mid_high_raw >= self._mid_high_env:
            self._mid_high_env = (
                mid_high_raw
                if self._mid_high_env == 0.0
                else self._mid_high_env
                + (mid_high_raw - self._mid_high_env) * (1.0 - math.exp(-dt / 0.02))
            )
        else:
            self._mid_high_env *= math.exp(-dt / 0.18)

        m_attack = 1.0 - math.exp(-dt / 0.02)
        m_decay = math.exp(-dt / 0.18)
        rising = half_target >= self._mountain_profile
        self._mountain_profile = np.where(
            rising,
            np.where(
                self._mountain_profile == 0.0,
                half_target,
                self._mountain_profile + (half_target - self._mountain_profile) * m_attack,
            ),
            self._mountain_profile * m_decay,
        ).astype(np.float32)

        # Advance perspective ground scroll
        scroll_speed = 1.6 + 2.8 * self._bass_env + 2.2 * self._beat_flash
        self._grid_phase = (self._grid_phase + scroll_speed * dt) % 1.0
        return True

    def render(self, ctx: EffectContext) -> np.ndarray:
        """Render a single (32, 64, 3) uint8 RGB Synthwave Horizon frame."""
        dt = max(0.0, min(0.25, float(ctx.dt)))
        instant_energy, bass_raw, half_target = self._extract_audio(ctx, dt)
        mid_high_raw = float(np.mean(half_target)) if half_target.size > 0 else 0.0

        active = self._update_envelopes(
            instant_energy,
            bass_raw,
            mid_high_raw,
            half_target,
            dt,
        )
        if not active:
            return np.zeros(FRAME_SHAPE, dtype=np.uint8)

        lut, _ = get_colormap(ctx.colormap)
        frame = np.zeros(FRAME_SHAPE, dtype=np.float32)
        gate = min(1.0, self._gate_env)

        # 1. Slatted sun + radial corona bloom (y=0..17)
        sun_pulse = min(1.0, self._bass_env + 0.35 * self._beat_flash)
        sun_radius = 7.6 + 3.0 * sun_pulse
        disc_alpha = np.clip(sun_radius + 0.5 - self._sun_dist, 0.0, 1.0)

        corona_width = 3.2 + 2.8 * self._bass_env + 1.8 * self._beat_flash
        corona_falloff = np.exp(
            -np.maximum(0.0, self._sun_dist - sun_radius) / max(0.8, corona_width)
        )
        corona_strength = 0.35 + 0.55 * self._bass_env + 0.35 * self._beat_flash
        corona_alpha = corona_falloff * (1.0 - disc_alpha) * corona_strength

        # Keep 3 crisp 1px horizontal slits dark across the sun
        disc_alpha = np.where(self._slit_mask, 0.0, disc_alpha)
        corona_alpha = np.where(self._slit_mask, corona_alpha * 0.25, corona_alpha)

        sun_t = np.clip(
            0.52 + 0.48 * (float(HORIZON_Y - 1) - self._y_sky) / max(4.0, sun_radius),
            0.52,
            1.0,
        )
        sun_rgb = _sample_lut(lut, sun_t)
        corona_rgb = _sample_lut(lut, 0.22 + 0.28 * corona_falloff)

        sky_rgb = (
            sun_rgb * disc_alpha[..., np.newaxis]
            + corona_rgb * corona_alpha[..., np.newaxis]
        ) * gate

        # 2. Symmetric-flanked horizon mountain/skyline crest (y=9..17)
        full_prof = np.concatenate([self._mountain_profile[::-1], self._mountain_profile])
        flank_heights = full_prof * self._flank_window
        crest_y = np.clip(
            np.round(17.0 - flank_heights * 8.0),
            9.0,
            17.0,
        ).astype(np.int32)

        # Silhouette body below mountain crest (only outside the sun disc)
        outside_sun = disc_alpha < 0.35
        body_mask = (self._y_sky > crest_y[np.newaxis, :]) & outside_sun
        sky_rgb = np.where(body_mask[..., np.newaxis], sky_rgb * 0.2, sky_rgb)

        # Bright crest line framing the sun
        crest_mask = (self._y_sky == crest_y[np.newaxis, :]) & outside_sun
        crest_t = np.clip(0.62 + 0.32 * flank_heights, 0.62, 0.96)
        crest_rgb = _sample_lut(lut, crest_t)[np.newaxis, :, :] * (
            (0.55 + 0.45 * gate) * gate
        )
        sky_rgb = np.where(crest_mask[..., np.newaxis], crest_rgb, sky_rgb)
        frame[:HORIZON_Y, :, :] = sky_rgb

        # 3. 3D perspective ground grid (y=18..31)
        phase_z = (self._ground_z + self._grid_phase) % 1.0
        dist_h = np.minimum(phase_z, 1.0 - phase_z)
        h_lines = np.power(np.clip(1.0 - dist_h / 0.18, 0.0, 1.0), 1.6)
        grid_lines = np.maximum(h_lines, self._radial_lines) * self._horizon_fade

        grid_intensity = (
            0.35 + 0.45 * self._bass_env + 0.55 * self._beat_flash
        ) * gate
        ground_t = np.clip(
            self._ground_t_base + 0.15 * self._beat_flash,
            0.0,
            0.85,
        )
        ground_rgb = _sample_lut(lut, ground_t)
        # Subtle ambient floor + bright grid lines
        ground_amp = (0.04 + 0.96 * grid_lines) * grid_intensity
        frame[HORIZON_Y:, :, :] = ground_rgb * ground_amp[..., np.newaxis]

        return np.clip(np.round(frame), 0, 255).astype(np.uint8)


__all__ = ["SynthwaveHorizonEffect"]
