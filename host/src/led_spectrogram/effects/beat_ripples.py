"""Concentric beat-triggered interference ripples LED visualization effect."""

from __future__ import annotations

from dataclasses import dataclass
import math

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


@dataclass
class _Ring:
    """Single expanding circular wavefront."""

    ox: float
    oy: float
    radius: float
    speed: float
    amplitude: float
    age: float
    max_age: float
    width: float
    decay_rate: float


@register_effect
class BeatRipplesEffect(Effect):
    """Bass-triggered concentric ripples with additive interference and mid-high glints."""

    effect_id = "beat_ripples"
    display_name = "Beat Ripples"
    supported_colormaps = tuple(COLORMAPS.keys())

    def __init__(
        self,
        max_rings: int = 12,
        black_floor: float = 0.06,
        trail_decay: float = 5.5,
        seed: int = 42,
    ) -> None:
        self._max_rings = max(1, int(max_rings))
        self._black_floor = max(0.0, float(black_floor))
        self._trail_decay = max(0.1, float(trail_decay))
        self._seed = int(seed)

        yy, xx = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH]
        self._xx = xx.astype(np.float32)
        self._yy = yy.astype(np.float32)
        self._cx = (FRAME_WIDTH - 1) * 0.5
        self._cy = (FRAME_HEIGHT - 1) * 0.5
        self._max_radius = float(math.hypot(FRAME_WIDTH, FRAME_HEIGHT))

        self._rings: list[_Ring] = []
        self._trail = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)
        self._bass_ema: float = 0.0
        self._onset_cooldown: float = 0.0
        self._micro_cooldown: float = 0.0
        self._rng = np.random.default_rng(self._seed)

    def reset(self) -> None:
        """Reset all active rings, trail history, onset state, and RNG."""
        self._rings.clear()
        self._trail.fill(0.0)
        self._bass_ema = 0.0
        self._onset_cooldown = 0.0
        self._micro_cooldown = 0.0
        self._rng = np.random.default_rng(self._seed)

    def _spawn_ring(
        self,
        ox: float,
        oy: float,
        amplitude: float,
        speed: float,
        width: float,
        max_age: float,
        decay_rate: float,
        initial_radius: float = 1.5,
    ) -> None:
        if len(self._rings) >= self._max_rings:
            # Drop the oldest / weakest ring to keep active count bounded.
            self._rings.pop(0)
        self._rings.append(
            _Ring(
                ox=ox,
                oy=oy,
                radius=initial_radius,
                speed=speed,
                amplitude=amplitude,
                age=0.0,
                max_age=max_age,
                width=width,
                decay_rate=decay_rate,
            )
        )

    def _advance_rings(self, dt: float) -> None:
        if dt <= 0.0 or not self._rings:
            return
        surviving: list[_Ring] = []
        for ring in self._rings:
            ring.age += dt
            ring.radius += ring.speed * dt
            current_amp = ring.amplitude * math.exp(-ring.decay_rate * ring.age)
            if (
                ring.age < ring.max_age
                and ring.radius <= self._max_radius
                and current_amp >= 0.02
            ):
                surviving.append(ring)
        self._rings = surviving

    def _compute_wavefront_field(self) -> np.ndarray:
        if not self._rings:
            return np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)

        ox = np.array([r.ox for r in self._rings], dtype=np.float32)[:, None, None]
        oy = np.array([r.oy for r in self._rings], dtype=np.float32)[:, None, None]
        radii = np.array([r.radius for r in self._rings], dtype=np.float32)[:, None, None]
        widths = np.array([r.width for r in self._rings], dtype=np.float32)[:, None, None]
        amps = np.array(
            [r.amplitude * math.exp(-r.decay_rate * r.age) for r in self._rings],
            dtype=np.float32,
        )[:, None, None]

        dx = self._xx[None, :, :] - ox
        dy = self._yy[None, :, :] - oy
        dist = np.sqrt(dx * dx + dy * dy)
        diff = dist - radii

        # Asymmetric profile: sharper leading edge, slightly softer inner tail.
        sigma = np.where(diff > 0.0, widths * 0.72, widths * 1.15)
        wave = np.exp(-((diff / sigma) ** 2)) * amps
        return np.sum(wave, axis=0, dtype=np.float32)

    def _render_colormap(self, field: np.ndarray, colormap_name: str) -> np.ndarray:
        lut, peak_color = get_colormap(colormap_name)
        black_floor = self._black_floor
        active_mask = field >= black_floor
        if not np.any(active_mask):
            return np.zeros(FRAME_SHAPE, dtype=np.uint8)

        denom = max(1e-4, 1.0 - black_floor)
        norm = np.clip((field - black_floor) / denom, 0.0, 1.0)
        indices = np.clip(
            np.round(norm * (len(lut) - 1)), 0, len(lut) - 1
        ).astype(np.intp)
        rgb = lut[indices].astype(np.float32)

        intensity = np.where(active_mask, np.power(norm, 0.70), 0.0).astype(
            np.float32
        )
        rgb *= intensity[..., None]

        # Constructive interference above 1.0 blends smoothly toward peak_color.
        over = np.clip((field - 1.0) / 0.55, 0.0, 1.0)[..., None]
        if np.any(over > 0.0):
            peak_arr = np.asarray(peak_color, dtype=np.float32).reshape(1, 1, 3)
            rgb = rgb * (1.0 - over) + peak_arr * over

        return np.clip(np.round(rgb), 0, 255).astype(np.uint8)

    def render(self, ctx: EffectContext) -> np.ndarray:
        dt_raw = float(ctx.dt) if math.isfinite(ctx.dt) else 0.0
        dt = max(0.0, min(0.2, dt_raw))

        spectrum = np.asarray(ctx.spectrum, dtype=np.float32).reshape(-1)
        gain = max(0.0, float(ctx.gain)) if math.isfinite(ctx.gain) else 0.0

        bass_energy = 0.0
        bass_peak = 0.0
        mid_high_energy = 0.0
        overall_energy = 0.0
        peak_band_ratio = 0.5

        if spectrum.size > 0 and gain > 0.0:
            clean = np.nan_to_num(spectrum, nan=0.0, posinf=1.0, neginf=0.0)
            levels = np.clip(clean * gain, 0.0, 1.0)
            overall_energy = float(np.mean(levels))
            if overall_energy > 1e-6:
                n = levels.size
                bass_end = max(1, n // 5)
                bass_slice = levels[:bass_end]
                bass_energy = float(np.mean(bass_slice))
                bass_peak = float(np.max(bass_slice))
                if n > bass_end:
                    mid_high_slice = levels[bass_end:]
                    mid_high_energy = float(np.mean(mid_high_slice))
                    peak_idx = int(np.argmax(mid_high_slice))
                    peak_band_ratio = peak_idx / max(1, mid_high_slice.size - 1)
                else:
                    mid_high_energy = bass_energy

        self._onset_cooldown = max(0.0, self._onset_cooldown - dt)
        self._micro_cooldown = max(0.0, self._micro_cooldown - dt)

        # Advance existing rings and decay trail buffer.
        self._advance_rings(dt)
        if dt > 0.0:
            self._trail *= math.exp(-self._trail_decay * dt)
            self._trail[self._trail < 1e-4] = 0.0

        # Bass onset/attack detection -> spawn primary concentric ring.
        bass_drive = max(bass_energy, bass_peak * 0.75)
        onset_threshold = max(0.04, self._bass_ema * 1.15 + 0.025)
        is_first_nonzero = (
            len(self._rings) == 0
            and overall_energy > 0.01
            and self._bass_ema < 1e-4
        )
        if (bass_drive > onset_threshold or is_first_nonzero) and self._onset_cooldown <= 0.0:
            amp = min(1.15, max(0.55, 0.55 + bass_drive * 0.65))
            # Center-weighted origin with subtle frequency-mapped offset.
            ox = self._cx + float(self._rng.uniform(-7.0, 7.0))
            oy = self._cy + float(self._rng.uniform(-4.0, 4.0))
            self._spawn_ring(
                ox=ox,
                oy=oy,
                amplitude=amp,
                speed=18.0 + bass_drive * 12.0,
                width=1.45,
                max_age=2.2,
                decay_rate=1.25,
                initial_radius=1.5,
            )
            self._onset_cooldown = 0.14
        elif (
            mid_high_energy > 0.03
            and self._micro_cooldown <= 0.0
            and len(self._rings) < self._max_rings
        ):
            # Delicate micro-ripples during quiet or mid-high passages.
            ox = 10.0 + peak_band_ratio * (FRAME_WIDTH - 20.0)
            oy = self._cy + float(self._rng.uniform(-8.0, 8.0))
            self._spawn_ring(
                ox=ox,
                oy=oy,
                amplitude=min(0.60, 0.25 + mid_high_energy * 0.50),
                speed=13.0 + mid_high_energy * 8.0,
                width=1.35,
                max_age=1.3,
                decay_rate=1.8,
                initial_radius=1.2,
            )
            self._micro_cooldown = 0.18

        # Update bass EMA smoothly (fast attack, moderate release).
        if dt > 0.0:
            alpha = 1.0 - math.exp(-dt * (12.0 if bass_drive > self._bass_ema else 4.5))
            self._bass_ema += (bass_drive - self._bass_ema) * alpha
        elif overall_energy > 0.0:
            self._bass_ema = max(self._bass_ema, bass_drive)

        instant_field = self._compute_wavefront_field()
        self._trail = np.maximum(self._trail, instant_field * 0.68)
        total_field = instant_field + self._trail * 0.42

        # Mid-high energy adds subtle 1x1 sparkle glints along active wavefronts.
        if mid_high_energy > 0.02 and np.any(instant_field > 0.22):
            sparkle_prob = min(0.06, 0.015 + mid_high_energy * 0.045)
            sparkle_mask = (instant_field > 0.22) & (
                self._rng.random((FRAME_HEIGHT, FRAME_WIDTH)) < sparkle_prob
            )
            if np.any(sparkle_mask):
                total_field = total_field.copy()
                total_field[sparkle_mask] += 0.35 + mid_high_energy * 0.55

        return self._render_colormap(total_field, ctx.colormap)


__all__ = ["BeatRipplesEffect"]
