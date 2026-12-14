"""Beat-reactive radial firework bursts and twinkling stardust for 64x32 LED matrix."""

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
class BeatFireworksEffect(Effect):
    """Radial bass-triggered firework bursts with gravity, drag, and stardust sparks."""

    effect_id = "beat_fireworks"
    display_name = "Beat Fireworks"
    supported_colormaps = tuple(COLORMAPS.keys())

    _GRAVITY: float = 28.0
    _DRAG_RATE: float = 2.2
    _ENERGY_DECAY: float = 5.4
    _TEMP_DECAY: float = 3.6
    _TRAIL_CUTOFF: float = 0.04
    _SILENCE_GATE: float = 0.02
    _MAX_PARTICLES: int = 256
    _MAX_STARDUST: int = 96

    def __init__(self, seed: int | None = 42) -> None:
        self._seed = seed
        self._rng = np.random.default_rng(seed)

        # Persistent 64x32 energy and cooling temperature trail buffers
        self._energy = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)
        self._temp = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)

        # Active radial burst particles (SoA numpy arrays)
        self._px = np.zeros(0, dtype=np.float32)
        self._py = np.zeros(0, dtype=np.float32)
        self._vx = np.zeros(0, dtype=np.float32)
        self._vy = np.zeros(0, dtype=np.float32)
        self._p_age = np.zeros(0, dtype=np.float32)
        self._p_life = np.zeros(0, dtype=np.float32)
        self._p_energy = np.zeros(0, dtype=np.float32)

        # Active 1px twinkling stardust sparks (SoA numpy arrays)
        self._sx = np.zeros(0, dtype=np.intp)
        self._sy = np.zeros(0, dtype=np.intp)
        self._s_age = np.zeros(0, dtype=np.float32)
        self._s_life = np.zeros(0, dtype=np.float32)
        self._s_amp = np.zeros(0, dtype=np.float32)

        # Beat onset & silence tracking
        self._prev_bass: float = 0.0
        self._bass_ema: float = 0.0
        self._cooldown: float = 0.0
        self._has_fired: bool = False

    def reset(self) -> None:
        """Reset all particles, stardust, trail buffers, onset state, and RNG."""
        self._rng = np.random.default_rng(self._seed)
        self._energy.fill(0.0)
        self._temp.fill(0.0)

        self._px = np.zeros(0, dtype=np.float32)
        self._py = np.zeros(0, dtype=np.float32)
        self._vx = np.zeros(0, dtype=np.float32)
        self._vy = np.zeros(0, dtype=np.float32)
        self._p_age = np.zeros(0, dtype=np.float32)
        self._p_life = np.zeros(0, dtype=np.float32)
        self._p_energy = np.zeros(0, dtype=np.float32)

        self._sx = np.zeros(0, dtype=np.intp)
        self._sy = np.zeros(0, dtype=np.intp)
        self._s_age = np.zeros(0, dtype=np.float32)
        self._s_life = np.zeros(0, dtype=np.float32)
        self._s_amp = np.zeros(0, dtype=np.float32)

        self._prev_bass = 0.0
        self._bass_ema = 0.0
        self._cooldown = 0.0
        self._has_fired = False

    def _spawn_burst(self, intensity: float) -> None:
        """Spawn a 16-20 ray radial burst with 2:1 aspect compensation and 3x3 core flash."""
        cx = float(self._rng.uniform(10.0, FRAME_WIDTH - 10.0))
        cy = float(self._rng.uniform(6.0, FRAME_HEIGHT - 12.0))
        n_rays = int(self._rng.integers(16, 21))

        base_angle = float(self._rng.uniform(0.0, 2.0 * np.pi))
        angles = base_angle + np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False, dtype=np.float32)
        angles += self._rng.uniform(-0.12, 0.12, size=n_rays).astype(np.float32)

        speeds = self._rng.uniform(26.0, 52.0, size=n_rays).astype(np.float32)
        speeds *= 0.8 + 0.35 * np.clip(intensity, 0.0, 1.0)

        # 2:1 LED matrix aspect compensation so bursts spread horizontally without clipping vertically
        vx = speeds * np.cos(angles)
        vy = speeds * 0.55 * np.sin(angles)

        px = np.full(n_rays, cx, dtype=np.float32)
        py = np.full(n_rays, cy, dtype=np.float32)
        p_age = np.zeros(n_rays, dtype=np.float32)
        p_life = self._rng.uniform(0.45, 0.85, size=n_rays).astype(np.float32)
        p_energy = np.full(n_rays, np.clip(0.75 + 0.25 * intensity, 0.75, 1.0), dtype=np.float32)

        self._px = np.concatenate((self._px, px))[-self._MAX_PARTICLES:]
        self._py = np.concatenate((self._py, py))[-self._MAX_PARTICLES:]
        self._vx = np.concatenate((self._vx, vx))[-self._MAX_PARTICLES:]
        self._vy = np.concatenate((self._vy, vy))[-self._MAX_PARTICLES:]
        self._p_age = np.concatenate((self._p_age, p_age))[-self._MAX_PARTICLES:]
        self._p_life = np.concatenate((self._p_life, p_life))[-self._MAX_PARTICLES:]
        self._p_energy = np.concatenate((self._p_energy, p_energy))[-self._MAX_PARTICLES:]

        # Stamp 3x3 core flash at burst origin
        ix = int(round(cx))
        iy = int(round(cy))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = iy + dy, ix + dx
                if 0 <= ny < FRAME_HEIGHT and 0 <= nx < FRAME_WIDTH:
                    dist_sq = dx * dx + dy * dy
                    if dist_sq == 0:
                        e_val, t_val = 1.0, 1.0
                    elif dist_sq == 1:
                        e_val, t_val = 0.78, 0.92
                    else:
                        e_val, t_val = 0.45, 0.78
                    if e_val > self._energy[ny, nx]:
                        self._energy[ny, nx] = e_val
                    if t_val > self._temp[ny, nx]:
                        self._temp[ny, nx] = t_val

    def _spawn_stardust(self, mid_high: float) -> None:
        """Spawn short-lived 1px twinkling stardust sparks driven by mid-high energy."""
        count = 1 + int(mid_high * 3.5)
        sx = self._rng.integers(0, FRAME_WIDTH, size=count, dtype=np.intp)
        sy = self._rng.integers(0, FRAME_HEIGHT, size=count, dtype=np.intp)
        s_age = np.zeros(count, dtype=np.float32)
        s_life = self._rng.uniform(0.18, 0.34, size=count).astype(np.float32)
        s_amp = self._rng.uniform(0.45, 0.95, size=count).astype(np.float32) * np.clip(
            0.5 + 0.5 * mid_high, 0.4, 1.0
        )

        self._sx = np.concatenate((self._sx, sx))[-self._MAX_STARDUST:]
        self._sy = np.concatenate((self._sy, sy))[-self._MAX_STARDUST:]
        self._s_age = np.concatenate((self._s_age, s_age))[-self._MAX_STARDUST:]
        self._s_life = np.concatenate((self._s_life, s_life))[-self._MAX_STARDUST:]
        self._s_amp = np.concatenate((self._s_amp, s_amp))[-self._MAX_STARDUST:]

    def _step_physics(self, dt: float) -> None:
        """Advance trail decay, particle kinematics, and stardust envelopes."""
        if dt > 0.0:
            self._energy *= np.float32(np.exp(-self._ENERGY_DECAY * dt))
            self._temp *= np.float32(np.exp(-self._TEMP_DECAY * dt))
            self._energy[self._energy < self._TRAIL_CUTOFF] = 0.0
            self._temp[self._energy <= 0.0] = 0.0

        # Advance burst particles
        if self._px.size > 0:
            if dt > 0.0:
                drag = np.float32(np.exp(-self._DRAG_RATE * dt))
                self._vy += np.float32(self._GRAVITY * dt)
                self._vx *= drag
                self._vy *= drag
                self._px += self._vx * np.float32(dt)
                self._py += self._vy * np.float32(dt)
                self._p_age += np.float32(dt)

            ix = np.rint(self._px).astype(np.intp)
            iy = np.rint(self._py).astype(np.intp)
            alive = (
                (self._p_age < self._p_life)
                & (ix >= 0)
                & (ix < FRAME_WIDTH)
                & (iy >= 0)
                & (iy < FRAME_HEIGHT)
            )
            if np.any(alive):
                self._px = self._px[alive]
                self._py = self._py[alive]
                self._vx = self._vx[alive]
                self._vy = self._vy[alive]
                self._p_age = self._p_age[alive]
                self._p_life = self._p_life[alive]
                self._p_energy = self._p_energy[alive]
                ix = ix[alive]
                iy = iy[alive]

                life_frac = np.clip(1.0 - self._p_age / self._p_life, 0.0, 1.0)
                dep_e = np.clip(self._p_energy * (0.35 + 0.65 * life_frac), 0.0, 1.0).astype(
                    np.float32
                )
                dep_t = np.clip(0.30 + 0.70 * life_frac, 0.0, 1.0).astype(np.float32)
                np.maximum.at(self._energy, (iy, ix), dep_e)
                np.maximum.at(self._temp, (iy, ix), dep_t)
            else:
                self._px = np.zeros(0, dtype=np.float32)
                self._py = np.zeros(0, dtype=np.float32)
                self._vx = np.zeros(0, dtype=np.float32)
                self._vy = np.zeros(0, dtype=np.float32)
                self._p_age = np.zeros(0, dtype=np.float32)
                self._p_life = np.zeros(0, dtype=np.float32)
                self._p_energy = np.zeros(0, dtype=np.float32)

        # Advance stardust sparks
        if self._sx.size > 0:
            if dt > 0.0:
                self._s_age += np.float32(dt)
            s_alive = self._s_age < self._s_life
            if np.any(s_alive):
                self._sx = self._sx[s_alive]
                self._sy = self._sy[s_alive]
                self._s_age = self._s_age[s_alive]
                self._s_life = self._s_life[s_alive]
                self._s_amp = self._s_amp[s_alive]

                t = np.clip(self._s_age / self._s_life, 0.0, 1.0)
                twinkle = np.power(np.sin(np.pi * t), 1.4).astype(np.float32)
                s_e = np.clip(self._s_amp * twinkle, 0.0, 1.0).astype(np.float32)
                s_t = np.clip(0.55 + 0.45 * twinkle, 0.0, 1.0).astype(np.float32)

                mask = s_e >= self._TRAIL_CUTOFF
                if np.any(mask):
                    np.maximum.at(self._energy, (self._sy[mask], self._sx[mask]), s_e[mask])
                    np.maximum.at(self._temp, (self._sy[mask], self._sx[mask]), s_t[mask])
            else:
                self._sx = np.zeros(0, dtype=np.intp)
                self._sy = np.zeros(0, dtype=np.intp)
                self._s_age = np.zeros(0, dtype=np.float32)
                self._s_life = np.zeros(0, dtype=np.float32)
                self._s_amp = np.zeros(0, dtype=np.float32)

    def _render_buffers(self, colormap_name: str) -> np.ndarray:
        """Convert energy and temperature trail buffers into a (32, 64, 3) uint8 RGB frame."""
        if not np.any(self._energy > 0.0):
            return np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

        lut, peak_color = get_colormap(colormap_name)
        temp_vals = np.clip(self._temp, 0.0, 1.0)
        indices = np.clip(np.round(temp_vals * (len(lut) - 1)), 0, len(lut) - 1).astype(np.intp)
        rgb = lut[indices].astype(np.float32)

        # Hot core flash blend toward colormap peak_color
        hot_mask = (self._temp > 0.90) & (self._energy > 0.85)
        if np.any(hot_mask):
            peak_arr = np.asarray(peak_color, dtype=np.float32)
            rgb[hot_mask] = 0.45 * rgb[hot_mask] + 0.55 * peak_arr

        brightness = np.where(
            self._energy > 0.0,
            np.power(np.clip(self._energy, 0.0, 1.0), 0.75),
            0.0,
        ).astype(np.float32)

        rgb *= brightness[..., np.newaxis]
        return np.clip(np.round(rgb), 0, 255).astype(np.uint8)

    def render(self, ctx: EffectContext) -> np.ndarray:
        """Render a single (32, 64, 3) uint8 RGB frame."""
        raw_dt = float(ctx.dt)
        safe_dt = 0.0 if np.isnan(raw_dt) else max(0.0, min(0.25, raw_dt))

        if ctx.spectrum is None:
            spectrum = np.zeros(0, dtype=np.float32)
        else:
            spectrum = np.asarray(ctx.spectrum, dtype=np.float32).reshape(-1)
            if spectrum.size > 0:
                spectrum = np.nan_to_num(spectrum, nan=0.0, posinf=1.0, neginf=0.0)

        gain = max(0.0, float(ctx.gain))
        levels = np.clip(spectrum * gain, 0.0, 1.0) if spectrum.size > 0 else spectrum
        max_level = float(np.max(levels)) if levels.size > 0 else 0.0

        self._cooldown = max(0.0, self._cooldown - safe_dt)

        # Decay and advance existing simulation before spawning new impulses
        self._step_physics(safe_dt)

        if max_level >= self._SILENCE_GATE:
            bass_end = max(1, levels.size // 4)
            mid_start = max(1, levels.size // 3)
            bass = float(np.mean(levels[:bass_end]))
            mid_high = float(np.mean(levels[mid_start:])) if mid_start < levels.size else bass

            flux = bass - self._prev_bass
            onset_thresh = max(0.06, 0.35 * self._bass_ema)

            should_burst = (
                not self._has_fired
                or (self._cooldown <= 0.0 and (flux > onset_thresh or bass > 0.55))
            )
            if should_burst:
                self._spawn_burst(max(bass, max_level * 0.6))
                self._cooldown = 0.18
                self._has_fired = True

            if mid_high > 0.04:
                self._spawn_stardust(mid_high)

            self._prev_bass = bass
            self._bass_ema = 0.85 * self._bass_ema + 0.15 * bass
        else:
            self._prev_bass = 0.0
            self._bass_ema *= float(np.exp(-4.0 * safe_dt)) if safe_dt > 0.0 else 1.0

        return self._render_buffers(ctx.colormap)


__all__ = ["BeatFireworksEffect"]
