"""Dip-to-black fade transition controller between visualization effects."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .base import FRAME_SHAPE, Effect, EffectContext

TransitionPhase = Literal["idle", "fade_out", "fade_in"]


def _smoothstep(u: float) -> float:
    """Evaluate cubic Hermite smoothstep on [0, 1]."""
    u_clamped = max(0.0, min(1.0, u))
    return u_clamped * u_clamped * (3.0 - 2.0 * u_clamped)


def _scale_frame(frame: np.ndarray, alpha: float) -> np.ndarray:
    """Scale an RGB uint8 frame by alpha in [0, 1], returning (32, 64, 3) uint8."""
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.shape != FRAME_SHAPE:
        raise ValueError(f"Expected frame shape {FRAME_SHAPE}, got {arr.shape}")
    a = max(0.0, min(1.0, float(alpha)))
    if a <= 0.0:
        return np.zeros(FRAME_SHAPE, dtype=np.uint8)
    if a >= 1.0:
        return arr.copy()
    scaled = np.rint(arr.astype(np.float32) * a)
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


class EffectTransition:
    """Manages smooth dip-to-black (fade-out -> switch -> fade-in) transitions."""

    def __init__(
        self,
        fade_out_sec: float = 0.25,
        fade_in_sec: float = 0.25,
    ) -> None:
        self._fade_out_sec = max(0.0, float(fade_out_sec))
        self._fade_in_sec = max(0.0, float(fade_in_sec))
        self._current_effect: Effect | None = None
        self._current_key: str | None = None
        self._pending_effect: Effect | None = None
        self._pending_key: str | None = None
        self._phase: TransitionPhase = "idle"
        self._elapsed: float = 0.0

    @property
    def phase(self) -> TransitionPhase:
        return self._phase

    @property
    def is_transitioning(self) -> bool:
        return self._phase != "idle"

    @property
    def brightness_scale(self) -> float:
        if self._phase == "idle":
            return 1.0
        if self._phase == "fade_out":
            if self._fade_out_sec <= 0.0:
                return 0.0
            u = min(1.0, self._elapsed / self._fade_out_sec)
            return 1.0 - _smoothstep(u)
        # fade_in
        if self._fade_in_sec <= 0.0:
            return 1.0
        u = min(1.0, self._elapsed / self._fade_in_sec)
        return _smoothstep(u)

    @property
    def active_effect_id(self) -> str:
        if self._current_effect is None:
            return ""
        return self._current_effect.effect_id

    def reset(self) -> None:
        """Clear all state so the next frame renders immediately without fade."""
        self._current_effect = None
        self._current_key = None
        self._pending_effect = None
        self._pending_key = None
        self._phase = "idle"
        self._elapsed = 0.0

    def _switch_to_pending(self) -> None:
        self._current_effect = self._pending_effect
        self._current_key = self._pending_key
        self._pending_effect = None
        self._pending_key = None
        self._phase = "fade_in"
        self._elapsed = 0.0

    def render(
        self,
        target_effect: Effect,
        ctx: EffectContext,
        *,
        target_key: str | None = None,
    ) -> np.ndarray:
        """Render the current or transitioning frame for target_effect."""
        key = target_key if target_key is not None else target_effect.effect_id
        dt = max(0.0, float(ctx.dt))

        # First frame: render immediately with no startup fade.
        if self._current_effect is None:
            self._current_effect = target_effect
            self._current_key = key
            self._pending_effect = None
            self._pending_key = None
            self._phase = "idle"
            self._elapsed = 0.0
            return _scale_frame(target_effect.render(ctx), 1.0)

        # Detect effect switches or mid-transition reversals.
        if self._phase == "idle":
            if key != self._current_key:
                if self._fade_out_sec <= 0.0 and self._fade_in_sec <= 0.0:
                    self._current_effect = target_effect
                    self._current_key = key
                    return _scale_frame(target_effect.render(ctx), 1.0)
                self._pending_effect = target_effect
                self._pending_key = key
                if self._fade_out_sec <= 0.0:
                    self._switch_to_pending()
                else:
                    self._phase = "fade_out"
                    self._elapsed = 0.0
            else:
                self._current_effect = target_effect
        elif self._phase == "fade_out":
            if key == self._current_key:
                # User switched back to outgoing effect: reverse smoothly into fade_in.
                u_out = (
                    min(1.0, self._elapsed / self._fade_out_sec)
                    if self._fade_out_sec > 0.0
                    else 1.0
                )
                u_in = 1.0 - u_out
                self._current_effect = target_effect
                self._pending_effect = None
                self._pending_key = None
                self._phase = "fade_in"
                self._elapsed = u_in * self._fade_in_sec if self._fade_in_sec > 0.0 else 0.0
            elif key != self._pending_key:
                self._pending_effect = target_effect
                self._pending_key = key
            else:
                self._pending_effect = target_effect
        elif self._phase == "fade_in":
            if key != self._current_key:
                # Rapid switch mid-fade-in: reverse smoothly into fade_out.
                u_in = (
                    min(1.0, self._elapsed / self._fade_in_sec)
                    if self._fade_in_sec > 0.0
                    else 1.0
                )
                u_out = 1.0 - u_in
                self._pending_effect = target_effect
                self._pending_key = key
                if self._fade_out_sec <= 0.0:
                    self._switch_to_pending()
                else:
                    self._phase = "fade_out"
                    self._elapsed = u_out * self._fade_out_sec
            else:
                self._current_effect = target_effect

        # Execute active phase.
        if self._phase == "fade_out":
            assert self._current_effect is not None
            outgoing = self._current_effect.render(ctx)
            if self._elapsed == 0.0 and int(np.max(outgoing)) == 0:
                self._switch_to_pending()
            else:
                self._elapsed += dt
                u = (
                    min(1.0, self._elapsed / self._fade_out_sec)
                    if self._fade_out_sec > 0.0
                    else 1.0
                )
                alpha = 1.0 - _smoothstep(u)
                frame = _scale_frame(outgoing, alpha)
                if u >= 1.0:
                    self._switch_to_pending()
                    return np.zeros(FRAME_SHAPE, dtype=np.uint8)
                return frame

        if self._phase == "fade_in":
            assert self._current_effect is not None
            target = self._current_effect.render(ctx)
            if self._fade_in_sec <= 0.0:
                self._phase = "idle"
                self._elapsed = 0.0
                return _scale_frame(target, 1.0)
            self._elapsed += dt
            u = min(1.0, self._elapsed / self._fade_in_sec)
            alpha = _smoothstep(u)
            frame = _scale_frame(target, alpha)
            if u >= 1.0:
                self._phase = "idle"
                self._elapsed = 0.0
            return frame

        # idle
        assert self._current_effect is not None
        return _scale_frame(self._current_effect.render(ctx), 1.0)
