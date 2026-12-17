"""Unit tests for EffectTransition dip-to-black fade transitions."""

from __future__ import annotations

import numpy as np

from led_spectrogram.effects import FRAME_SHAPE, Effect, EffectContext, EffectTransition


class _SolidEffect(Effect):
    """Test helper effect returning a constant solid RGB color."""

    def __init__(self, effect_id: str, color: tuple[int, int, int]) -> None:
        self.effect_id = effect_id
        self.display_name = effect_id
        self._color = np.array(color, dtype=np.uint8)

    def render(self, ctx: EffectContext) -> np.ndarray:
        del ctx
        frame = np.empty(FRAME_SHAPE, dtype=np.uint8)
        frame[:, :] = self._color
        return frame


def _ctx(dt: float = 0.05) -> EffectContext:
    return EffectContext(spectrum=np.zeros(32, dtype=np.float32), dt=dt)


def test_first_frame_renders_immediately_without_fade() -> None:
    tr = EffectTransition(fade_out_sec=0.25, fade_in_sec=0.25)
    eff_a = _SolidEffect("a", (200, 100, 50))

    frame = tr.render(eff_a, _ctx(0.05))
    assert frame.shape == FRAME_SHAPE
    assert frame.dtype == np.uint8
    assert np.all(frame == np.array([200, 100, 50], dtype=np.uint8))
    assert tr.phase == "idle"
    assert tr.is_transitioning is False
    assert tr.brightness_scale == 1.0
    assert tr.active_effect_id == "a"


def test_fade_out_black_dip_and_fade_in_monotonic() -> None:
    tr = EffectTransition(fade_out_sec=0.20, fade_in_sec=0.20)
    eff_a = _SolidEffect("a", (200, 0, 0))
    eff_b = _SolidEffect("b", (0, 200, 0))

    # Initial frame
    f0 = tr.render(eff_a, _ctx(0.05))
    assert int(f0[0, 0, 0]) == 200

    # Fade out over 4 steps of 0.05s = 0.20s
    out_reds: list[int] = []
    for _ in range(4):
        f = tr.render(eff_b, _ctx(0.05))
        assert int(f[0, 0, 1]) == 0  # still outgoing red effect
        out_reds.append(int(f[0, 0, 0]))

    # Monotonically decreasing and ends at black dip (0, 0, 0)
    assert out_reds[0] > out_reds[1] > out_reds[2] > out_reds[3] == 0
    assert tr.phase == "fade_in"
    assert tr.active_effect_id == "b"

    # Fade in over 4 steps of 0.05s = 0.20s
    in_greens: list[int] = []
    for _ in range(4):
        f = tr.render(eff_b, _ctx(0.05))
        assert int(f[0, 0, 0]) == 0  # new green effect
        in_greens.append(int(f[0, 0, 1]))

    assert 0 < in_greens[0] < in_greens[1] < in_greens[2] < in_greens[3] == 200
    assert tr.phase == "idle"
    assert tr.is_transitioning is False
    assert tr.brightness_scale == 1.0


def test_skip_fade_out_when_outgoing_frame_is_all_zero() -> None:
    tr = EffectTransition(fade_out_sec=0.25, fade_in_sec=0.20)
    eff_dark = _SolidEffect("dark", (0, 0, 0))
    eff_bright = _SolidEffect("bright", (0, 0, 200))

    tr.render(eff_dark, _ctx(0.05))
    # Switch from all-zero frame -> skips fade-out and enters fade-in immediately
    f = tr.render(eff_bright, _ctx(0.05))
    assert tr.phase == "fade_in"
    assert tr.active_effect_id == "bright"
    assert int(f[0, 0, 2]) > 0


def test_mid_fade_in_rapid_switch_and_reverse_back_continuous_alpha() -> None:
    tr = EffectTransition(fade_out_sec=0.20, fade_in_sec=0.20)
    eff_a = _SolidEffect("a", (200, 200, 200))
    eff_b = _SolidEffect("b", (200, 200, 200))
    eff_c = _SolidEffect("c", (200, 200, 200))

    tr.render(eff_a, _ctx(0.05))
    # Advance halfway into fade_out (0.10s / 0.20s -> alpha = 0.5)
    f_out = tr.render(eff_b, _ctx(0.10))
    assert tr.phase == "fade_out"
    assert int(f_out[0, 0, 0]) == 100

    # Reverse back to eff_a -> smoothly reverses into fade_in from alpha=0.5
    f_rev = tr.render(eff_a, _ctx(0.0))
    assert tr.phase == "fade_in"
    assert tr.active_effect_id == "a"
    assert int(f_rev[0, 0, 0]) == 100

    # Advance slightly in fade_in (alpha > 0.5)
    f_in = tr.render(eff_a, _ctx(0.05))
    scale_before = tr.brightness_scale
    assert int(f_in[0, 0, 0]) > 100

    # Rapid switch to eff_c mid-fade-in -> smoothly reverses into fade_out
    f_rapid = tr.render(eff_c, _ctx(0.0))
    assert tr.phase == "fade_out"
    assert abs(tr.brightness_scale - scale_before) < 1e-6
    assert int(f_rapid[0, 0, 0]) == int(f_in[0, 0, 0])


def test_zero_fade_duration_switches_instantly() -> None:
    tr = EffectTransition(fade_out_sec=0.0, fade_in_sec=0.0)
    eff_a = _SolidEffect("a", (255, 0, 0))
    eff_b = _SolidEffect("b", (0, 255, 0))

    tr.render(eff_a, _ctx(0.05))
    f = tr.render(eff_b, _ctx(0.05))
    assert np.all(f == np.array([0, 255, 0], dtype=np.uint8))
    assert tr.phase == "idle"
    assert tr.is_transitioning is False
    assert tr.active_effect_id == "b"


def test_dt_zero_and_negative_dt_safety() -> None:
    tr = EffectTransition(fade_out_sec=0.20, fade_in_sec=0.20)
    eff_a = _SolidEffect("a", (200, 0, 0))
    eff_b = _SolidEffect("b", (0, 200, 0))

    tr.render(eff_a, _ctx(0.05))
    f1 = tr.render(eff_b, _ctx(0.0))
    assert tr.phase == "fade_out"
    assert np.all(f1 == np.array([200, 0, 0], dtype=np.uint8))

    f2 = tr.render(eff_b, _ctx(-1.0))
    assert tr.phase == "fade_out"
    assert np.all(f2 == np.array([200, 0, 0], dtype=np.uint8))


def test_reset_clears_state_for_immediate_next_frame() -> None:
    tr = EffectTransition(fade_out_sec=0.25, fade_in_sec=0.25)
    eff_a = _SolidEffect("a", (200, 0, 0))
    eff_b = _SolidEffect("b", (0, 200, 0))

    tr.render(eff_a, _ctx(0.05))
    tr.render(eff_b, _ctx(0.05))
    assert tr.is_transitioning is True

    tr.reset()
    assert tr.phase == "idle"
    assert tr.is_transitioning is False
    assert tr.brightness_scale == 1.0
    assert tr.active_effect_id == ""

    f = tr.render(eff_b, _ctx(0.05))
    assert tr.phase == "idle"
    assert np.all(f == np.array([0, 200, 0], dtype=np.uint8))


def test_target_key_override() -> None:
    tr = EffectTransition(fade_out_sec=0.20, fade_in_sec=0.20)
    eff_a = _SolidEffect("shared", (200, 0, 0))
    eff_b = _SolidEffect("shared", (0, 200, 0))

    tr.render(eff_a, _ctx(0.05), target_key="key1")
    f = tr.render(eff_b, _ctx(0.10), target_key="key2")
    assert tr.phase == "fade_out"
    assert int(f[0, 0, 0]) == 100
