"""Unit tests for visualization effects, peak hold physics, and colormaps."""

from __future__ import annotations

import numpy as np
import pytest

from led_spectrogram.effects import (
    COLORMAPS,
    EFFECT_REGISTRY,
    EffectContext,
    MirrorBarsEffect,
    NowPlayingEffect,
    OscilloscopeEffect,
    PeakBarsEffect,
    WaterfallEffect,
)
from led_spectrogram.patterns import PATTERN_NAMES, generate_test_pattern


@pytest.mark.parametrize("num_bands", [32, 64])
def test_peak_bars_output_shape_and_dtype(num_bands: int) -> None:
    effect = EFFECT_REGISTRY.create("peak_bars")
    spectrum = np.linspace(0.1, 1.0, num_bands, dtype=np.float32)
    frame = effect.render(EffectContext(spectrum=spectrum, dt=1.0 / 30.0))

    assert frame.shape == (32, 64, 3)
    assert frame.dtype == np.uint8
    assert int(np.max(frame)) > 0


def test_peak_hold_stays_then_falls_with_gravity() -> None:
    effect = PeakBarsEffect(hold_time=0.2, gravity=2.0)

    # Spike band 5 to 0.9
    spike = np.zeros(32, dtype=np.float32)
    spike[5] = 0.9
    effect.render(EffectContext(spectrum=spike, dt=0.05))
    assert np.isclose(effect.peaks[5], 0.9, atol=1e-4)

    # Drop signal to zero; during hold_time (0.2s), peak must remain held at 0.9
    zeros = np.zeros(32, dtype=np.float32)
    effect.render(EffectContext(spectrum=zeros, dt=0.10))
    assert np.isclose(effect.peaks[5], 0.9, atol=1e-4)
    effect.render(EffectContext(spectrum=zeros, dt=0.10))
    assert np.isclose(effect.peaks[5], 0.9, atol=1e-4)

    # After hold_time expires, gravity must pull peak downward progressively
    effect.render(EffectContext(spectrum=zeros, dt=0.10))
    peak_after_fall_1 = float(effect.peaks[5])
    assert peak_after_fall_1 < 0.9

    effect.render(EffectContext(spectrum=zeros, dt=0.10))
    peak_after_fall_2 = float(effect.peaks[5])
    assert peak_after_fall_2 < peak_after_fall_1

    # Eventually settles to 0.0
    for _ in range(30):
        effect.render(EffectContext(spectrum=zeros, dt=0.10))
    assert float(effect.peaks[5]) == 0.0


def test_colormap_switching_changes_rendered_colors() -> None:
    spectrum = np.full(32, 0.75, dtype=np.float32)
    frames: dict[str, np.ndarray] = {}
    for cmap_name in COLORMAPS:
        effect = PeakBarsEffect()
        frames[cmap_name] = effect.render(
            EffectContext(spectrum=spectrum, dt=1.0 / 30.0, colormap=cmap_name)
        )

    assert not np.array_equal(frames["neon"], frames["fire"])
    assert not np.array_equal(frames["fire"], frames["cyan_magenta"])
    assert not np.array_equal(frames["neon"], frames["matrix"])


def test_gain_scales_bar_height() -> None:
    spectrum = np.full(32, 0.25, dtype=np.float32)
    effect_low = PeakBarsEffect()
    frame_low = effect_low.render(EffectContext(spectrum=spectrum, gain=1.0))

    effect_high = PeakBarsEffect()
    frame_high = effect_high.render(EffectContext(spectrum=spectrum, gain=3.0))

    lit_low = int(np.count_nonzero(np.any(frame_low > 0, axis=-1)))
    lit_high = int(np.count_nonzero(np.any(frame_high > 0, axis=-1)))
    assert lit_high > lit_low


def test_test_patterns_output_valid_frames() -> None:
    for pattern_id, _ in PATTERN_NAMES:
        frame = generate_test_pattern(pattern_id, elapsed_sec=0.5)
        assert frame.shape == (32, 64, 3)
        assert frame.dtype == np.uint8
        assert int(np.max(frame)) > 0


@pytest.mark.parametrize(
    "effect_id",
    ["peak_bars", "waterfall", "mirror_bars", "oscilloscope", "now_playing"],
)
def test_all_registered_effects_render_and_reset(effect_id: str) -> None:
    effect = EFFECT_REGISTRY.create(effect_id)
    spectrum = np.linspace(0.2, 1.0, 32, dtype=np.float32)
    waveform = np.sin(np.linspace(0.0, 4.0 * np.pi, 512, dtype=np.float32)).astype(
        np.float32
    )

    frame_neon = effect.render(
        EffectContext(
            spectrum=spectrum,
            dt=1.0 / 30.0,
            colormap="neon",
            waveform=waveform,
            media_title="Test Song",
            media_artist="Test Artist",
            media_playing=True,
        )
    )
    assert frame_neon.shape == (32, 64, 3)
    assert frame_neon.dtype == np.uint8
    assert int(np.max(frame_neon)) > 0

    effect.reset()
    frame_fire = effect.render(
        EffectContext(
            spectrum=spectrum,
            dt=1.0 / 30.0,
            colormap="fire",
            waveform=waveform,
            media_title="Test Song",
            media_artist="Test Artist",
            media_playing=True,
        )
    )
    assert frame_fire.shape == (32, 64, 3)
    assert not np.array_equal(frame_neon, frame_fire)


def test_waterfall_scrolls_upward() -> None:
    effect = WaterfallEffect()
    loud = np.linspace(0.2, 1.0, 64, dtype=np.float32)
    frame1 = effect.render(EffectContext(spectrum=loud, colormap="neon"))
    bottom_row = frame1[-1].copy()
    assert int(np.max(bottom_row)) > 0
    assert int(np.max(frame1[:-1])) == 0

    silence = np.zeros(64, dtype=np.float32)
    frame2 = effect.render(EffectContext(spectrum=silence, colormap="neon"))
    assert np.array_equal(frame2[-2], bottom_row)
    assert int(np.max(frame2[-1])) == 0

    effect.reset()
    frame3 = effect.render(EffectContext(spectrum=silence, colormap="neon"))
    assert int(np.max(frame3)) == 0


@pytest.mark.parametrize("num_bands", [32, 64])
def test_mirror_bars_vertical_symmetry(num_bands: int) -> None:
    effect = MirrorBarsEffect(hold_time=0.05, gravity=2.0)
    spectrum = np.linspace(0.1, 0.9, num_bands, dtype=np.float32)

    frame1 = effect.render(EffectContext(spectrum=spectrum, dt=1.0 / 30.0))
    assert np.array_equal(frame1[:16][::-1], frame1[16:])
    assert int(np.max(frame1)) > 0

    # Symmetry must hold while peak dots are falling on silence
    zeros = np.zeros(num_bands, dtype=np.float32)
    frame2 = effect.render(EffectContext(spectrum=zeros, dt=0.10))
    assert np.array_equal(frame2[:16][::-1], frame2[16:])


def test_oscilloscope_waveform_none_and_decay() -> None:
    effect = OscilloscopeEffect()

    # Safe handling when waveform is None
    frame_none = effect.render(
        EffectContext(spectrum=np.zeros(32, dtype=np.float32), waveform=None)
    )
    assert frame_none.shape == (32, 64, 3)
    assert frame_none.dtype == np.uint8

    # Sine wave draws across multiple rows and decays on silence
    t = np.linspace(0.0, 4.0 * np.pi, 512, dtype=np.float32)
    sine = np.sin(t).astype(np.float32)
    frame_sine = effect.render(
        EffectContext(
            spectrum=np.zeros(32, dtype=np.float32),
            waveform=sine,
            dt=1.0 / 30.0,
        )
    )
    lit_rows = np.where(np.any(frame_sine > 0, axis=(1, 2)))[0]
    assert lit_rows.size > 5

    zero_wave = np.zeros(512, dtype=np.float32)
    frame_decay = effect.render(
        EffectContext(
            spectrum=np.zeros(32, dtype=np.float32),
            waveform=zero_wave,
            dt=1.0 / 30.0,
        )
    )
    assert int(np.sum(frame_decay)) < int(np.sum(frame_sine))

    effect.reset()
    frame_reset = effect.render(
        EffectContext(
            spectrum=np.zeros(32, dtype=np.float32),
            waveform=zero_wave,
            dt=1.0 / 30.0,
        )
    )
    # Only the center baseline (y=15 or 16) is lit on zero waveform
    lit_after_reset = np.where(np.any(frame_reset > 0, axis=(1, 2)))[0]
    assert lit_after_reset.size <= 2


def test_now_playing_scrolling_and_fallback() -> None:
    effect = NowPlayingEffect(scroll_speed=20.0)
    silence = np.zeros(32, dtype=np.float32)

    # Empty track shows fallback text cleanly
    frame_empty = effect.render(EffectContext(spectrum=silence))
    assert frame_empty.shape == (32, 64, 3)
    assert int(np.max(frame_empty)) > 0

    # Long title scrolls across frames when dt advances
    long_title = "A VERY LONG TRACK TITLE THAT SCROLLS ACROSS THE LED MATRIX"
    frame_t0 = effect.render(
        EffectContext(
            spectrum=silence,
            dt=0.25,
            media_title=long_title,
            media_artist="ARTIST",
        )
    )
    frame_t1 = effect.render(
        EffectContext(
            spectrum=silence,
            dt=0.25,
            media_title=long_title,
            media_artist="ARTIST",
        )
    )
    assert not np.array_equal(frame_t0, frame_t1)
