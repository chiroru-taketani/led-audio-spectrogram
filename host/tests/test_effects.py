"""Unit tests for visualization effects, peak hold physics, and colormaps."""

from __future__ import annotations

import numpy as np
import pytest

from led_spectrogram.effects import (
    COLORMAPS,
    EFFECT_REGISTRY,
    EffectContext,
    PeakBarsEffect,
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
