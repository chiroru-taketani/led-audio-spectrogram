"""Unit tests for logarithmic-band FFT spectrum analyzer."""

from __future__ import annotations

import numpy as np
import pytest

from led_spectrogram.fft import SpectrumAnalyzer


def _make_sine(freq_hz: float, sample_rate: float = 44100.0, n_samples: int = 2048) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    return (0.9 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


@pytest.mark.parametrize("num_bands", [32, 64])
@pytest.mark.parametrize("target_freq", [220.0, 1000.0, 4000.0, 8000.0])
def test_sine_wave_peaks_in_expected_log_band(num_bands: int, target_freq: float) -> None:
    analyzer = SpectrumAnalyzer(
        sample_rate=44100.0,
        fft_size=2048,
        num_bands=num_bands,
        attack=1.0,
        release=1.0,
    )
    sine = _make_sine(target_freq, sample_rate=44100.0, n_samples=2048)
    spectrum = analyzer.process(sine)

    assert spectrum.shape == (num_bands,)
    assert spectrum.dtype == np.float32
    assert float(np.min(spectrum)) >= 0.0
    assert float(np.max(spectrum)) <= 1.0

    edges = analyzer.band_edges
    expected_band = int(np.searchsorted(edges, target_freq, side="right") - 1)
    expected_band = max(0, min(num_bands - 1, expected_band))

    peak_band = int(np.argmax(spectrum))
    assert abs(peak_band - expected_band) <= 1
    assert float(spectrum[peak_band]) > 0.75


@pytest.mark.parametrize("num_bands", [32, 64])
def test_silence_converges_to_zero(num_bands: int) -> None:
    analyzer = SpectrumAnalyzer(
        sample_rate=44100.0,
        fft_size=2048,
        num_bands=num_bands,
        attack=0.8,
        release=0.3,
    )
    # Excite bands first with a 1 kHz tone
    loud = analyzer.process(_make_sine(1000.0))
    assert float(np.max(loud)) > 0.5

    silence = np.zeros(2048, dtype=np.float32)
    out = loud
    for _ in range(40):
        out = analyzer.process(silence)

    assert np.allclose(out, 0.0, atol=1e-4)
    assert float(np.max(out)) == 0.0


def test_dynamic_band_count_switch_and_smoothing() -> None:
    analyzer = SpectrumAnalyzer(
        sample_rate=44100.0,
        fft_size=2048,
        num_bands=32,
        attack=0.5,
        release=0.2,
    )
    tone = _make_sine(1000.0)
    first = analyzer.process(tone)
    second = analyzer.process(tone)
    # Attack smoothing should rise progressively toward the steady tone peak
    assert float(np.max(second)) > float(np.max(first))

    # Release should decay slower than instant drop
    after_one_silence = analyzer.process(np.zeros(2048, dtype=np.float32))
    assert 0.0 < float(np.max(after_one_silence)) < float(np.max(second))

    # Switching 32 -> 64 bands updates output shape and resets state
    analyzer.set_num_bands(64)
    assert analyzer.num_bands == 64
    out64 = analyzer.process(np.zeros(2048, dtype=np.float32))
    assert out64.shape == (64,)
    assert float(np.max(out64)) == 0.0
