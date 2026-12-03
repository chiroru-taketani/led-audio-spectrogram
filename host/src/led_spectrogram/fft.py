"""Logarithmic-band FFT spectrum analyzer with dB scaling and temporal smoothing."""

from __future__ import annotations

import math

import numpy as np


class SpectrumAnalyzer:
    """Compute smoothed logarithmic-frequency spectrum bands from mono audio."""

    def __init__(
        self,
        sample_rate: float = 44100.0,
        fft_size: int = 2048,
        num_bands: int = 32,
        min_freq: float = 40.0,
        max_freq: float = 16000.0,
        min_db: float = -65.0,
        max_db: float = 0.0,
        attack: float = 0.7,
        release: float = 0.25,
    ) -> None:
        if fft_size < 16:
            raise ValueError("fft_size must be at least 16")
        if num_bands < 1:
            raise ValueError("num_bands must be at least 1")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if min_db >= max_db:
            raise ValueError("min_db must be strictly less than max_db")

        self._sample_rate = float(sample_rate)
        self._fft_size = int(fft_size)
        self._num_bands = int(num_bands)
        self._min_freq = float(min_freq)
        self._max_freq = float(max_freq)
        self._min_db = float(min_db)
        self._max_db = float(max_db)
        self._attack = float(np.clip(attack, 0.0, 1.0))
        self._release = float(np.clip(release, 0.0, 1.0))

        self._window = np.hanning(self._fft_size).astype(np.float64)
        self._window_scale = float(np.sum(self._window) / 2.0) or 1.0

        self._freqs = np.fft.rfftfreq(self._fft_size, d=1.0 / self._sample_rate)
        self._band_edges: np.ndarray = np.empty(0, dtype=np.float64)
        self._band_centers: np.ndarray = np.empty(0, dtype=np.float64)
        self._band_bins: list[np.ndarray] = []
        self._smoothed = np.zeros(self._num_bands, dtype=np.float32)

        self._rebuild_bands()

    @property
    def sample_rate(self) -> float:
        return self._sample_rate

    @property
    def fft_size(self) -> int:
        return self._fft_size

    @property
    def num_bands(self) -> int:
        return self._num_bands

    @property
    def band_edges(self) -> np.ndarray:
        return self._band_edges.copy()

    @property
    def band_centers(self) -> np.ndarray:
        return self._band_centers.copy()

    def set_num_bands(self, num_bands: int) -> None:
        if num_bands < 1:
            raise ValueError("num_bands must be at least 1")
        if num_bands == self._num_bands:
            return
        self._num_bands = int(num_bands)
        self._rebuild_bands()

    def set_sample_rate(self, sample_rate: float) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if math.isclose(sample_rate, self._sample_rate, rel_tol=1e-6):
            return
        self._sample_rate = float(sample_rate)
        self._freqs = np.fft.rfftfreq(self._fft_size, d=1.0 / self._sample_rate)
        self._rebuild_bands()

    def reset(self) -> None:
        """Reset temporal smoothing state to zero."""
        self._smoothed = np.zeros(self._num_bands, dtype=np.float32)

    def _rebuild_bands(self) -> None:
        nyquist = self._sample_rate * 0.5
        high_freq = min(self._max_freq, nyquist * 0.99)
        low_freq = max(1.0, min(self._min_freq, high_freq * 0.5))

        self._band_edges = np.geomspace(low_freq, high_freq, self._num_bands + 1)
        self._band_centers = np.sqrt(self._band_edges[:-1] * self._band_edges[1:])

        self._band_bins = []
        for idx in range(self._num_bands):
            f_lo = self._band_edges[idx]
            f_hi = self._band_edges[idx + 1]
            if idx == self._num_bands - 1:
                mask = (self._freqs >= f_lo) & (self._freqs <= f_hi)
            else:
                mask = (self._freqs >= f_lo) & (self._freqs < f_hi)
            bins = np.flatnonzero(mask)
            self._band_bins.append(bins)

        self._smoothed = np.zeros(self._num_bands, dtype=np.float32)

    def _prepare_samples(self, samples: np.ndarray) -> np.ndarray:
        arr = np.asarray(samples, dtype=np.float64).reshape(-1)
        if arr.size == self._fft_size:
            return arr
        if arr.size > self._fft_size:
            return arr[-self._fft_size :]
        padded = np.zeros(self._fft_size, dtype=np.float64)
        if arr.size > 0:
            padded[-arr.size :] = arr
        return padded

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Analyze mono audio samples and return smoothed band levels in [0.0, 1.0]."""
        buf = self._prepare_samples(samples)
        # Remove DC offset slightly? Keep pure AC zero-mean without harming sine tests
        windowed = buf * self._window
        spectrum = np.abs(np.fft.rfft(windowed)) / self._window_scale

        band_mags = np.empty(self._num_bands, dtype=np.float64)
        for idx, bins in enumerate(self._band_bins):
            if bins.size > 0:
                band_mags[idx] = float(np.max(spectrum[bins]))
            else:
                # Band narrower than FFT bin spacing: linearly interpolate at center freq
                band_mags[idx] = float(
                    np.interp(self._band_centers[idx], self._freqs, spectrum)
                )

        db = 20.0 * np.log10(np.maximum(band_mags, 1e-12))
        normalized = np.clip(
            (db - self._min_db) / (self._max_db - self._min_db),
            0.0,
            1.0,
        ).astype(np.float32)

        rising = normalized > self._smoothed
        alpha = np.where(rising, self._attack, self._release).astype(np.float32)
        self._smoothed = self._smoothed + alpha * (normalized - self._smoothed)
        # Snap negligible residual tails to exact zero so silence converges cleanly
        self._smoothed[self._smoothed < 1e-4] = 0.0
        return self._smoothed.copy()
