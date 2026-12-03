"""Audio device enumeration and thread-safe real-time ring-buffer capture."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable

import numpy as np

try:
    import sounddevice as sd
except Exception as _exc:  # pragma: no cover - defensive import guard
    sd = None  # type: ignore[assignment]
    _IMPORT_ERROR: str | None = str(_exc)
else:
    _IMPORT_ERROR = None

_LOOPBACK_KEYWORDS = ("blackhole", "loopback", "soundflower", "vb-cable", "aggregate")


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata for an available audio input device."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate: float
    is_loopback_hint: bool = False

    @property
    def label(self) -> str:
        prefix = "[Loopback] " if self.is_loopback_hint else ""
        return f"[{self.index}] {prefix}{self.name} ({self.max_input_channels}ch)"


def list_input_devices() -> tuple[list[AudioDeviceInfo], str | None]:
    """Enumerate available input audio devices safely.

    Returns (devices, error_message). Never raises PortAudio errors.
    """
    if sd is None:
        return [], f"sounddevice unavailable: {_IMPORT_ERROR}"

    try:
        raw_devices = sd.query_devices()
    except Exception as exc:
        return [], f"Failed to query audio devices: {exc}"

    devices: list[AudioDeviceInfo] = []
    for idx, info in enumerate(raw_devices):
        max_in = int(info.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        name = str(info.get("name", f"Device {idx}"))
        lower_name = name.lower()
        is_loopback = any(keyword in lower_name for keyword in _LOOPBACK_KEYWORDS)
        default_sr = float(info.get("default_samplerate", 44100.0) or 44100.0)
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                max_input_channels=max_in,
                default_samplerate=default_sr,
                is_loopback_hint=is_loopback,
            )
        )

    # Sort loopback devices (e.g., BlackHole 2ch) to the top for convenience
    devices.sort(key=lambda d: (not d.is_loopback_hint, d.index))
    return devices, None


class AudioRingBuffer:
    """Fixed-capacity thread-safe ring buffer for mono float32 audio samples."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = int(capacity)
        self._buf = np.zeros(self._capacity, dtype=np.float32)
        self._write_pos = 0
        self._filled = 0
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    def write(self, samples: np.ndarray) -> None:
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = data.size
        if n == 0:
            return
        with self._lock:
            if n >= self._capacity:
                self._buf[:] = data[-self._capacity :]
                self._write_pos = 0
                self._filled = self._capacity
                return

            end_space = self._capacity - self._write_pos
            if n <= end_space:
                self._buf[self._write_pos : self._write_pos + n] = data
            else:
                self._buf[self._write_pos :] = data[:end_space]
                self._buf[: n - end_space] = data[end_space:]
            self._write_pos = (self._write_pos + n) % self._capacity
            self._filled = min(self._capacity, self._filled + n)

    def read_latest(self, num_samples: int | None = None) -> np.ndarray:
        """Return the latest num_samples in chronological order (zero-padded if needed)."""
        count = self._capacity if num_samples is None else int(num_samples)
        if count <= 0:
            return np.zeros(0, dtype=np.float32)
        if count > self._capacity:
            count = self._capacity

        with self._lock:
            if self._filled == 0:
                return np.zeros(count, dtype=np.float32)

            if self._filled < self._capacity:
                ordered = self._buf[: self._filled].copy()
            else:
                ordered = np.concatenate(
                    (self._buf[self._write_pos :], self._buf[: self._write_pos])
                )

        if ordered.size >= count:
            return ordered[-count:].copy()
        out = np.zeros(count, dtype=np.float32)
        out[-ordered.size :] = ordered
        return out

    def clear(self) -> None:
        with self._lock:
            self._buf.fill(0.0)
            self._write_pos = 0
            self._filled = 0


class AudioCapture:
    """Real-time audio input stream backed by sounddevice and AudioRingBuffer."""

    def __init__(
        self,
        samplerate: float = 44100.0,
        blocksize: int = 1024,
        buffer_size: int = 2048,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self._samplerate = float(samplerate)
        self._blocksize = int(blocksize)
        self._ring = AudioRingBuffer(max(buffer_size, blocksize))
        self._on_error = on_error

        self._lock = threading.Lock()
        self._stream: object | None = None
        self._running = False
        self._device_index: int | None = None
        self._last_error: str | None = None
        self._status_warning: str | None = None

    @property
    def samplerate(self) -> float:
        with self._lock:
            return self._samplerate

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def device_index(self) -> int | None:
        with self._lock:
            return self._device_index

    def _notify_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message
        if self._on_error is not None:
            try:
                self._on_error(message)
            except Exception:
                pass

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        del frames, time_info
        if status:
            with self._lock:
                self._status_warning = str(status)
        if indata.ndim == 2 and indata.shape[1] > 1:
            mono = np.mean(indata, axis=1, dtype=np.float32)
        else:
            mono = indata.reshape(-1).astype(np.float32, copy=False)
        self._ring.write(mono)

    def start(self, device_index: int | None = None) -> tuple[bool, str | None]:
        """Start capturing from the selected input device (or system default).

        Never raises on missing/unopenable audio hardware; returns (ok, error_message).
        """
        self.stop()

        if sd is None:
            msg = f"sounddevice unavailable: {_IMPORT_ERROR}"
            self._notify_error(msg)
            return False, msg

        try:
            dev_info = (
                sd.query_devices(device_index, kind="input")
                if device_index is not None
                else sd.query_devices(kind="input")
            )
        except Exception as exc:
            msg = f"No usable audio input device: {exc}"
            self._notify_error(msg)
            return False, msg

        max_channels = int(dev_info.get("max_input_channels", 0))
        if max_channels <= 0:
            msg = "Selected audio device has no input channels"
            self._notify_error(msg)
            return False, msg

        channels = min(2, max_channels)
        target_sr = float(dev_info.get("default_samplerate", self._samplerate) or self._samplerate)

        try:
            stream = sd.InputStream(
                device=device_index,
                samplerate=target_sr,
                blocksize=self._blocksize,
                channels=channels,
                dtype="float32",
                callback=self._audio_callback,
            )
            stream.start()
        except Exception as exc:
            msg = f"Failed to open audio stream: {exc}"
            self._notify_error(msg)
            return False, msg

        self._ring.clear()
        with self._lock:
            self._stream = stream
            self._running = True
            self._device_index = device_index
            self._samplerate = target_sr
            self._last_error = None
            self._status_warning = None
        return True, None

    def stop(self) -> None:
        """Stop and close any active audio input stream safely."""
        with self._lock:
            stream = self._stream
            self._stream = None
            self._running = False

        if stream is not None:
            try:
                stream.stop()  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                stream.close()  # type: ignore[attr-defined]
            except Exception:
                pass

    def read_latest(self, num_samples: int | None = None) -> np.ndarray:
        """Read the latest captured mono float32 audio samples."""
        return self._ring.read_latest(num_samples)

    def __enter__(self) -> AudioCapture:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()
