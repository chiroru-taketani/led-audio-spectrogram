"""Offscreen PySide6 GUI and audio safety unit tests."""

from __future__ import annotations

import os
import struct

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from led_spectrogram.audio import AudioCapture, AudioRingBuffer
from led_spectrogram.media import MediaPoller, MediaTrack
from led_spectrogram.transport import (
    HEADER_FORMAT,
    HEADER_SIZE,
    MAGIC,
    MAX_BRIGHTNESS,
    NUM_CHUNKS,
    PACKET_SIZE,
    UdpFrameTransport,
)
from led_spectrogram.ui import MainWindow


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_main_window_creation_preview_and_brightness_limit(qapp: QApplication) -> None:
    del qapp
    window = MainWindow(auto_start_timer=False)
    try:
        # Safety requirement: brightness slider hard maximum must be 128 (50%)
        assert window.brightness_slider.minimum() == 0
        assert window.brightness_slider.maximum() == MAX_BRIGHTNESS
        assert MAX_BRIGHTNESS == 128

        # Setting a value beyond 128 must clamp to 128
        window.brightness_slider.setValue(255)
        assert window.brightness_slider.value() == 128
        assert window.brightness == 128

        # Preview update in normal effect mode
        frame = window.step_frame()
        assert frame.shape == (32, 64, 3)
        assert frame.dtype == np.uint8
        assert np.array_equal(window.preview_widget.current_frame, frame)

        # Preview update in test pattern mode
        window._test_pattern_chk.setChecked(True)  # noqa: SLF001
        pattern_frame = window.step_frame()
        assert pattern_frame.shape == (32, 64, 3)
        assert pattern_frame.dtype == np.uint8
        assert int(np.max(pattern_frame)) > 0
        assert np.array_equal(window.preview_widget.current_frame, pattern_frame)

        # Trigger offscreen paint to ensure paintEvent executes cleanly
        pixmap = window.preview_widget.grab()
        assert pixmap.width() > 0
        assert pixmap.height() > 0
    finally:
        window.close()


def test_main_window_udp_loopback_transmission(
    qapp: QApplication,
    udp_loopback: tuple[object, int],
) -> None:
    del qapp
    recv_sock, port = udp_loopback

    transport = UdpFrameTransport(host="127.0.0.1", port=port, async_resolve=False)
    window = MainWindow(transport=transport, auto_start_timer=False)
    try:
        # UI fields should initialize directly from the injected transport
        assert window._host_edit.text() == "127.0.0.1"  # noqa: SLF001
        assert window._port_spin.value() == port  # noqa: SLF001

        window.brightness_slider.setValue(128)
        window._test_pattern_chk.setChecked(True)  # noqa: SLF001
        window._udp_enabled_chk.setChecked(True)  # noqa: SLF001

        # Mid-edit typing must not clobber transport.host during step_frame()
        window._host_edit.setText("192.168.")  # noqa: SLF001
        window.step_frame()
        assert transport.host == "127.0.0.1"

        packets = [
            recv_sock.recvfrom(2048)[0]  # type: ignore[attr-defined]
            for _ in range(NUM_CHUNKS)
        ]
        assert len(packets) == NUM_CHUNKS
        for pkt in packets:
            assert len(pkt) == PACKET_SIZE
            magic, _, _, _, brightness, _ = struct.unpack(
                HEADER_FORMAT, pkt[:HEADER_SIZE]
            )
            assert magic == MAGIC
            assert brightness == 128

        # Committing edit updates target
        window._host_edit.setText("127.0.0.1")  # noqa: SLF001
        window._host_edit.editingFinished.emit()  # noqa: SLF001
        assert transport.host == "127.0.0.1"
    finally:
        window.close()


def test_audio_ring_buffer_and_safe_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    ring = AudioRingBuffer(capacity=8)
    ring.write(np.array([1, 2, 3, 4, 5], dtype=np.float32))
    assert np.array_equal(ring.read_latest(5), np.array([1, 2, 3, 4, 5], dtype=np.float32))
    ring.write(np.array([6, 7, 8, 9, 10], dtype=np.float32))
    assert np.array_equal(
        ring.read_latest(8), np.array([3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
    )

    # Simulate missing/failing PortAudio backend
    import led_spectrogram.audio as audio_mod

    monkeypatch.setattr(audio_mod, "sd", None)
    errors: list[str] = []
    cap = AudioCapture(on_error=errors.append)
    ok, err = cap.start(device_index=0)
    assert ok is False
    assert err is not None
    assert len(errors) == 1
    assert cap.is_running is False


def test_main_window_switches_all_registered_effects(qapp: QApplication) -> None:
    del qapp
    window = MainWindow(auto_start_timer=False)
    try:
        effect_ids = [
            window._effect_combo.itemData(i)  # noqa: SLF001
            for i in range(window._effect_combo.count())  # noqa: SLF001
        ]
        for expected in (
            "peak_bars",
            "waterfall",
            "mirror_bars",
            "oscilloscope",
            "now_playing",
        ):
            assert expected in effect_ids

        for idx in range(window._effect_combo.count()):  # noqa: SLF001
            window._effect_combo.setCurrentIndex(idx)  # noqa: SLF001
            frame = window.step_frame()
            assert frame.shape == (32, 64, 3)
            assert frame.dtype == np.uint8
    finally:
        window.close()


def test_main_window_displays_now_playing_from_poller(qapp: QApplication) -> None:
    del qapp
    poller = MediaPoller(
        fetcher=lambda: MediaTrack(
            title="夜に駆ける",
            artist="YOASOBI",
            is_playing=True,
            source="mock",
        )
    )
    poller.poll_once()

    window = MainWindow(media_poller=poller, auto_start_timer=False)
    try:
        idx = window._effect_combo.findData("now_playing")  # noqa: SLF001
        assert idx >= 0
        window._effect_combo.setCurrentIndex(idx)  # noqa: SLF001

        frame = window.step_frame()
        assert frame.shape == (32, 64, 3)
        assert frame.dtype == np.uint8
        assert int(np.max(frame)) > 0
        assert window._media_status_label.text() == "夜に駆ける - YOASOBI"  # noqa: SLF001
    finally:
        window.close()
