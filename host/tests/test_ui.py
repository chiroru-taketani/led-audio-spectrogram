"""Offscreen PySide6 GUI and audio safety unit tests."""

from __future__ import annotations

import os
import struct
from pathlib import Path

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
from led_spectrogram.ui import MainWindow, SetupGuideDialog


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
            "beat_ripples",
            "synthwave_horizon",
            "beat_fireworks",
            "env_monitor",
        ):
            assert expected in effect_ids

        colormap_ids = [
            window._colormap_combo.itemData(i)  # noqa: SLF001
            for i in range(window._colormap_combo.count())  # noqa: SLF001
        ]
        for expected_cmap in (
            "neon",
            "fire",
            "cyan_magenta",
            "matrix",
            "aurora",
            "synthwave",
            "sunset_gold",
        ):
            assert expected_cmap in colormap_ids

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


def test_main_window_persists_and_restores_settings(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    del qapp
    cfg_path = tmp_path / "settings.json"

    w1 = MainWindow(settings_path=cfg_path, auto_start_timer=False, enable_tray=False)
    try:
        idx = w1._effect_combo.findData("mirror_bars")  # noqa: SLF001
        w1._effect_combo.setCurrentIndex(idx)  # noqa: SLF001
        w1.brightness_slider.setValue(96)
        w1._scroll_speed_slider.setValue(28)  # noqa: SLF001
        w1._auto_start_chk.setChecked(True)  # noqa: SLF001
        w1.save_current_settings()
    finally:
        w1.close()

    assert cfg_path.is_file()

    w2 = MainWindow(settings_path=cfg_path, auto_start_timer=False, enable_tray=False)
    try:
        assert w2._effect_combo.currentData() == "mirror_bars"  # noqa: SLF001
        assert w2.brightness == 96
        assert w2._scroll_speed_slider.value() == 28  # noqa: SLF001
        assert w2._auto_start_chk.isChecked() is True  # noqa: SLF001
    finally:
        w2.close()


def test_main_window_start_all_and_auto_show_now_playing(qapp: QApplication) -> None:
    del qapp
    current_track = MediaTrack(title="First Song", artist="Artist A", is_playing=True)
    poller = MediaPoller(fetcher=lambda: current_track)
    poller.poll_once()

    window = MainWindow(
        media_poller=poller,
        auto_start_timer=False,
        persist_settings=False,
        enable_tray=False,
    )
    try:
        # Start All enables UDP checkbox even if audio device is unavailable
        window._start_all_btn.setChecked(True)  # noqa: SLF001
        window._on_start_all_clicked(True)  # noqa: SLF001
        assert window._udp_enabled_chk.isChecked() is True  # noqa: SLF001
        assert window._start_all_btn.text() == "すべて停止"  # noqa: SLF001

        window._start_all_btn.setChecked(False)  # noqa: SLF001
        window._on_start_all_clicked(False)  # noqa: SLF001
        assert window._udp_enabled_chk.isChecked() is False  # noqa: SLF001
        assert window._start_all_btn.text() == "すべて開始"  # noqa: SLF001

        # Track change triggers temporary Now Playing overlay when enabled
        window._auto_show_np_chk.setChecked(True)  # noqa: SLF001
        window.step_frame()
        current_track = MediaTrack(title="Next Song", artist="Artist B", is_playing=True)
        poller.poll_once()
        overlay_frame = window.step_frame()
        assert int(np.max(overlay_frame)) > 0
        assert window._auto_np_until > 0.0  # noqa: SLF001
    finally:
        window.close()


def test_main_window_language_switch_reset_and_guide(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    del qapp
    cfg_path = tmp_path / "settings.json"
    window = MainWindow(settings_path=cfg_path, auto_start_timer=False, enable_tray=False)
    try:
        # Default UI is Japanese
        assert window._setup_guide_btn.text() == "設定ガイド"  # noqa: SLF001
        assert window._start_all_btn.text() == "すべて開始"  # noqa: SLF001

        # Switch to English
        en_idx = window._lang_combo.findData("en")  # noqa: SLF001
        assert en_idx >= 0
        window._lang_combo.setCurrentIndex(en_idx)  # noqa: SLF001
        assert window._setup_guide_btn.text() == "Setup Guide"  # noqa: SLF001
        assert window._start_all_btn.text() == "Start All"  # noqa: SLF001

        # Modify values then reset_to_defaults keeps language but resets values
        window.brightness_slider.setValue(120)
        window._np_duration_spin.setValue(15)  # noqa: SLF001
        window.reset_to_defaults()
        assert window.brightness == 64
        assert window._np_duration_spin.value() == 6  # noqa: SLF001
        assert window._setup_guide_btn.text() == "Setup Guide"  # noqa: SLF001

        # SetupGuideDialog renders localized guide HTML
        guide = SetupGuideDialog("ja", parent=window)
        assert "BlackHole 2ch" in guide._text.toPlainText()  # noqa: SLF001
        guide.close()
    finally:
        window.close()


def test_main_window_test_udp_connection(
    qapp: QApplication,
    udp_loopback: tuple[object, int],
) -> None:
    del qapp
    recv_sock, port = udp_loopback
    transport = UdpFrameTransport(host="127.0.0.1", port=port, async_resolve=False)
    window = MainWindow(
        transport=transport,
        auto_start_timer=False,
        persist_settings=False,
        enable_tray=False,
    )
    try:
        ok, msg = window.test_udp_connection()
        assert ok is True
        assert "127.0.0.1" in msg
        packets = [recv_sock.recvfrom(2048)[0] for _ in range(NUM_CHUNKS)]  # type: ignore[attr-defined]
        assert len(packets) == NUM_CHUNKS
    finally:
        window.close()


def test_main_window_displays_aht20_telemetry_and_feeds_env_monitor(
    qapp: QApplication,
    udp_loopback: tuple[object, int],
) -> None:
    from led_spectrogram.transport import pack_telemetry_packet

    del qapp
    recv_sock, port = udp_loopback
    transport = UdpFrameTransport(host="127.0.0.1", port=port, async_resolve=False)
    window = MainWindow(
        transport=transport,
        auto_start_timer=False,
        persist_settings=False,
        enable_tray=False,
    )
    try:
        idx = window._effect_combo.findData("env_monitor")  # noqa: SLF001
        assert idx >= 0
        window._effect_combo.setCurrentIndex(idx)  # noqa: SLF001
        assert "AHT20" in window._env_sensor_label.text()  # noqa: SLF001

        window._udp_enabled_chk.setChecked(True)  # noqa: SLF001
        window.step_frame()
        sender_addr = None
        for _ in range(NUM_CHUNKS):
            _, sender_addr = recv_sock.recvfrom(2048)  # type: ignore[attr-defined]
        assert sender_addr is not None

        pkt = pack_telemetry_packet(25.4, 49.0, valid=True, seq=1, uptime_ms=1000)
        recv_sock.sendto(pkt, sender_addr)  # type: ignore[attr-defined]

        frame = window.step_frame()
        assert frame.shape == (32, 64, 3)
        assert "25.4" in window._env_sensor_label.text()  # noqa: SLF001
        assert "49" in window._env_sensor_label.text()  # noqa: SLF001
    finally:
        window.close()


def test_main_window_auto_switches_to_env_monitor_on_silence(qapp: QApplication) -> None:
    del qapp

    class _FakeAudioCapture:
        def __init__(self) -> None:
            self.is_running = True
            self.samples = np.zeros(2048, dtype=np.float32)

        def read_latest(self, num_samples: int) -> np.ndarray:
            return self.samples[:num_samples]

        def stop(self) -> None:
            self.is_running = False

    fake_audio = _FakeAudioCapture()
    window = MainWindow(
        audio_capture=fake_audio,  # type: ignore[arg-type]
        auto_start_timer=False,
        persist_settings=False,
        enable_tray=False,
    )
    try:
        peak_idx = window._effect_combo.findData("peak_bars")  # noqa: SLF001
        assert peak_idx >= 0
        window._effect_combo.setCurrentIndex(peak_idx)  # noqa: SLF001
        window._idle_env_delay_sec = 0.05  # noqa: SLF001

        # 1. With audio signal -> active effect is peak_bars (not auto Env Monitor)
        t = np.linspace(0.0, 20.0 * np.pi, 2048, dtype=np.float32)
        fake_audio.samples = (0.5 * np.sin(t)).astype(np.float32)
        frame_music = window.step_frame()
        assert window.is_auto_env_active is False
        assert int(np.max(frame_music)) > 0

        # 2. Switch to silence; let analyzer smoothing settle, then after idle delay -> Env Monitor
        fake_audio.samples = np.zeros(2048, dtype=np.float32)
        for _ in range(30):
            window.step_frame()
        window._last_audio_active_time -= 1.0  # noqa: SLF001
        for _ in range(8):
            window._last_tick_time -= 0.1  # noqa: SLF001
            frame_idle = window.step_frame()
        assert window.is_auto_env_active is True
        assert window.is_transitioning is False
        assert window._effect_combo.currentData() == "peak_bars"  # noqa: SLF001
        assert int(np.max(frame_idle[2:13, :, :])) > 0  # Env Monitor clock lit

        # 3. Single spike (< 3 frames) must NOT wake from Env Monitor,
        #    while 3 consecutive active frames return to peak_bars
        t = np.linspace(0.0, 20.0 * np.pi, 2048, dtype=np.float32)
        fake_audio.samples = (0.5 * np.sin(t)).astype(np.float32)
        window.step_frame()
        assert window.is_auto_env_active is True
        fake_audio.samples = np.zeros(2048, dtype=np.float32)
        window.step_frame()
        assert window.is_auto_env_active is True

        fake_audio.samples = (0.5 * np.sin(t)).astype(np.float32)
        for _ in range(3):
            window.step_frame()
        assert window.is_auto_env_active is False

        # 4. Disabling the checkbox suppresses auto-switch even on silence
        window._auto_env_chk.setChecked(False)  # noqa: SLF001
        fake_audio.samples = np.zeros(2048, dtype=np.float32)
        for _ in range(30):
            window.step_frame()
        window._last_audio_active_time -= 1.0  # noqa: SLF001
        window.step_frame()
        assert window.is_auto_env_active is False
    finally:
        window.close()


def test_main_window_fade_transition_on_manual_and_silence_switch(
    qapp: QApplication,
) -> None:
    del qapp

    class _FakeAudioCapture:
        def __init__(self) -> None:
            self.is_running = True
            self.samples = np.zeros(2048, dtype=np.float32)

        def read_latest(self, num_samples: int) -> np.ndarray:
            return self.samples[:num_samples]

        def stop(self) -> None:
            self.is_running = False

    fake_audio = _FakeAudioCapture()
    window = MainWindow(
        audio_capture=fake_audio,  # type: ignore[arg-type]
        auto_start_timer=False,
        persist_settings=False,
        enable_tray=False,
        transition_fade_sec=0.20,
    )
    try:
        t = np.linspace(0.0, 20.0 * np.pi, 2048, dtype=np.float32)
        fake_audio.samples = (0.5 * np.sin(t)).astype(np.float32)

        # Manual switch: peak_bars -> env_monitor
        peak_idx = window._effect_combo.findData("peak_bars")  # noqa: SLF001
        env_idx = window._effect_combo.findData("env_monitor")  # noqa: SLF001
        window._effect_combo.setCurrentIndex(peak_idx)  # noqa: SLF001
        first_frame = window.step_frame()
        assert int(np.max(first_frame)) > 0
        assert window.is_transitioning is False

        window._effect_combo.setCurrentIndex(env_idx)  # noqa: SLF001
        saw_fade_out = False
        saw_black_dip = False
        saw_fade_in = False
        for _ in range(10):
            window._last_tick_time -= 0.05  # noqa: SLF001
            f = window.step_frame()
            phase = window.effect_transition.phase
            if phase == "fade_out":
                saw_fade_out = True
            elif phase == "fade_in" and int(np.max(f)) == 0:
                saw_black_dip = True
            elif phase == "fade_in" and int(np.max(f)) > 0:
                saw_fade_in = True
        assert saw_fade_out and saw_black_dip and saw_fade_in
        assert window.is_transitioning is False
        assert window.effect_transition.active_effect_id == "env_monitor"

        # Silence auto-switch: synthwave_horizon -> env_monitor
        synth_idx = window._effect_combo.findData("synthwave_horizon")  # noqa: SLF001
        window._effect_combo.setCurrentIndex(synth_idx)  # noqa: SLF001
        for _ in range(10):
            window._last_tick_time -= 0.05  # noqa: SLF001
            window.step_frame()
        assert window.is_transitioning is False
        assert window.effect_transition.active_effect_id == "synthwave_horizon"

        window._idle_env_delay_sec = 0.05  # noqa: SLF001
        fake_audio.samples = np.zeros(2048, dtype=np.float32)
        for _ in range(30):
            window.step_frame()
        window._last_audio_active_time -= 1.0  # noqa: SLF001

        phases: list[str] = []
        frames: list[np.ndarray] = []
        for _ in range(10):
            window._last_tick_time -= 0.05  # noqa: SLF001
            frames.append(window.step_frame())
            phases.append(window.effect_transition.phase)
        assert "fade_out" in phases
        assert any(int(np.max(fr)) == 0 for fr in frames)
        assert window.is_auto_env_active is True
        assert window.is_transitioning is False
        assert window.effect_transition.active_effect_id == "env_monitor"
    finally:
        window.close()


def test_main_window_ignores_transient_empty_media_poll(qapp: QApplication) -> None:
    del qapp
    current_track = MediaTrack(title="Same Song", artist="Same Artist", is_playing=True)
    poller = MediaPoller(fetcher=lambda: current_track)
    poller.poll_once()

    window = MainWindow(
        media_poller=poller,
        auto_start_timer=False,
        persist_settings=False,
        enable_tray=False,
    )
    try:
        window._auto_show_np_chk.setChecked(True)  # noqa: SLF001
        window.step_frame()
        first_until = window._auto_np_until  # noqa: SLF001
        assert first_until > 0.0

        # Expire the initial Now Playing overlay
        window._auto_np_until = 0.0  # noqa: SLF001

        # Transient empty poll (e.g. osascript timeout) followed by same track
        current_track = MediaTrack()
        poller.poll_once()
        window.step_frame()

        current_track = MediaTrack(title="Same Song", artist="Same Artist", is_playing=True)
        poller.poll_once()
        window.step_frame()

        # Must NOT re-trigger Now Playing overlay for the exact same track
        assert window._auto_np_until == 0.0  # noqa: SLF001
    finally:
        window.close()
