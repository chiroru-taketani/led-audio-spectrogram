"""PySide6 desktop GUI with 64x32 LED preview, audio/FFT controls, and UDP output."""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .audio import AudioCapture, AudioDeviceInfo, list_input_devices
from .effects import COLORMAP_LABELS, EFFECT_REGISTRY, Effect, EffectContext
from .fft import SpectrumAnalyzer
from .media import MediaPoller, MediaTrack, is_media_control_available
from .patterns import PATTERN_NAMES, generate_test_pattern
from .transport import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MATRIX_HEIGHT,
    MATRIX_WIDTH,
    MAX_BRIGHTNESS,
    UdpFrameTransport,
    clamp_brightness,
)


class LedMatrixPreviewWidget(QWidget):
    """Scaled 64x32 RGB LED matrix preview widget with visible LED dot spacing."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._frame = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH, 3), dtype=np.uint8)
        self.setMinimumSize(640, 320)

    @property
    def current_frame(self) -> np.ndarray:
        return self._frame.copy()

    def set_frame(self, frame: np.ndarray) -> None:
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.shape != (MATRIX_HEIGHT, MATRIX_WIDTH, 3):
            raise ValueError(
                f"Expected preview frame shape ({MATRIX_HEIGHT}, {MATRIX_WIDTH}, 3), got {arr.shape}"
            )
        self._frame = arr.copy()
        self.update()

    def paintEvent(self, event: object) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # Dark matrix chassis background
        painter.fillRect(self.rect(), QColor(14, 14, 18))

        margin = 8.0
        avail_w = max(1.0, self.width() - 2.0 * margin)
        avail_h = max(1.0, self.height() - 2.0 * margin)
        pitch = min(avail_w / MATRIX_WIDTH, avail_h / MATRIX_HEIGHT)

        board_w = pitch * MATRIX_WIDTH
        board_h = pitch * MATRIX_HEIGHT
        origin_x = (self.width() - board_w) * 0.5
        origin_y = (self.height() - board_h) * 0.5

        painter.fillRect(
            QRectF(origin_x - 2.0, origin_y - 2.0, board_w + 4.0, board_h + 4.0),
            QColor(6, 6, 8),
        )

        gap = max(1.0, pitch * 0.16)
        led_size = max(1.0, pitch - gap)
        half_gap = gap * 0.5

        frame = self._frame
        off_color = QColor(22, 22, 26)

        for y in range(MATRIX_HEIGHT):
            py = origin_y + y * pitch + half_gap
            row = frame[y]
            for x in range(MATRIX_WIDTH):
                r = int(row[x, 0])
                g = int(row[x, 1])
                b = int(row[x, 2])
                if r == 0 and g == 0 and b == 0:
                    color = off_color
                else:
                    color = QColor(r, g, b)
                px = origin_x + x * pitch + half_gap
                painter.fillRect(QRectF(px, py, led_size, led_size), color)

        painter.end()


class MainWindow(QMainWindow):
    """Main application window controlling audio capture, FFT, effects, and UDP TX."""

    def __init__(
        self,
        *,
        audio_capture: AudioCapture | None = None,
        analyzer: SpectrumAnalyzer | None = None,
        transport: UdpFrameTransport | None = None,
        media_poller: MediaPoller | None = None,
        auto_start_timer: bool = True,
        fps: int = 30,
    ) -> None:
        super().__init__()
        self.setWindowTitle("LED Audio Spectrogram (64x32 RGB Matrix)")

        self._audio = audio_capture or AudioCapture(
            samplerate=44100.0,
            blocksize=1024,
            buffer_size=2048,
        )
        self._analyzer = analyzer or SpectrumAnalyzer(
            sample_rate=44100.0,
            fft_size=2048,
            num_bands=32,
        )
        self._transport = transport or UdpFrameTransport(
            host=DEFAULT_HOST,
            port=DEFAULT_PORT,
            async_resolve=True,
        )

        self._devices: list[AudioDeviceInfo] = []
        self._effect: Effect = EFFECT_REGISTRY.create("peak_bars")
        self._media_poller = media_poller or MediaPoller()
        self._last_media_display = ""
        self._start_time = time.monotonic()
        self._last_tick_time = self._start_time
        self._fps = max(10, min(60, int(fps)))

        self._build_ui()
        self._apply_dark_style()
        self.refresh_audio_devices()

        self._timer = QTimer(self)
        self._timer.setInterval(max(10, int(round(1000.0 / self._fps))))
        self._timer.timeout.connect(self.step_frame)
        if auto_start_timer:
            self._media_poller.start()
            self._timer.start()

    @property
    def preview_widget(self) -> LedMatrixPreviewWidget:
        return self._preview

    @property
    def brightness_slider(self) -> QSlider:
        return self._brightness_slider

    @property
    def brightness(self) -> int:
        return clamp_brightness(self._brightness_slider.value())

    @property
    def gain(self) -> float:
        return self._gain_slider.value() / 100.0

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(12)
        root_layout.setContentsMargins(14, 14, 14, 14)

        # 1. Real-time 64x32 LED Matrix Preview
        self._preview = LedMatrixPreviewWidget(self)
        root_layout.addWidget(self._preview, stretch=1)

        # 2. Control groups row
        controls_row = QHBoxLayout()
        controls_row.setSpacing(12)
        root_layout.addLayout(controls_row)

        # --- Audio Input Group ---
        audio_group = QGroupBox("Audio Input", self)
        audio_form = QFormLayout(audio_group)

        device_row = QHBoxLayout()
        self._device_combo = QComboBox(audio_group)
        self._device_combo.setMinimumWidth(200)
        self._refresh_devices_btn = QPushButton("Refresh", audio_group)
        self._refresh_devices_btn.clicked.connect(self.refresh_audio_devices)
        device_row.addWidget(self._device_combo, stretch=1)
        device_row.addWidget(self._refresh_devices_btn)
        audio_form.addRow("Device:", device_row)

        self._audio_toggle_btn = QPushButton("Start Audio", audio_group)
        self._audio_toggle_btn.setCheckable(True)
        self._audio_toggle_btn.clicked.connect(self._on_toggle_audio)
        audio_form.addRow("Capture:", self._audio_toggle_btn)

        self._audio_status_label = QLabel("Stopped", audio_group)
        self._audio_status_label.setWordWrap(True)
        audio_form.addRow("Status:", self._audio_status_label)

        self._media_status_label = QLabel("Not detected", audio_group)
        self._media_status_label.setWordWrap(True)
        if not is_media_control_available():
            self._media_status_label.setToolTip(
                "Tip: brew install media-control for YouTube Music and all macOS apps"
            )
        audio_form.addRow("Now Playing:", self._media_status_label)
        controls_row.addWidget(audio_group, stretch=1)

        # --- Visualizer / Effect Group ---
        viz_group = QGroupBox("Visualizer & Safety", self)
        viz_form = QFormLayout(viz_group)

        self._effect_combo = QComboBox(viz_group)
        for effect_id, display_name in EFFECT_REGISTRY.list_effects():
            self._effect_combo.addItem(display_name, effect_id)
        self._effect_combo.currentIndexChanged.connect(self._on_effect_changed)
        viz_form.addRow("Effect:", self._effect_combo)

        self._bands_combo = QComboBox(viz_group)
        self._bands_combo.addItem("32 Bands", 32)
        self._bands_combo.addItem("64 Bands", 64)
        self._bands_combo.currentIndexChanged.connect(self._on_bands_changed)
        viz_form.addRow("Bands:", self._bands_combo)

        self._colormap_combo = QComboBox(viz_group)
        self._populate_colormaps()
        viz_form.addRow("Colormap:", self._colormap_combo)

        gain_row = QHBoxLayout()
        self._gain_slider = QSlider(Qt.Orientation.Horizontal, viz_group)
        self._gain_slider.setRange(10, 300)
        self._gain_slider.setValue(100)
        self._gain_label = QLabel("1.00x", viz_group)
        self._gain_label.setMinimumWidth(48)
        self._gain_slider.valueChanged.connect(self._on_gain_changed)
        gain_row.addWidget(self._gain_slider, stretch=1)
        gain_row.addWidget(self._gain_label)
        viz_form.addRow("Gain:", gain_row)

        bright_row = QHBoxLayout()
        self._brightness_slider = QSlider(Qt.Orientation.Horizontal, viz_group)
        # Hard safety limit: 0..128 (max 50% of 255)
        self._brightness_slider.setRange(0, MAX_BRIGHTNESS)
        self._brightness_slider.setValue(64)
        self._brightness_label = QLabel(self._format_brightness(64), viz_group)
        self._brightness_label.setMinimumWidth(92)
        self._brightness_slider.valueChanged.connect(self._on_brightness_changed)
        bright_row.addWidget(self._brightness_slider, stretch=1)
        bright_row.addWidget(self._brightness_label)
        viz_form.addRow("Brightness:", bright_row)

        controls_row.addWidget(viz_group, stretch=1)

        # --- UDP Output & Test Pattern Group ---
        udp_group = QGroupBox("UDP Output / Hardware Test", self)
        udp_form = QFormLayout(udp_group)

        self._host_edit = QLineEdit(self._transport.host, udp_group)
        self._host_edit.setPlaceholderText("led-spec.local or 192.168.x.x")
        self._host_edit.editingFinished.connect(self._apply_udp_target)
        udp_form.addRow("Host / IP:", self._host_edit)

        self._port_spin = QSpinBox(udp_group)
        self._port_spin.setRange(1, 65535)
        self._port_spin.setValue(self._transport.port)
        self._port_spin.valueChanged.connect(self._apply_udp_target)
        udp_form.addRow("UDP Port:", self._port_spin)

        self._udp_enabled_chk = QCheckBox("Send UDP Frames", udp_group)
        self._udp_enabled_chk.toggled.connect(self._on_udp_toggled)
        udp_form.addRow("Transmit:", self._udp_enabled_chk)

        self._udp_status_label = QLabel("Idle (UDP OFF)", udp_group)
        self._udp_status_label.setWordWrap(True)
        udp_form.addRow("Connection:", self._udp_status_label)

        test_row = QHBoxLayout()
        self._test_pattern_chk = QCheckBox("Test Pattern", udp_group)
        self._pattern_combo = QComboBox(udp_group)
        for pattern_id, label in PATTERN_NAMES:
            self._pattern_combo.addItem(label, pattern_id)
        test_row.addWidget(self._test_pattern_chk)
        test_row.addWidget(self._pattern_combo, stretch=1)
        udp_form.addRow("Test Mode:", test_row)

        controls_row.addWidget(udp_group, stretch=1)

    def _apply_dark_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #181a20;
                color: #e6e8ee;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #2e3340;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: #93c5fd;
            }
            QComboBox, QLineEdit, QSpinBox {
                background-color: #232733;
                border: 1px solid #3a4052;
                border-radius: 4px;
                padding: 4px 6px;
                color: #f3f4f6;
            }
            QPushButton {
                background-color: #2b3245;
                border: 1px solid #3f4860;
                border-radius: 4px;
                padding: 5px 10px;
                color: #f3f4f6;
            }
            QPushButton:checked {
                background-color: #1d4ed8;
                border-color: #3b82f6;
            }
            QPushButton:hover {
                background-color: #364059;
            }
            """
        )

    @staticmethod
    def _format_brightness(value: int) -> str:
        clamped = clamp_brightness(value)
        pct = int(round((clamped / 255.0) * 100.0))
        return f"{clamped}/{MAX_BRIGHTNESS} ({pct}%)"

    def _populate_colormaps(self) -> None:
        current = self._colormap_combo.currentData()
        self._colormap_combo.clear()
        for cmap_id in self._effect.supported_colormaps:
            label = COLORMAP_LABELS.get(cmap_id, cmap_id)
            self._colormap_combo.addItem(label, cmap_id)
        if current is not None:
            idx = self._colormap_combo.findData(current)
            if idx >= 0:
                self._colormap_combo.setCurrentIndex(idx)

    def refresh_audio_devices(self) -> None:
        """Reload available audio input devices without crashing on errors."""
        prev_idx = self._device_combo.currentData()
        devices, err = list_input_devices()
        self._devices = devices
        self._device_combo.clear()

        if err is not None:
            self._device_combo.addItem("(Audio unavailable)", None)
            self._audio_status_label.setText(err)
            return

        if not devices:
            self._device_combo.addItem("(No input devices found)", None)
            self._audio_status_label.setText("No input devices detected")
            return

        for dev in devices:
            self._device_combo.addItem(dev.label, dev.index)

        if prev_idx is not None:
            found = self._device_combo.findData(prev_idx)
            if found >= 0:
                self._device_combo.setCurrentIndex(found)

        if not self._audio.is_running:
            self._audio_status_label.setText(f"Ready ({len(devices)} device(s))")

    def _on_toggle_audio(self, checked: bool) -> None:
        if checked:
            device_index = self._device_combo.currentData()
            ok, err = self._audio.start(device_index=device_index)
            if ok:
                self._analyzer.set_sample_rate(self._audio.samplerate)
                self._analyzer.reset()
                self._effect.reset()
                self._audio_toggle_btn.setText("Stop Audio")
                self._audio_status_label.setText(
                    f"Running @ {int(self._audio.samplerate)} Hz"
                )
            else:
                self._audio_toggle_btn.setChecked(False)
                self._audio_toggle_btn.setText("Start Audio")
                self._audio_status_label.setText(err or "Failed to start audio")
        else:
            self._audio.stop()
            self._audio_toggle_btn.setText("Start Audio")
            self._audio_status_label.setText("Stopped")

    def _on_effect_changed(self) -> None:
        effect_id = self._effect_combo.currentData()
        if isinstance(effect_id, str) and effect_id in EFFECT_REGISTRY:
            self._effect = EFFECT_REGISTRY.create(effect_id)
            self._populate_colormaps()

    def _on_bands_changed(self) -> None:
        bands = self._bands_combo.currentData()
        if isinstance(bands, int):
            self._analyzer.set_num_bands(bands)
            self._effect.reset()

    def _on_gain_changed(self, value: int) -> None:
        self._gain_label.setText(f"{value / 100.0:.2f}x")

    def _on_brightness_changed(self, value: int) -> None:
        safe_val = clamp_brightness(value)
        if safe_val != value:
            self._brightness_slider.setValue(safe_val)
        self._brightness_label.setText(self._format_brightness(safe_val))

    def _apply_udp_target(self) -> None:
        self._transport.set_target(self._host_edit.text(), self._port_spin.value())

    def _on_udp_toggled(self, checked: bool) -> None:
        self._apply_udp_target()
        if not checked:
            self._udp_status_label.setText("Idle (UDP OFF)")
        else:
            self._udp_status_label.setText(
                f"Connecting to {self._transport.host}:{self._transport.port}..."
            )

    def _update_media_label(self, track: MediaTrack) -> None:
        if track.has_info:
            if track.title and track.artist:
                text = f"{track.title} - {track.artist}"
            else:
                text = track.title or track.artist
        else:
            text = "Not detected"
        if text != self._last_media_display:
            self._last_media_display = text
            self._media_status_label.setText(text)

    def step_frame(self) -> np.ndarray:
        """Advance one animation/FFT frame, update preview, and optionally send UDP."""
        now = time.monotonic()
        dt = max(1e-3, min(0.2, now - self._last_tick_time))
        self._last_tick_time = now
        elapsed = now - self._start_time

        track = self._media_poller.get_track()
        self._update_media_label(track)

        if self._test_pattern_chk.isChecked():
            pattern_id = str(self._pattern_combo.currentData() or "color_bars")
            frame = generate_test_pattern(pattern_id, elapsed_sec=elapsed)
        else:
            if self._audio.is_running:
                samples = self._audio.read_latest(self._analyzer.fft_size)
                spectrum = self._analyzer.process(samples)
            else:
                samples = np.zeros(self._analyzer.fft_size, dtype=np.float32)
                spectrum = self._analyzer.process(samples)

            cmap_id = str(self._colormap_combo.currentData() or "neon")
            ctx = EffectContext(
                spectrum=spectrum,
                dt=dt,
                gain=self.gain,
                colormap=cmap_id,
                waveform=samples,
                timestamp=elapsed,
                media_title=track.title,
                media_artist=track.artist,
                media_playing=track.is_playing,
            )
            frame = self._effect.render(ctx)

        self._preview.set_frame(frame)

        if self._udp_enabled_chk.isChecked():
            ok = self._transport.send_frame(frame, brightness=self.brightness)
            status = self._transport.get_status()
            if ok:
                target_ip = status.resolved_ip or status.host
                self._udp_status_label.setText(
                    f"TX -> {target_ip}:{status.port} (frame #{status.last_frame_id})"
                )
            else:
                self._udp_status_label.setText(status.last_error or "TX error")

        return frame

    def closeEvent(self, event: object) -> None:
        self._timer.stop()
        self._media_poller.stop()
        self._audio.stop()
        self._transport.close()
        super().closeEvent(event)  # type: ignore[arg-type]
