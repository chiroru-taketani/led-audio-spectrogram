"""PySide6 desktop GUI with 64x32 LED preview, audio/FFT controls, and UDP output."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QSlider,
    QSpinBox,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from .audio import AudioCapture, AudioDeviceInfo, list_input_devices
from .effects import (
    COLORMAP_LABELS,
    EFFECT_REGISTRY,
    Effect,
    EffectContext,
    NowPlayingEffect,
)
from .fft import SpectrumAnalyzer
from .media import MediaPoller, MediaTrack, is_media_control_available
from .patterns import PATTERN_NAMES, generate_test_pattern
from .settings import AppSettings, load_settings, save_settings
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
        settings_path: Path | None = None,
        persist_settings: bool | None = None,
        enable_tray: bool | None = None,
        auto_start_timer: bool = True,
        fps: int = 30,
    ) -> None:
        super().__init__()
        self.setWindowTitle("LED Audio Spectrogram (64x32 RGB Matrix)")

        self._settings_path = settings_path
        self._persist_settings = (
            persist_settings
            if persist_settings is not None
            else (settings_path is not None or auto_start_timer)
        )
        self._enable_tray = enable_tray if enable_tray is not None else auto_start_timer
        self._settings = (
            load_settings(settings_path) if self._persist_settings else AppSettings()
        )
        self._transport_injected = transport is not None
        self._applying_settings = False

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
            host=self._settings.udp_host if self._persist_settings else DEFAULT_HOST,
            port=self._settings.udp_port if self._persist_settings else DEFAULT_PORT,
            async_resolve=True,
        )

        self._devices: list[AudioDeviceInfo] = []
        self._effect: Effect = EFFECT_REGISTRY.create("peak_bars")
        self._overlay_np_effect = NowPlayingEffect(initial_pause=0.8)
        self._media_poller = media_poller or MediaPoller()
        self._last_media_display = ""
        self._last_seen_track_key: tuple[str, str] | None = None
        self._auto_np_until = 0.0
        self._start_time = time.monotonic()
        self._last_tick_time = self._start_time
        self._fps = max(10, min(60, int(fps)))
        self._force_quit = False
        self._tray_icon: QSystemTrayIcon | None = None
        self._tray_effect_actions: dict[str, QAction] = {}
        self._tray_cmap_actions: dict[str, QAction] = {}
        self._tray_start_action: QAction | None = None

        self.setWindowIcon(self._load_app_icon())
        self._build_ui()
        self._apply_dark_style()
        self._apply_settings()
        self.refresh_audio_devices()
        self._setup_tray_icon()

        self._timer = QTimer(self)
        self._timer.setInterval(max(10, int(round(1000.0 / self._fps))))
        self._timer.timeout.connect(self.step_frame)
        if auto_start_timer:
            self._media_poller.start()
            self._timer.start()
            if self._settings.auto_start and self._devices:
                self._on_start_all_clicked(True)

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

        # 1.5 Quick Action Bar
        quick_bar = QHBoxLayout()
        quick_bar.setSpacing(12)
        self._start_all_btn = QPushButton("Start All", self)
        self._start_all_btn.setCheckable(True)
        self._start_all_btn.clicked.connect(self._on_start_all_clicked)
        quick_bar.addWidget(self._start_all_btn)

        self._auto_start_chk = QCheckBox("Auto-start", self)
        self._auto_start_chk.toggled.connect(self._on_setting_widget_changed)
        quick_bar.addWidget(self._auto_start_chk)

        self._auto_show_np_chk = QCheckBox("Auto-show Track", self)
        self._auto_show_np_chk.setChecked(True)
        self._auto_show_np_chk.toggled.connect(self._on_setting_widget_changed)
        quick_bar.addWidget(self._auto_show_np_chk)

        self._tray_chk = QCheckBox("Menu Bar Resident", self)
        self._tray_chk.setChecked(True)
        self._tray_chk.toggled.connect(self._on_setting_widget_changed)
        quick_bar.addWidget(self._tray_chk)
        quick_bar.addStretch(1)
        root_layout.addLayout(quick_bar)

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
        self._device_combo.currentIndexChanged.connect(self._on_setting_widget_changed)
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
        self._colormap_combo.currentIndexChanged.connect(self._on_colormap_changed)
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

        scroll_row = QHBoxLayout()
        self._scroll_speed_slider = QSlider(Qt.Orientation.Horizontal, viz_group)
        self._scroll_speed_slider.setRange(8, 40)
        self._scroll_speed_slider.setValue(18)
        self._scroll_speed_label = QLabel("18 px/s", viz_group)
        self._scroll_speed_label.setMinimumWidth(60)
        self._scroll_speed_slider.valueChanged.connect(self._on_scroll_speed_changed)
        scroll_row.addWidget(self._scroll_speed_slider, stretch=1)
        scroll_row.addWidget(self._scroll_speed_label)
        viz_form.addRow("Scroll Speed:", scroll_row)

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
        elif self._persist_settings and self._settings.device_name:
            for i, dev in enumerate(devices):
                if dev.name == self._settings.device_name:
                    self._device_combo.setCurrentIndex(i)
                    break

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
        self._sync_start_all_button()
        self.save_current_settings()

    def _on_effect_changed(self) -> None:
        effect_id = self._effect_combo.currentData()
        if isinstance(effect_id, str) and effect_id in EFFECT_REGISTRY:
            self._effect = EFFECT_REGISTRY.create(effect_id)
            self._populate_colormaps()
            self._sync_tray_checks()
            self.save_current_settings()

    def _on_bands_changed(self) -> None:
        bands = self._bands_combo.currentData()
        if isinstance(bands, int):
            self._analyzer.set_num_bands(bands)
            self._effect.reset()
            self.save_current_settings()

    def _on_gain_changed(self, value: int) -> None:
        self._gain_label.setText(f"{value / 100.0:.2f}x")
        self.save_current_settings()

    def _on_brightness_changed(self, value: int) -> None:
        safe_val = clamp_brightness(value)
        if safe_val != value:
            self._brightness_slider.setValue(safe_val)
        self._brightness_label.setText(self._format_brightness(safe_val))
        self.save_current_settings()

    def _on_scroll_speed_changed(self, value: int) -> None:
        self._scroll_speed_label.setText(f"{value} px/s")
        self.save_current_settings()

    def _on_setting_widget_changed(self) -> None:
        self.save_current_settings()

    def _on_colormap_changed(self) -> None:
        self._sync_tray_checks()
        self.save_current_settings()

    def _apply_udp_target(self) -> None:
        self._transport.set_target(self._host_edit.text(), self._port_spin.value())
        self.save_current_settings()

    def _on_udp_toggled(self, checked: bool) -> None:
        self._apply_udp_target()
        if not checked:
            self._udp_status_label.setText("Idle (UDP OFF)")
        else:
            self._udp_status_label.setText(
                f"Connecting to {self._transport.host}:{self._transport.port}..."
            )
        self._sync_start_all_button()
        self.save_current_settings()

    def _on_start_all_clicked(self, checked: bool) -> None:
        if checked:
            if not self._audio.is_running:
                self._audio_toggle_btn.setChecked(True)
                self._on_toggle_audio(True)
            if not self._udp_enabled_chk.isChecked():
                self._udp_enabled_chk.setChecked(True)
        else:
            if self._audio.is_running or self._audio_toggle_btn.isChecked():
                self._audio_toggle_btn.setChecked(False)
                self._on_toggle_audio(False)
            if self._udp_enabled_chk.isChecked():
                self._udp_enabled_chk.setChecked(False)
        self._sync_start_all_button()

    def _sync_start_all_button(self) -> None:
        active = self._audio.is_running or self._udp_enabled_chk.isChecked()
        self._start_all_btn.blockSignals(True)
        self._start_all_btn.setChecked(active)
        self._start_all_btn.setText("Stop All" if active else "Start All")
        self._start_all_btn.blockSignals(False)
        if self._tray_start_action is not None:
            self._tray_start_action.setText("Stop All" if active else "Start All")

    def _selected_device_name(self) -> str:
        idx = self._device_combo.currentIndex()
        if 0 <= idx < len(self._devices):
            return self._devices[idx].name
        return self._settings.device_name

    def _apply_settings(self) -> None:
        if not self._persist_settings:
            return
        self._applying_settings = True
        try:
            s = self._settings
            eff_idx = self._effect_combo.findData(s.effect_id)
            if eff_idx >= 0:
                self._effect_combo.setCurrentIndex(eff_idx)
            band_idx = self._bands_combo.findData(s.num_bands)
            if band_idx >= 0:
                self._bands_combo.setCurrentIndex(band_idx)
            cmap_idx = self._colormap_combo.findData(s.colormap)
            if cmap_idx >= 0:
                self._colormap_combo.setCurrentIndex(cmap_idx)

            self._gain_slider.setValue(s.gain_percent)
            self._brightness_slider.setValue(clamp_brightness(s.brightness))
            self._scroll_speed_slider.setValue(int(round(s.now_playing_scroll_speed)))

            if not self._transport_injected:
                self._host_edit.setText(s.udp_host)
                self._port_spin.setValue(s.udp_port)
                self._transport.set_target(s.udp_host, s.udp_port)

            self._auto_start_chk.setChecked(s.auto_start)
            self._auto_show_np_chk.setChecked(s.auto_show_now_playing)
            self._tray_chk.setChecked(s.minimize_to_tray)
            if s.udp_enabled:
                self._udp_enabled_chk.setChecked(True)
        finally:
            self._applying_settings = False
        self._sync_start_all_button()

    def save_current_settings(self) -> None:
        if not self._persist_settings or self._applying_settings:
            return
        self._settings = AppSettings(
            device_name=self._selected_device_name(),
            effect_id=str(self._effect_combo.currentData() or "peak_bars"),
            num_bands=int(self._bands_combo.currentData() or 32),
            colormap=str(self._colormap_combo.currentData() or "neon"),
            gain_percent=int(self._gain_slider.value()),
            brightness=clamp_brightness(int(self._brightness_slider.value())),
            udp_host=self._host_edit.text().strip() or DEFAULT_HOST,
            udp_port=int(self._port_spin.value()),
            udp_enabled=bool(self._udp_enabled_chk.isChecked()),
            auto_start=bool(self._auto_start_chk.isChecked()),
            minimize_to_tray=bool(self._tray_chk.isChecked()),
            auto_show_now_playing=bool(self._auto_show_np_chk.isChecked()),
            now_playing_duration_sec=self._settings.now_playing_duration_sec,
            now_playing_scroll_speed=float(self._scroll_speed_slider.value()),
        ).clamped()
        save_settings(self._settings, self._settings_path)

    @staticmethod
    def _load_app_icon() -> QIcon:
        icon_path = Path(__file__).resolve().parent / "assets" / "app_icon.png"
        if icon_path.is_file():
            icon = QIcon(str(icon_path))
            if not icon.isNull():
                return icon
        return MainWindow._create_tray_icon()

    @staticmethod
    def _create_tray_icon() -> QIcon:
        pixmap = QPixmap(32, 32)
        pixmap.fill(QColor(15, 17, 23))
        painter = QPainter(pixmap)
        bars = [
            (4, 18, QColor(0, 210, 255)),
            (10, 24, QColor(30, 255, 110)),
            (16, 14, QColor(255, 220, 0)),
            (22, 20, QColor(255, 30, 90)),
        ]
        for x, height, color in bars:
            painter.fillRect(x, 28 - height, 4, height, color)
        painter.end()
        return QIcon(pixmap)

    def _setup_tray_icon(self) -> None:
        if not self._enable_tray or not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray = QSystemTrayIcon(self._load_app_icon(), self)
        tray.setToolTip("LED Audio Spectrogram")
        menu = QMenu(self)

        toggle_win_act = menu.addAction("Show / Hide Window")
        toggle_win_act.triggered.connect(self._toggle_window_visibility)

        start_act = menu.addAction("Start All")
        start_act.triggered.connect(
            lambda: self._on_start_all_clicked(not self._start_all_btn.isChecked())
        )
        self._tray_start_action = start_act

        effect_menu = menu.addMenu("Effect")
        for effect_id, display_name in EFFECT_REGISTRY.list_effects():
            act = effect_menu.addAction(display_name)
            act.setCheckable(True)
            act.triggered.connect(
                lambda _checked=False, eid=effect_id: self._select_effect_by_id(eid)
            )
            self._tray_effect_actions[effect_id] = act

        cmap_menu = menu.addMenu("Colormap")
        for cmap_id, label in COLORMAP_LABELS.items():
            act = cmap_menu.addAction(label)
            act.setCheckable(True)
            act.triggered.connect(
                lambda _checked=False, cid=cmap_id: self._select_colormap_by_id(cid)
            )
            self._tray_cmap_actions[cmap_id] = act

        menu.addSeparator()
        quit_act = menu.addAction("Quit")
        quit_act.triggered.connect(self._quit_from_tray)

        tray.setContextMenu(menu)
        tray.show()
        self._tray_icon = tray
        self._sync_tray_checks()

    def _sync_tray_checks(self) -> None:
        current_eid = str(self._effect_combo.currentData() or "")
        for eid, act in self._tray_effect_actions.items():
            act.setChecked(eid == current_eid)
        current_cid = str(self._colormap_combo.currentData() or "")
        for cid, act in self._tray_cmap_actions.items():
            act.setChecked(cid == current_cid)

    def _select_effect_by_id(self, effect_id: str) -> None:
        idx = self._effect_combo.findData(effect_id)
        if idx >= 0:
            self._effect_combo.setCurrentIndex(idx)

    def _select_colormap_by_id(self, cmap_id: str) -> None:
        idx = self._colormap_combo.findData(cmap_id)
        if idx >= 0:
            self._colormap_combo.setCurrentIndex(idx)
        self._sync_tray_checks()

    def _toggle_window_visibility(self) -> None:
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.raise_()
            self.activateWindow()

    def _quit_from_tray(self) -> None:
        self._force_quit = True
        self.close()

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
        track_key = (track.title.strip(), track.artist.strip())
        if track_key != self._last_seen_track_key:
            self._last_seen_track_key = track_key
            if (
                track.has_info
                and self._auto_show_np_chk.isChecked()
                and self._effect.effect_id != "now_playing"
            ):
                self._auto_np_until = now + self._settings.now_playing_duration_sec
                self._overlay_np_effect.reset()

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
                scroll_speed=float(self._scroll_speed_slider.value()),
            )
            active_effect = (
                self._overlay_np_effect
                if (now < self._auto_np_until and self._effect.effect_id != "now_playing")
                else self._effect
            )
            frame = active_effect.render(ctx)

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
        self.save_current_settings()
        if (
            not self._force_quit
            and self._tray_chk.isChecked()
            and self._tray_icon is not None
            and self._tray_icon.isVisible()
        ):
            event.ignore()  # type: ignore[attr-defined]
            self.hide()
            return

        self._timer.stop()
        self._media_poller.stop()
        self._audio.stop()
        self._transport.close()
        if self._tray_icon is not None:
            self._tray_icon.hide()
        super().closeEvent(event)  # type: ignore[arg-type]
