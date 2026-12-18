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
    QDialog,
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
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .audio import AudioCapture, AudioDeviceInfo, list_input_devices
from .effects import (
    COLORMAP_LABELS,
    EFFECT_REGISTRY,
    Effect,
    EffectContext,
    EffectTransition,
    EnvMonitorEffect,
    NowPlayingEffect,
)
from .fft import SpectrumAnalyzer
from .i18n import (
    LANGUAGE_LABELS,
    SUPPORTED_LANGUAGES,
    normalize_language,
    tr,
)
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


class SetupGuideDialog(QDialog):
    """In-app setup guide covering ESP32 Wi-Fi, BlackHole 2ch, and media-control."""

    def __init__(self, language: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr(language, "guide_title"))
        self.resize(620, 520)

        layout = QVBoxLayout(self)
        self._text = QTextEdit(self)
        self._text.setReadOnly(True)
        self._text.setHtml(tr(language, "guide_body"))
        layout.addWidget(self._text, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton(tr(language, "guide_close"), self)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)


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
        transition_fade_sec: float = 0.25,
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
        self._language = normalize_language(self._settings.language)
        self._transport_injected = transport is not None
        self._applying_settings = False
        self._form_labels: dict[str, QLabel] = {}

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
        self._overlay_env_effect = EnvMonitorEffect()
        self._transition = EffectTransition(
            fade_out_sec=transition_fade_sec,
            fade_in_sec=transition_fade_sec,
        )
        self._media_poller = media_poller or MediaPoller()
        self._last_media_display = ""
        self._last_seen_track_key: tuple[str, str] | None = None
        self._auto_np_until = 0.0
        self._start_time = time.monotonic()
        self._last_tick_time = self._start_time
        self._idle_env_delay_sec: float = float(self._settings.idle_env_delay_sec)
        self._last_audio_active_time: float = (
            self._start_time - self._idle_env_delay_sec
        )
        self._showing_idle_env: bool = False
        self._audio_wake_frames: int = 0
        self._audio_wake_required_frames: int = 3
        self._fps = max(10, min(60, int(fps)))
        self._force_quit = False
        self._tray_icon: QSystemTrayIcon | None = None
        self._tray_effect_actions: dict[str, QAction] = {}
        self._tray_cmap_actions: dict[str, QAction] = {}
        self._tray_start_action: QAction | None = None
        self._tray_toggle_win_act: QAction | None = None
        self._tray_effect_menu: QMenu | None = None
        self._tray_cmap_menu: QMenu | None = None
        self._tray_quit_act: QAction | None = None

        self.setWindowIcon(self._load_app_icon())
        self._build_ui()
        self._apply_dark_style()
        self._apply_settings()
        self.refresh_audio_devices()
        self._setup_tray_icon()
        self.retranslate_ui()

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

    @property
    def is_auto_env_active(self) -> bool:
        return self._showing_idle_env

    @property
    def effect_transition(self) -> EffectTransition:
        return self._transition

    @property
    def is_transitioning(self) -> bool:
        return self._transition.is_transitioning

    def _add_form_row(
        self,
        form: QFormLayout,
        label_key: str,
        field: QWidget | QHBoxLayout,
    ) -> None:
        lbl = QLabel(tr(self._language, label_key), form.parentWidget())
        self._form_labels[label_key] = lbl
        form.addRow(lbl, field)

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
        quick_bar.setSpacing(10)
        self._start_all_btn = QPushButton(self)
        self._start_all_btn.setCheckable(True)
        self._start_all_btn.clicked.connect(self._on_start_all_clicked)
        quick_bar.addWidget(self._start_all_btn)

        self._auto_start_chk = QCheckBox(self)
        self._auto_start_chk.toggled.connect(self._on_setting_widget_changed)
        quick_bar.addWidget(self._auto_start_chk)

        self._auto_show_np_chk = QCheckBox(self)
        self._auto_show_np_chk.setChecked(True)
        self._auto_show_np_chk.toggled.connect(self._on_setting_widget_changed)
        quick_bar.addWidget(self._auto_show_np_chk)

        self._auto_env_chk = QCheckBox(self)
        self._auto_env_chk.setChecked(True)
        self._auto_env_chk.toggled.connect(self._on_setting_widget_changed)
        quick_bar.addWidget(self._auto_env_chk)

        self._tray_chk = QCheckBox(self)
        self._tray_chk.setChecked(True)
        self._tray_chk.toggled.connect(self._on_setting_widget_changed)
        quick_bar.addWidget(self._tray_chk)
        quick_bar.addStretch(1)

        self._setup_guide_btn = QPushButton(self)
        self._setup_guide_btn.clicked.connect(self.open_setup_guide)
        quick_bar.addWidget(self._setup_guide_btn)

        self._reset_btn = QPushButton(self)
        self._reset_btn.clicked.connect(self.reset_to_defaults)
        quick_bar.addWidget(self._reset_btn)

        self._lang_combo = QComboBox(self)
        for lang_code in SUPPORTED_LANGUAGES:
            self._lang_combo.addItem(LANGUAGE_LABELS[lang_code], lang_code)
        lang_idx = self._lang_combo.findData(self._language)
        if lang_idx >= 0:
            self._lang_combo.setCurrentIndex(lang_idx)
        self._lang_combo.currentIndexChanged.connect(self._on_language_changed)
        quick_bar.addWidget(self._lang_combo)

        root_layout.addLayout(quick_bar)

        # 2. Control groups row
        controls_row = QHBoxLayout()
        controls_row.setSpacing(12)
        root_layout.addLayout(controls_row)

        # --- Audio Input Group ---
        self._audio_group = QGroupBox(self)
        audio_form = QFormLayout(self._audio_group)

        device_row = QHBoxLayout()
        self._device_combo = QComboBox(self._audio_group)
        self._device_combo.setMinimumWidth(190)
        self._device_combo.currentIndexChanged.connect(self._on_setting_widget_changed)
        self._refresh_devices_btn = QPushButton(self._audio_group)
        self._refresh_devices_btn.clicked.connect(self.refresh_audio_devices)
        device_row.addWidget(self._device_combo, stretch=1)
        device_row.addWidget(self._refresh_devices_btn)
        self._add_form_row(audio_form, "lbl_device", device_row)

        self._audio_toggle_btn = QPushButton(self._audio_group)
        self._audio_toggle_btn.setCheckable(True)
        self._audio_toggle_btn.clicked.connect(self._on_toggle_audio)
        self._add_form_row(audio_form, "lbl_capture", self._audio_toggle_btn)

        self._audio_status_label = QLabel(self._audio_group)
        self._audio_status_label.setWordWrap(True)
        self._add_form_row(audio_form, "lbl_status", self._audio_status_label)

        self._media_status_label = QLabel(self._audio_group)
        self._media_status_label.setWordWrap(True)
        self._add_form_row(audio_form, "lbl_now_playing", self._media_status_label)
        controls_row.addWidget(self._audio_group, stretch=1)

        # --- Visualizer / Effect Group ---
        self._viz_group = QGroupBox(self)
        viz_form = QFormLayout(self._viz_group)

        self._effect_combo = QComboBox(self._viz_group)
        for effect_id, display_name in EFFECT_REGISTRY.list_effects():
            self._effect_combo.addItem(display_name, effect_id)
        self._effect_combo.currentIndexChanged.connect(self._on_effect_changed)
        self._add_form_row(viz_form, "lbl_effect", self._effect_combo)

        self._bands_combo = QComboBox(self._viz_group)
        self._bands_combo.addItem("32", 32)
        self._bands_combo.addItem("64", 64)
        self._bands_combo.currentIndexChanged.connect(self._on_bands_changed)
        self._add_form_row(viz_form, "lbl_bands", self._bands_combo)

        self._colormap_combo = QComboBox(self._viz_group)
        self._populate_colormaps()
        self._colormap_combo.currentIndexChanged.connect(self._on_colormap_changed)
        self._add_form_row(viz_form, "lbl_colormap", self._colormap_combo)

        gain_row = QHBoxLayout()
        self._gain_slider = QSlider(Qt.Orientation.Horizontal, self._viz_group)
        self._gain_slider.setRange(10, 300)
        self._gain_slider.setValue(100)
        self._gain_label = QLabel("1.00x", self._viz_group)
        self._gain_label.setMinimumWidth(48)
        self._gain_slider.valueChanged.connect(self._on_gain_changed)
        gain_row.addWidget(self._gain_slider, stretch=1)
        gain_row.addWidget(self._gain_label)
        self._add_form_row(viz_form, "lbl_gain", gain_row)

        bright_row = QHBoxLayout()
        self._brightness_slider = QSlider(Qt.Orientation.Horizontal, self._viz_group)
        # Hard safety limit: 0..128 (max 50% of 255)
        self._brightness_slider.setRange(0, MAX_BRIGHTNESS)
        self._brightness_slider.setValue(64)
        self._brightness_label = QLabel(self._format_brightness(64), self._viz_group)
        self._brightness_label.setMinimumWidth(92)
        self._brightness_slider.valueChanged.connect(self._on_brightness_changed)
        bright_row.addWidget(self._brightness_slider, stretch=1)
        bright_row.addWidget(self._brightness_label)
        self._add_form_row(viz_form, "lbl_brightness", bright_row)

        scroll_row = QHBoxLayout()
        self._scroll_speed_slider = QSlider(Qt.Orientation.Horizontal, self._viz_group)
        self._scroll_speed_slider.setRange(8, 40)
        self._scroll_speed_slider.setValue(18)
        self._scroll_speed_label = QLabel("18 px/s", self._viz_group)
        self._scroll_speed_label.setMinimumWidth(60)
        self._scroll_speed_slider.valueChanged.connect(self._on_scroll_speed_changed)
        scroll_row.addWidget(self._scroll_speed_slider, stretch=1)
        scroll_row.addWidget(self._scroll_speed_label)
        self._add_form_row(viz_form, "lbl_scroll_speed", scroll_row)

        self._np_duration_spin = QSpinBox(self._viz_group)
        self._np_duration_spin.setRange(2, 30)
        self._np_duration_spin.setValue(6)
        self._np_duration_spin.setSuffix(" s")
        self._np_duration_spin.valueChanged.connect(self._on_setting_widget_changed)
        self._add_form_row(viz_form, "lbl_np_duration", self._np_duration_spin)

        controls_row.addWidget(self._viz_group, stretch=1)

        # --- UDP Output & Test Pattern Group ---
        self._udp_group = QGroupBox(self)
        udp_form = QFormLayout(self._udp_group)

        self._host_edit = QLineEdit(self._transport.host, self._udp_group)
        self._host_edit.editingFinished.connect(self._apply_udp_target)
        self._add_form_row(udp_form, "lbl_host", self._host_edit)

        self._port_spin = QSpinBox(self._udp_group)
        self._port_spin.setRange(1, 65535)
        self._port_spin.setValue(self._transport.port)
        self._port_spin.valueChanged.connect(self._apply_udp_target)
        self._add_form_row(udp_form, "lbl_port", self._port_spin)

        tx_row = QHBoxLayout()
        self._udp_enabled_chk = QCheckBox(self._udp_group)
        self._udp_enabled_chk.toggled.connect(self._on_udp_toggled)
        self._test_conn_btn = QPushButton(self._udp_group)
        self._test_conn_btn.clicked.connect(self.test_udp_connection)
        tx_row.addWidget(self._udp_enabled_chk, stretch=1)
        tx_row.addWidget(self._test_conn_btn)
        self._add_form_row(udp_form, "lbl_transmit", tx_row)

        self._udp_status_label = QLabel(self._udp_group)
        self._udp_status_label.setWordWrap(True)
        self._add_form_row(udp_form, "lbl_connection", self._udp_status_label)

        self._env_sensor_label = QLabel(self._udp_group)
        self._add_form_row(udp_form, "lbl_env_sensor", self._env_sensor_label)

        test_row = QHBoxLayout()
        self._test_pattern_chk = QCheckBox(self._udp_group)
        self._pattern_combo = QComboBox(self._udp_group)
        for pattern_id, label in PATTERN_NAMES:
            self._pattern_combo.addItem(label, pattern_id)
        test_row.addWidget(self._test_pattern_chk)
        test_row.addWidget(self._pattern_combo, stretch=1)
        self._add_form_row(udp_form, "lbl_test_mode", test_row)

        controls_row.addWidget(self._udp_group, stretch=1)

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
            self._device_combo.addItem(tr(self._language, "item_audio_unavailable"), None)
            self._audio_status_label.setText(err)
            return

        if not devices:
            self._device_combo.addItem(tr(self._language, "item_no_devices"), None)
            self._audio_status_label.setText(tr(self._language, "status_no_devices"))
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
            self._audio_status_label.setText(
                tr(self._language, "status_ready", count=len(devices))
            )

    def _on_toggle_audio(self, checked: bool) -> None:
        if checked:
            device_index = self._device_combo.currentData()
            ok, err = self._audio.start(device_index=device_index)
            if ok:
                self._analyzer.set_sample_rate(self._audio.samplerate)
                self._analyzer.reset()
                self._effect.reset()
                self._audio_toggle_btn.setText(tr(self._language, "btn_stop_audio"))
                self._audio_status_label.setText(
                    tr(
                        self._language,
                        "status_running",
                        rate=int(self._audio.samplerate),
                    )
                )
            else:
                self._audio_toggle_btn.setChecked(False)
                self._audio_toggle_btn.setText(tr(self._language, "btn_start_audio"))
                self._audio_status_label.setText(err or "Failed to start audio")
        else:
            self._audio.stop()
            self._audio_toggle_btn.setText(tr(self._language, "btn_start_audio"))
            self._audio_status_label.setText(tr(self._language, "status_stopped"))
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
            self._udp_status_label.setText(tr(self._language, "udp_idle"))
        else:
            self._udp_status_label.setText(
                tr(
                    self._language,
                    "udp_connecting",
                    host=self._transport.host,
                    port=self._transport.port,
                )
            )
        self._sync_start_all_button()
        self.save_current_settings()

    def test_udp_connection(self) -> tuple[bool, str]:
        """Resolve target host and send one color_bars test frame via UDP."""
        self._apply_udp_target()
        resolved = self._transport.resolve()
        if resolved is None:
            reason = self._transport.get_status().last_error or "resolve failed"
            msg = tr(self._language, "udp_test_fail", reason=reason)
            self._udp_status_label.setText(msg)
            return False, msg

        frame = generate_test_pattern("color_bars", elapsed_sec=0.0)
        ok = self._transport.send_frame(frame, brightness=self.brightness)
        if ok:
            msg = tr(
                self._language,
                "udp_test_ok",
                ip=resolved,
                port=self._transport.port,
            )
            self._udp_status_label.setText(msg)
            return True, msg

        reason = self._transport.get_status().last_error or "send failed"
        msg = tr(self._language, "udp_test_fail", reason=reason)
        self._udp_status_label.setText(msg)
        return False, msg

    def open_setup_guide(self) -> None:
        """Open the bilingual setup guide dialog."""
        dialog = SetupGuideDialog(self._language, parent=self)
        dialog.exec()

    def reset_to_defaults(self) -> None:
        """Reset all preferences (keeping language) back to defaults."""
        self._settings = AppSettings(language=self._language)
        self._applying_settings = True
        try:
            self._apply_settings_values(self._settings, apply_transport=not self._transport_injected)
            if self._audio.is_running:
                self._audio.stop()
                self._audio_toggle_btn.setChecked(False)
        finally:
            self._applying_settings = False
        self._sync_start_all_button()
        self.retranslate_ui()
        self.save_current_settings()

    def _on_language_changed(self) -> None:
        lang = self._lang_combo.currentData()
        if isinstance(lang, str):
            self._language = normalize_language(lang)
            self.retranslate_ui()
            self.save_current_settings()

    def retranslate_ui(self) -> None:
        """Apply current language strings across window, controls, and tray menu."""
        lang = self._language
        self.setWindowTitle(tr(lang, "window_title"))

        self._start_all_btn.setToolTip(tr(lang, "start_all_tip"))
        self._auto_start_chk.setText(tr(lang, "auto_start"))
        self._auto_start_chk.setToolTip(tr(lang, "auto_start_tip"))
        self._auto_show_np_chk.setText(tr(lang, "auto_show_track"))
        self._auto_show_np_chk.setToolTip(tr(lang, "auto_show_track_tip"))
        self._auto_env_chk.setText(tr(lang, "auto_env_on_silence"))
        self._auto_env_chk.setToolTip(tr(lang, "auto_env_on_silence_tip"))
        self._tray_chk.setText(tr(lang, "tray_resident"))
        self._tray_chk.setToolTip(tr(lang, "tray_resident_tip"))
        self._setup_guide_btn.setText(tr(lang, "setup_guide_btn"))
        self._setup_guide_btn.setToolTip(tr(lang, "setup_guide_tip"))
        self._reset_btn.setText(tr(lang, "reset_btn"))
        self._reset_btn.setToolTip(tr(lang, "reset_tip"))
        self._lang_combo.setToolTip(tr(lang, "lang_tip"))

        self._audio_group.setTitle(tr(lang, "group_audio"))
        self._viz_group.setTitle(tr(lang, "group_viz"))
        self._udp_group.setTitle(tr(lang, "group_udp"))

        for key, lbl in self._form_labels.items():
            lbl.setText(tr(lang, key))

        self._refresh_devices_btn.setText(tr(lang, "btn_refresh"))
        self._audio_toggle_btn.setText(
            tr(lang, "btn_stop_audio" if self._audio.is_running else "btn_start_audio")
        )
        if not self._audio.is_running:
            if self._devices:
                self._audio_status_label.setText(
                    tr(lang, "status_ready", count=len(self._devices))
                )
            else:
                self._audio_status_label.setText(tr(lang, "status_stopped"))

        self._bands_combo.setItemText(0, tr(lang, "bands_32"))
        self._bands_combo.setItemText(1, tr(lang, "bands_64"))

        self._brightness_slider.setToolTip(tr(lang, "brightness_tip"))
        self._np_duration_spin.setToolTip(tr(lang, "np_duration_tip"))
        self._host_edit.setPlaceholderText(tr(lang, "host_placeholder"))
        self._host_edit.setToolTip(tr(lang, "host_tip"))
        self._udp_enabled_chk.setText(tr(lang, "chk_send_udp"))
        self._test_conn_btn.setText(tr(lang, "btn_test_conn"))
        self._test_conn_btn.setToolTip(tr(lang, "test_conn_tip"))
        self._test_pattern_chk.setText(tr(lang, "chk_test_pattern"))
        self._env_sensor_label.setToolTip(tr(lang, "env_sensor_tip"))
        self._update_env_sensor_label(self._poll_sensor_telemetry())

        if not self._udp_enabled_chk.isChecked():
            self._udp_status_label.setText(tr(lang, "udp_idle"))

        if is_media_control_available():
            self._media_status_label.setToolTip(tr(lang, "now_playing_tip"))
        else:
            self._media_status_label.setToolTip(tr(lang, "now_playing_install_tip"))

        self._last_media_display = ""
        self._update_media_label(self._media_poller.get_track())
        self._sync_start_all_button()

        if self._tray_icon is not None:
            self._tray_icon.setToolTip(tr(lang, "tray_tooltip"))
        if self._tray_toggle_win_act is not None:
            self._tray_toggle_win_act.setText(tr(lang, "tray_show_hide"))
        if self._tray_effect_menu is not None:
            self._tray_effect_menu.setTitle(tr(lang, "tray_effect"))
        if self._tray_cmap_menu is not None:
            self._tray_cmap_menu.setTitle(tr(lang, "tray_colormap"))
        if self._tray_quit_act is not None:
            self._tray_quit_act.setText(tr(lang, "tray_quit"))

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
        label = tr(self._language, "stop_all" if active else "start_all")
        self._start_all_btn.blockSignals(True)
        self._start_all_btn.setChecked(active)
        self._start_all_btn.setText(label)
        self._start_all_btn.blockSignals(False)
        if self._tray_start_action is not None:
            self._tray_start_action.setText(label)

    def _selected_device_name(self) -> str:
        idx = self._device_combo.currentIndex()
        if 0 <= idx < len(self._devices):
            return self._devices[idx].name
        return self._settings.device_name

    def _apply_settings_values(
        self, s: AppSettings, *, apply_transport: bool
    ) -> None:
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
        self._np_duration_spin.setValue(int(round(s.now_playing_duration_sec)))

        if apply_transport:
            self._host_edit.setText(s.udp_host)
            self._port_spin.setValue(s.udp_port)
            self._transport.set_target(s.udp_host, s.udp_port)

        self._auto_start_chk.setChecked(s.auto_start)
        self._auto_show_np_chk.setChecked(s.auto_show_now_playing)
        self._auto_env_chk.setChecked(s.auto_env_on_silence)
        self._idle_env_delay_sec = float(s.idle_env_delay_sec)
        self._tray_chk.setChecked(s.minimize_to_tray)
        self._udp_enabled_chk.setChecked(s.udp_enabled)

    def _apply_settings(self) -> None:
        if not self._persist_settings:
            return
        self._applying_settings = True
        try:
            self._apply_settings_values(
                self._settings, apply_transport=not self._transport_injected
            )
        finally:
            self._applying_settings = False
        self._sync_start_all_button()

    def save_current_settings(self) -> None:
        if not self._persist_settings or self._applying_settings:
            return
        self._settings = AppSettings(
            language=self._language,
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
            now_playing_duration_sec=float(self._np_duration_spin.value()),
            now_playing_scroll_speed=float(self._scroll_speed_slider.value()),
            auto_env_on_silence=bool(self._auto_env_chk.isChecked()),
            idle_env_delay_sec=float(self._idle_env_delay_sec),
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
        tray.setToolTip(tr(self._language, "tray_tooltip"))
        menu = QMenu(self)

        toggle_win_act = menu.addAction(tr(self._language, "tray_show_hide"))
        toggle_win_act.triggered.connect(self._toggle_window_visibility)
        self._tray_toggle_win_act = toggle_win_act

        start_act = menu.addAction(tr(self._language, "start_all"))
        start_act.triggered.connect(
            lambda: self._on_start_all_clicked(not self._start_all_btn.isChecked())
        )
        self._tray_start_action = start_act

        effect_menu = menu.addMenu(tr(self._language, "tray_effect"))
        self._tray_effect_menu = effect_menu
        for effect_id, display_name in EFFECT_REGISTRY.list_effects():
            act = effect_menu.addAction(display_name)
            act.setCheckable(True)
            act.triggered.connect(
                lambda _checked=False, eid=effect_id: self._select_effect_by_id(eid)
            )
            self._tray_effect_actions[effect_id] = act

        cmap_menu = menu.addMenu(tr(self._language, "tray_colormap"))
        self._tray_cmap_menu = cmap_menu
        for cmap_id, label in COLORMAP_LABELS.items():
            act = cmap_menu.addAction(label)
            act.setCheckable(True)
            act.triggered.connect(
                lambda _checked=False, cid=cmap_id: self._select_colormap_by_id(cid)
            )
            self._tray_cmap_actions[cmap_id] = act

        menu.addSeparator()
        quit_act = menu.addAction(tr(self._language, "tray_quit"))
        quit_act.triggered.connect(self._quit_from_tray)
        self._tray_quit_act = quit_act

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

    def _poll_sensor_telemetry(self) -> tuple[float | None, float | None]:
        poll_fn = getattr(self._transport, "poll_telemetry", None)
        if not callable(poll_fn):
            return (None, None)
        telemetry = poll_fn()
        if telemetry is None or not getattr(telemetry, "valid", False):
            return (None, None)
        return (telemetry.temperature_c, telemetry.humidity_pct)

    def _update_env_sensor_label(
        self, reading: tuple[float | None, float | None]
    ) -> None:
        temp_c, hum_pct = reading
        if temp_c is not None and hum_pct is not None:
            self._env_sensor_label.setText(
                tr(self._language, "env_sensor_value", temp=temp_c, hum=hum_pct)
            )
        else:
            self._env_sensor_label.setText(tr(self._language, "env_sensor_waiting"))

    def _update_media_label(self, track: MediaTrack) -> None:
        if track.has_info:
            if track.title and track.artist:
                text = f"{track.title} - {track.artist}"
            else:
                text = track.title or track.artist
        else:
            text = tr(self._language, "now_playing_none")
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
        temp_c, hum_pct = self._poll_sensor_telemetry()
        self._update_env_sensor_label((temp_c, hum_pct))
        if track.has_info:
            track_key = (track.title.strip(), track.artist.strip())
            if track_key != self._last_seen_track_key:
                self._last_seen_track_key = track_key
                if (
                    self._auto_show_np_chk.isChecked()
                    and self._effect.effect_id != "now_playing"
                ):
                    self._auto_np_until = now + float(self._np_duration_spin.value())
                    self._overlay_np_effect.reset()
        elif self._last_seen_track_key is None:
            self._last_seen_track_key = ("", "")

        if self._test_pattern_chk.isChecked():
            self._showing_idle_env = False
            self._transition.reset()
            pattern_id = str(self._pattern_combo.currentData() or "color_bars")
            frame = generate_test_pattern(pattern_id, elapsed_sec=elapsed)
        else:
            if self._audio.is_running:
                samples = self._audio.read_latest(self._analyzer.fft_size)
                spectrum = self._analyzer.process(samples)
            else:
                samples = np.zeros(self._analyzer.fft_size, dtype=np.float32)
                spectrum = self._analyzer.process(samples)

            if self._audio.is_running:
                spec_peak = (
                    float(np.max(spectrum)) * self.gain if spectrum.size > 0 else 0.0
                )
                wave_peak = (
                    float(np.max(np.abs(samples))) if samples.size > 0 else 0.0
                )
                if self._showing_idle_env:
                    wake_signal = spec_peak >= 0.06 or wave_peak >= 0.008
                    if wake_signal:
                        self._audio_wake_frames += 1
                    else:
                        self._audio_wake_frames = 0
                    if self._audio_wake_frames >= self._audio_wake_required_frames:
                        self._last_audio_active_time = now
                else:
                    keep_signal = spec_peak >= 0.025 or wave_peak >= 0.002
                    if keep_signal:
                        self._last_audio_active_time = now
                        self._audio_wake_frames = self._audio_wake_required_frames
                    else:
                        self._audio_wake_frames = 0
            else:
                self._audio_wake_frames = 0

            if self._audio.is_running:
                is_idle_silence = (
                    now - self._last_audio_active_time
                ) >= self._idle_env_delay_sec
            else:
                is_idle_silence = not (
                    self._effect.effect_id == "now_playing" and track.is_playing
                )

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
                temperature_c=temp_c,
                humidity_pct=hum_pct,
            )
            if (
                now < self._auto_np_until
                and self._effect.effect_id != "now_playing"
            ):
                self._showing_idle_env = False
                active_effect = self._overlay_np_effect
            elif (
                self._auto_env_chk.isChecked()
                and is_idle_silence
                and self._effect.effect_id != "env_monitor"
            ):
                self._showing_idle_env = True
                active_effect = self._overlay_env_effect
            else:
                if self._showing_idle_env:
                    self._effect.reset()
                    self._showing_idle_env = False
                active_effect = self._effect
            frame = self._transition.render(active_effect, ctx)

        self._preview.set_frame(frame)

        if self._udp_enabled_chk.isChecked():
            ok = self._transport.send_frame(frame, brightness=self.brightness)
            status = self._transport.get_status()
            if ok:
                target_ip = status.resolved_ip or status.host
                self._udp_status_label.setText(
                    tr(
                        self._language,
                        "udp_tx",
                        ip=target_ip,
                        port=status.port,
                        frame_id=status.last_frame_id,
                    )
                )
            else:
                self._udp_status_label.setText(
                    status.last_error or tr(self._language, "udp_tx_error")
                )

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
