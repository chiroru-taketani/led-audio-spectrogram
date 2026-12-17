"""Unit tests for AppSettings persistence and macOS .app launcher generation."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from led_spectrogram.launcher import build_macos_app_bundle
from led_spectrogram.settings import AppSettings, load_settings, save_settings


def test_settings_roundtrip_and_clamping(tmp_path: Path) -> None:
    cfg_path = tmp_path / "nested" / "settings.json"
    original = AppSettings(
        language="en",
        device_name="BlackHole 2ch",
        effect_id="waterfall",
        num_bands=64,
        colormap="fire",
        gain_percent=180,
        brightness=250,  # must clamp to 128
        udp_host="192.168.1.50",
        udp_port=5005,
        udp_enabled=True,
        auto_start=True,
        minimize_to_tray=False,
        auto_show_now_playing=True,
        now_playing_duration_sec=8.0,
        now_playing_scroll_speed=24.0,
        auto_env_on_silence=False,
        idle_env_delay_sec=99.0,  # must clamp to 30.0
    )
    save_settings(original, cfg_path)
    loaded = load_settings(cfg_path)

    assert loaded.language == "en"
    assert loaded.device_name == "BlackHole 2ch"
    assert loaded.effect_id == "waterfall"
    assert loaded.num_bands == 64
    assert loaded.colormap == "fire"
    assert loaded.gain_percent == 180
    assert loaded.brightness == 128
    assert loaded.udp_host == "192.168.1.50"
    assert loaded.udp_enabled is True
    assert loaded.auto_start is True
    assert loaded.minimize_to_tray is False
    assert loaded.now_playing_scroll_speed == 24.0
    assert loaded.auto_env_on_silence is False
    assert loaded.idle_env_delay_sec == 30.0


def test_load_settings_missing_or_corrupt_falls_back(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    assert load_settings(missing) == AppSettings()

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{broken json", encoding="utf-8")
    assert load_settings(corrupt) == AppSettings()

    # Unknown language falls back safely to 'ja'
    assert AppSettings(language="fr").clamped().language == "ja"


def test_build_macos_app_bundle_creates_executable_launcher(tmp_path: Path) -> None:
    host_dir = tmp_path / "host"
    host_dir.mkdir()
    app_path = build_macos_app_bundle(output_dir=tmp_path, project_host_dir=host_dir)

    plist = app_path / "Contents" / "Info.plist"
    launcher = app_path / "Contents" / "MacOS" / "led-spectrogram-launcher"
    icns = app_path / "Contents" / "Resources" / "AppIcon.icns"
    assert plist.is_file()
    assert launcher.is_file()
    assert icns.is_file()
    plist_text = plist.read_text(encoding="utf-8")
    assert "LED Spectrogram" in plist_text
    assert "CFBundleIconFile" in plist_text
    assert "AppIcon" in plist_text
    script_text = launcher.read_text(encoding="utf-8")
    assert str(host_dir.resolve()) in script_text
    assert "led_spectrogram.main" in script_text

    mode = os.stat(launcher).st_mode
    assert bool(mode & stat.S_IXUSR)
