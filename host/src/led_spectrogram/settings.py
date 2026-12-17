"""Persistent application settings stored as JSON in macOS Application Support."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .i18n import DEFAULT_LANGUAGE, normalize_language
from .transport import DEFAULT_HOST, DEFAULT_PORT, clamp_brightness


@dataclass
class AppSettings:
    """User preferences persisted across launches."""

    language: str = DEFAULT_LANGUAGE
    device_name: str = ""
    effect_id: str = "peak_bars"
    num_bands: int = 32
    colormap: str = "neon"
    gain_percent: int = 100
    brightness: int = 64
    udp_host: str = DEFAULT_HOST
    udp_port: int = DEFAULT_PORT
    udp_enabled: bool = False
    auto_start: bool = False
    minimize_to_tray: bool = True
    auto_show_now_playing: bool = True
    now_playing_duration_sec: float = 6.0
    now_playing_scroll_speed: float = 18.0
    auto_env_on_silence: bool = True
    idle_env_delay_sec: float = 3.0

    def clamped(self) -> AppSettings:
        """Return a copy with all numeric/enum fields clamped to safe ranges."""
        return AppSettings(
            language=normalize_language(self.language),
            device_name=str(self.device_name or ""),
            effect_id=str(self.effect_id or "peak_bars"),
            num_bands=64 if int(self.num_bands) == 64 else 32,
            colormap=str(self.colormap or "neon"),
            gain_percent=max(10, min(300, int(self.gain_percent))),
            brightness=clamp_brightness(int(self.brightness)),
            udp_host=str(self.udp_host or DEFAULT_HOST).strip() or DEFAULT_HOST,
            udp_port=max(1, min(65535, int(self.udp_port))),
            udp_enabled=bool(self.udp_enabled),
            auto_start=bool(self.auto_start),
            minimize_to_tray=bool(self.minimize_to_tray),
            auto_show_now_playing=bool(self.auto_show_now_playing),
            now_playing_duration_sec=max(
                2.0, min(30.0, float(self.now_playing_duration_sec))
            ),
            now_playing_scroll_speed=max(
                8.0, min(40.0, float(self.now_playing_scroll_speed))
            ),
            auto_env_on_silence=bool(self.auto_env_on_silence),
            idle_env_delay_sec=max(
                1.0, min(30.0, float(self.idle_env_delay_sec))
            ),
        )


def default_settings_path() -> Path:
    """Return the default macOS Application Support path for settings.json."""
    return (
        Path.home()
        / "Library"
        / "Application Support"
        / "led-audio-spectrogram"
        / "settings.json"
    )


def load_settings(path: Path | None = None) -> AppSettings:
    """Load AppSettings from JSON, falling back to defaults on missing/corrupt files."""
    target = path or default_settings_path()
    if not target.is_file():
        return AppSettings()

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return AppSettings()

    if not isinstance(raw, dict):
        return AppSettings()

    defaults = AppSettings()
    try:
        loaded = AppSettings(
            language=str(raw.get("language", defaults.language)),
            device_name=str(raw.get("device_name", defaults.device_name)),
            effect_id=str(raw.get("effect_id", defaults.effect_id)),
            num_bands=int(raw.get("num_bands", defaults.num_bands)),
            colormap=str(raw.get("colormap", defaults.colormap)),
            gain_percent=int(raw.get("gain_percent", defaults.gain_percent)),
            brightness=int(raw.get("brightness", defaults.brightness)),
            udp_host=str(raw.get("udp_host", defaults.udp_host)),
            udp_port=int(raw.get("udp_port", defaults.udp_port)),
            udp_enabled=bool(raw.get("udp_enabled", defaults.udp_enabled)),
            auto_start=bool(raw.get("auto_start", defaults.auto_start)),
            minimize_to_tray=bool(raw.get("minimize_to_tray", defaults.minimize_to_tray)),
            auto_show_now_playing=bool(
                raw.get("auto_show_now_playing", defaults.auto_show_now_playing)
            ),
            now_playing_duration_sec=float(
                raw.get("now_playing_duration_sec", defaults.now_playing_duration_sec)
            ),
            now_playing_scroll_speed=float(
                raw.get("now_playing_scroll_speed", defaults.now_playing_scroll_speed)
            ),
            auto_env_on_silence=bool(
                raw.get("auto_env_on_silence", defaults.auto_env_on_silence)
            ),
            idle_env_delay_sec=float(
                raw.get("idle_env_delay_sec", defaults.idle_env_delay_sec)
            ),
        )
        return loaded.clamped()
    except (TypeError, ValueError):
        return AppSettings()


def save_settings(settings: AppSettings, path: Path | None = None) -> None:
    """Persist AppSettings as UTF-8 JSON, creating parent directories if needed."""
    target = path or default_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(settings.clamped())
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


__all__ = ["AppSettings", "default_settings_path", "load_settings", "save_settings"]
