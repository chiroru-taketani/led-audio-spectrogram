"""macOS .app bundle launcher generator for LED Audio Spectrogram."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

_INFO_PLIST_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>{app_name}</string>
  <key>CFBundleDisplayName</key>
  <string>{app_name}</string>
  <key>CFBundleIdentifier</key>
  <string>jp.chiroru.led-audio-spectrogram</string>
  <key>CFBundleVersion</key>
  <string>0.1.0</string>
  <key>CFBundleShortVersionString</key>
  <string>0.1.0</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>led-spectrogram-launcher</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
"""

_LAUNCHER_SCRIPT_TEMPLATE = """#!/bin/zsh
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
mkdir -p "$HOME/Library/Logs"
cd "{project_host_dir}" || exit 1
exec uv run python -m led_spectrogram.main >> "$HOME/Library/Logs/led-audio-spectrogram.log" 2>&1
"""


def default_host_project_dir() -> Path:
    """Return the host/ directory containing pyproject.toml."""
    return Path(__file__).resolve().parents[2]


def build_macos_app_bundle(
    output_dir: Path,
    project_host_dir: Path | None = None,
    app_name: str = "LED Spectrogram",
) -> Path:
    """Create a double-clickable macOS .app bundle launching the GUI via uv."""
    host_dir = (project_host_dir or default_host_project_dir()).resolve()
    app_dir = output_dir.expanduser().resolve() / f"{app_name}.app"
    contents_dir = app_dir / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    plist_path = contents_dir / "Info.plist"
    plist_path.write_text(
        _INFO_PLIST_TEMPLATE.format(app_name=app_name),
        encoding="utf-8",
    )

    icon_src = Path(__file__).resolve().parent / "assets" / "AppIcon.icns"
    if icon_src.is_file():
        shutil.copy2(icon_src, resources_dir / "AppIcon.icns")

    launcher_path = macos_dir / "led-spectrogram-launcher"
    launcher_path.write_text(
        _LAUNCHER_SCRIPT_TEMPLATE.format(project_host_dir=str(host_dir)),
        encoding="utf-8",
    )
    os.chmod(launcher_path, 0o755)
    return app_dir


__all__ = ["build_macos_app_bundle", "default_host_project_dir"]
