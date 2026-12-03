"""Entry point for LED Audio Spectrogram host GUI and headless UDP test CLI."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

from .launcher import build_macos_app_bundle
from .patterns import PATTERN_NAMES, generate_test_pattern
from .transport import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_BRIGHTNESS,
    UdpFrameTransport,
    clamp_brightness,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="led-spectrogram",
        description="macOS host GUI and UDP hardware test utility for 64x32 RGB LED matrix",
    )
    parser.add_argument(
        "--test-pattern",
        action="store_true",
        help="Run headless CLI UDP test pattern sender without launching the GUI",
    )
    parser.add_argument(
        "--pattern",
        choices=[name for name, _ in PATTERN_NAMES],
        default="color_bars",
        help="Test pattern to transmit when --test-pattern is enabled (default: color_bars)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Target ESP32 mDNS hostname or IPv4 address (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Target UDP port (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--brightness",
        type=int,
        default=64,
        help=f"Requested LED brightness 0..{MAX_BRIGHTNESS} (clamped to {MAX_BRIGHTNESS})",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Target frames per second in --test-pattern mode (default: 30)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Duration in seconds for --test-pattern (<=0 runs until Ctrl+C, default: 5.0)",
    )
    parser.add_argument(
        "--install-app",
        action="store_true",
        help="Create a macOS .app launcher bundle (default: ~/Applications/LED Spectrogram.app)",
    )
    parser.add_argument(
        "--app-dir",
        type=Path,
        default=Path.home() / "Applications",
        help="Output directory for --install-app (default: ~/Applications)",
    )
    return parser


def run_test_pattern_cli(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    pattern: str = "color_bars",
    brightness: int = 64,
    fps: float = 30.0,
    duration: float = 5.0,
) -> int:
    """Stream animated test pattern frames over UDP without Qt GUI."""
    safe_brightness = clamp_brightness(brightness)
    frame_interval = 1.0 / max(1.0, min(120.0, float(fps)))

    print(
        f"[led-spectrogram] Sending '{pattern}' to {host}:{port} "
        f"(brightness={safe_brightness}/{MAX_BRIGHTNESS}, fps={fps:.1f}, duration={duration:.1f}s)"
    )

    sent_frames = 0
    failed_frames = 0
    start = time.monotonic()

    with UdpFrameTransport(host=host, port=port, async_resolve=False) as transport:
        resolved = transport.resolve()
        if resolved is None:
            status = transport.get_status()
            print(f"[led-spectrogram] Warning: {status.last_error}", file=sys.stderr)
        else:
            print(f"[led-spectrogram] Resolved target -> {resolved}:{port}")

        try:
            while True:
                now = time.monotonic()
                elapsed = now - start
                if duration > 0.0 and elapsed >= duration:
                    break

                frame = generate_test_pattern(pattern, elapsed_sec=elapsed)
                if transport.send_frame(frame, brightness=safe_brightness):
                    sent_frames += 1
                else:
                    failed_frames += 1

                next_tick = start + (sent_frames + failed_frames) * frame_interval
                sleep_time = next_tick - time.monotonic()
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
        except KeyboardInterrupt:
            print("\n[led-spectrogram] Interrupted by user.")

    print(
        f"[led-spectrogram] Done: sent={sent_frames} frames, failed={failed_frames} frames."
    )
    return 0 if sent_frames > 0 else 1


def run_gui() -> int:
    """Launch the PySide6 desktop GUI."""
    from PySide6.QtWidgets import QApplication

    from .ui import MainWindow

    app = QApplication(sys.argv)
    window = MainWindow()
    app.setWindowIcon(window.windowIcon())
    window.resize(860, 620)
    window.show()
    return app.exec()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.install_app:
        app_path = build_macos_app_bundle(output_dir=args.app_dir)
        print(f"[led-spectrogram] Installed macOS launcher -> {app_path}")
        return 0

    if args.test_pattern:
        return run_test_pattern_cli(
            host=args.host,
            port=args.port,
            pattern=args.pattern,
            brightness=args.brightness,
            fps=args.fps,
            duration=args.duration,
        )
    return run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
