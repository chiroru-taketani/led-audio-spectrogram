"""macOS Now Playing metadata fetcher (media-control + AppleScript fallback)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class MediaTrack:
    """Snapshot of the currently playing track metadata."""

    title: str = ""
    artist: str = ""
    app_name: str = ""
    is_playing: bool = False
    source: str = ""

    @property
    def has_info(self) -> bool:
        return bool(self.title or self.artist)


def is_media_control_available() -> bool:
    """Return True if the `media-control` CLI is installed in PATH."""
    return shutil.which("media-control") is not None


def parse_media_control_json(raw: str) -> MediaTrack | None:
    """Parse JSON output from `media-control get` into a MediaTrack."""
    text = raw.strip()
    if not text or text == "null":
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    title = str(data.get("title") or "").strip()
    artist = str(data.get("artist") or "").strip()
    if not title and not artist:
        return None

    app_name = str(
        data.get("bundleIdentifier")
        or data.get("processName")
        or data.get("app")
        or ""
    ).strip()
    is_playing = bool(data.get("playing", False))
    return MediaTrack(
        title=title,
        artist=artist,
        app_name=app_name,
        is_playing=is_playing,
        source="media-control",
    )


def parse_browser_tab_title(raw_title: str, app_name: str = "") -> MediaTrack | None:
    """Parse a browser tab title (e.g., YouTube / YouTube Music) into MediaTrack."""
    text = raw_title.strip()
    if not text:
        return None

    # Strip notification count prefix like "(2) "
    text = re.sub(r"^\(\d+\)\s*", "", text).strip()
    # Strip trailing "- YouTube" or "- YouTube Music"
    cleaned = re.sub(r"\s*[-–|]\s*YouTube(?:\s+Music)?$", "", text).strip()
    if not cleaned:
        return None

    parts = [p.strip() for p in cleaned.split(" - ") if p.strip()]
    if len(parts) >= 2:
        artist = parts[0]
        title = " - ".join(parts[1:])
    else:
        artist = ""
        title = cleaned

    return MediaTrack(
        title=title,
        artist=artist,
        app_name=app_name,
        is_playing=True,
        source="browser",
    )


def _run_osascript(script: str, timeout: float = 1.5) -> str:
    osascript_bin = shutil.which("osascript")
    if osascript_bin is None:
        return ""
    try:
        proc = subprocess.run(
            [osascript_bin, "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def _fetch_via_applescript() -> MediaTrack | None:
    # 1. Check native Music / Spotify only if already running
    for app_name in ("Music", "Spotify"):
        script = f'''
tell application "System Events"
    if not (exists process "{app_name}") then return ""
end tell
tell application "{app_name}"
    if player state is playing then
        return (name of current track as string) & "\\n" & (artist of current track as string)
    end if
end tell
return ""
'''
        out = _run_osascript(script)
        if out:
            lines = out.splitlines()
            title = lines[0].strip() if len(lines) >= 1 else ""
            artist = lines[1].strip() if len(lines) >= 2 else ""
            if title or artist:
                return MediaTrack(
                    title=title,
                    artist=artist,
                    app_name=app_name,
                    is_playing=True,
                    source="applescript",
                )

    # 2. Fallback: active YouTube tab in Google Chrome or Safari
    chrome_script = '''
tell application "System Events"
    if not (exists process "Google Chrome") then return ""
end tell
tell application "Google Chrome"
    if (count of windows) is 0 then return ""
    set t to title of active tab of front window
    set u to URL of active tab of front window
    if (u contains "youtube.com") or (t contains "YouTube") then return t
end tell
return ""
'''
    chrome_title = _run_osascript(chrome_script)
    if chrome_title:
        track = parse_browser_tab_title(chrome_title, app_name="Google Chrome")
        if track is not None:
            return track

    safari_script = '''
tell application "System Events"
    if not (exists process "Safari") then return ""
end tell
tell application "Safari"
    if (count of documents) is 0 then return ""
    set t to name of current tab of front window
    set u to URL of current tab of front window
    if (u contains "youtube.com") or (t contains "YouTube") then return t
end tell
return ""
'''
    safari_title = _run_osascript(safari_script)
    if safari_title:
        track = parse_browser_tab_title(safari_title, app_name="Safari")
        if track is not None:
            return track

    return None


def fetch_now_playing() -> MediaTrack:
    """Fetch currently playing track metadata from macOS media sources."""
    media_control_bin = shutil.which("media-control")
    if media_control_bin is not None:
        try:
            proc = subprocess.run(
                [media_control_bin, "get"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0:
                track = parse_media_control_json(proc.stdout)
                if track is not None:
                    return track
        except (OSError, subprocess.SubprocessError):
            pass

    fallback = _fetch_via_applescript()
    if fallback is not None:
        return fallback

    return MediaTrack(source="none")


class MediaPoller:
    """Background daemon poller that keeps the latest MediaTrack thread-safely."""

    def __init__(
        self,
        interval_sec: float = 2.0,
        fetcher: Callable[[], MediaTrack] = fetch_now_playing,
    ) -> None:
        self._interval_sec = max(0.2, float(interval_sec))
        self._fetcher = fetcher
        self._lock = threading.Lock()
        self._track = MediaTrack(source="none")
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def get_track(self) -> MediaTrack:
        with self._lock:
            return self._track

    def poll_once(self) -> MediaTrack:
        try:
            track = self._fetcher()
        except Exception:
            track = MediaTrack(source="error")
        with self._lock:
            self._track = track
        return track

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="media-poller",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.poll_once()
            if self._stop_event.wait(self._interval_sec):
                break


__all__ = [
    "MediaPoller",
    "MediaTrack",
    "fetch_now_playing",
    "is_media_control_available",
    "parse_browser_tab_title",
    "parse_media_control_json",
]
