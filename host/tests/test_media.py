"""Unit tests for macOS Now Playing metadata parsers and MediaPoller."""

from __future__ import annotations

import time

from led_spectrogram.media import (
    MediaPoller,
    MediaTrack,
    parse_browser_tab_title,
    parse_media_control_json,
)


def test_parse_media_control_json_valid_and_paused() -> None:
    playing_json = """
    {
        "title": "夜に駆ける",
        "artist": "YOASOBI",
        "playing": true,
        "bundleIdentifier": "com.apple.Music"
    }
    """
    track = parse_media_control_json(playing_json)
    assert track == MediaTrack(
        title="夜に駆ける",
        artist="YOASOBI",
        app_name="com.apple.Music",
        is_playing=True,
        source="media-control",
    )
    assert track.has_info is True

    paused_json = '{"title": "Test Song", "artist": "", "playing": false}'
    paused = parse_media_control_json(paused_json)
    assert paused is not None
    assert paused.title == "Test Song"
    assert paused.is_playing is False


def test_parse_media_control_json_empty_and_invalid() -> None:
    assert parse_media_control_json("") is None
    assert parse_media_control_json("null") is None
    assert parse_media_control_json("{not valid json") is None
    assert parse_media_control_json('{"title": "", "artist": ""}') is None


def test_parse_browser_tab_title_variants() -> None:
    track1 = parse_browser_tab_title(
        "(2) 米津玄師 - Lemon - YouTube", app_name="Google Chrome"
    )
    assert track1 == MediaTrack(
        title="Lemon",
        artist="米津玄師",
        app_name="Google Chrome",
        is_playing=True,
        source="browser",
    )

    track2 = parse_browser_tab_title("Lo-Fi Beats to Study To - YouTube Music")
    assert track2 is not None
    assert track2.title == "Lo-Fi Beats to Study To"
    assert track2.artist == ""

    assert parse_browser_tab_title(" - YouTube") is None
    assert parse_browser_tab_title("   ") is None


def test_media_poller_updates_and_handles_errors() -> None:
    calls = 0

    def fake_fetcher() -> MediaTrack:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary error")
        return MediaTrack(
            title=f"Track {calls}",
            artist="Artist",
            is_playing=True,
            source="mock",
        )

    poller = MediaPoller(interval_sec=0.2, fetcher=fake_fetcher)
    first = poller.poll_once()
    assert first.source == "error"
    assert poller.get_track().has_info is False

    poller.start()
    try:
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if poller.get_track().has_info:
                break
            time.sleep(0.05)
        assert poller.get_track().title.startswith("Track ")
    finally:
        poller.stop()
