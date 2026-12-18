"""Unit tests for UDP protocol encoding, chunking, clamping, and loopback transport."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from led_spectrogram.main import main as cli_main
from led_spectrogram.transport import (
    HEADER_FORMAT,
    HEADER_SIZE,
    MAGIC,
    MATRIX_HEIGHT,
    MATRIX_WIDTH,
    MAX_BRIGHTNESS,
    NUM_CHUNKS,
    PACKET_SIZE,
    PAYLOAD_SIZE,
    PROTOCOL_VERSION,
    TELEMETRY_SIZE,
    UdpFrameTransport,
    clamp_brightness,
    pack_frame_chunks,
    pack_telemetry_packet,
    parse_telemetry_packet,
    rgb888_to_rgb565,
)


def test_rgb888_to_rgb565_exact_colors_and_little_endian() -> None:
    frame = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH, 3), dtype=np.uint8)
    frame[0, 0] = (255, 0, 0)      # Pure red   -> 0xF800 (LE: 00 F8)
    frame[0, 1] = (0, 255, 0)      # Pure green -> 0x07E0 (LE: E0 07)
    frame[0, 2] = (0, 0, 255)      # Pure blue  -> 0x001F (LE: 1F 00)
    frame[0, 3] = (255, 255, 255)  # White      -> 0xFFFF (LE: FF FF)
    frame[0, 4] = (0, 0, 0)        # Black      -> 0x0000 (LE: 00 00)
    frame[15, 31] = (0xA8, 0x54, 0x38)  # ((0xA8&0xF8)<<8)|((0x54&0xFC)<<3)|(0x38>>3)

    rgb565 = rgb888_to_rgb565(frame)
    assert rgb565.shape == (MATRIX_HEIGHT, MATRIX_WIDTH)
    assert rgb565.dtype == np.dtype("<u2")

    assert int(rgb565[0, 0]) == 0xF800
    assert int(rgb565[0, 1]) == 0x07E0
    assert int(rgb565[0, 2]) == 0x001F
    assert int(rgb565[0, 3]) == 0xFFFF
    assert int(rgb565[0, 4]) == 0x0000
    expected_custom = ((0xA8 & 0xF8) << 8) | ((0x54 & 0xFC) << 3) | (0x38 >> 3)
    assert int(rgb565[15, 31]) == expected_custom

    raw = rgb565[0, :4].tobytes(order="C")
    assert raw == bytes([0x00, 0xF8, 0xE0, 0x07, 0x1F, 0x00, 0xFF, 0xFF])


def test_rgb888_to_rgb565_validation() -> None:
    with pytest.raises(ValueError):
        rgb888_to_rgb565(np.zeros((16, 64, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        rgb888_to_rgb565(np.zeros((32, 64, 3), dtype=np.float32))


def test_clamp_brightness() -> None:
    assert clamp_brightness(-50) == 0
    assert clamp_brightness(0) == 0
    assert clamp_brightness(64) == 64
    assert clamp_brightness(128) == MAX_BRIGHTNESS
    assert clamp_brightness(200) == MAX_BRIGHTNESS
    assert clamp_brightness(255) == MAX_BRIGHTNESS


def test_pack_frame_chunks_header_and_row_mapping() -> None:
    frame = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH, 3), dtype=np.uint8)
    # Place distinct markers on the first pixel of each 8-row chunk
    frame[0, 0] = (255, 0, 0)    # Chunk 0 -> 0xF800
    frame[8, 0] = (0, 255, 0)    # Chunk 1 -> 0x07E0
    frame[16, 0] = (0, 0, 255)   # Chunk 2 -> 0x001F
    frame[24, 0] = (255, 255, 0) # Chunk 3 -> 0xFFE0
    frame[31, 63] = (255, 255, 255)  # Last pixel of chunk 3 -> 0xFFFF

    packets = pack_frame_chunks(frame, frame_id=0x1234, brightness=255, flags=0)
    assert len(packets) == NUM_CHUNKS
    assert HEADER_SIZE == 8
    assert PAYLOAD_SIZE == 1024
    assert PACKET_SIZE == 1032

    expected_first_pixels = [0xF800, 0x07E0, 0x001F, 0xFFE0]
    for idx, pkt in enumerate(packets):
        assert len(pkt) == PACKET_SIZE
        magic, version, chunk_idx, frame_id, brightness, flags = struct.unpack(
            HEADER_FORMAT, pkt[:HEADER_SIZE]
        )
        assert magic == MAGIC
        assert version == PROTOCOL_VERSION
        assert chunk_idx == idx
        assert frame_id == 0x1234
        assert brightness == MAX_BRIGHTNESS  # Clamped from 255 -> 128
        assert flags == 0

        # Verify raw little-endian bytes for frame_id (offset 4..5)
        assert pkt[4:6] == bytes([0x34, 0x12])

        payload_pixels = np.frombuffer(pkt[HEADER_SIZE:], dtype="<u2")
        assert payload_pixels.size == 512
        assert int(payload_pixels[0]) == expected_first_pixels[idx]

    last_chunk_pixels = np.frombuffer(packets[3][HEADER_SIZE:], dtype="<u2")
    assert int(last_chunk_pixels[-1]) == 0xFFFF


def test_frame_id_wraparound_and_loopback_udp(
    udp_loopback: tuple[object, int],
) -> None:
    recv_sock, port = udp_loopback

    frame = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH, 3), dtype=np.uint8)
    frame[3, 10] = (0, 255, 0)
    frame[29, 60] = (0, 0, 255)

    with UdpFrameTransport(host="127.0.0.1", port=port, async_resolve=False) as tx:
        # Force frame_id to 0xFFFF to test uint16 wraparound
        tx._frame_id = 0xFFFF  # noqa: SLF001

        assert tx.send_frame(frame, brightness=200) is True
        assert tx.frame_id == 0  # Wrapped from 65535 -> 0

        first_frame_packets = [
            recv_sock.recvfrom(2048)[0]  # type: ignore[attr-defined]
            for _ in range(NUM_CHUNKS)
        ]
        seen_chunks = set()
        reconstructed = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH), dtype="<u2")
        for pkt in first_frame_packets:
            assert len(pkt) == PACKET_SIZE
            magic, version, chunk_idx, frame_id, brightness, flags = struct.unpack(
                HEADER_FORMAT, pkt[:HEADER_SIZE]
            )
            assert magic == MAGIC
            assert version == PROTOCOL_VERSION
            assert frame_id == 0xFFFF
            assert brightness == MAX_BRIGHTNESS
            assert flags == 0
            seen_chunks.add(chunk_idx)
            y0 = chunk_idx * 8
            reconstructed[y0 : y0 + 8, :] = np.frombuffer(
                pkt[HEADER_SIZE:], dtype="<u2"
            ).reshape(8, MATRIX_WIDTH)

        assert seen_chunks == {0, 1, 2, 3}
        assert np.array_equal(reconstructed, rgb888_to_rgb565(frame))

        # Second frame should carry wrapped frame_id == 0
        assert tx.send_frame(frame, brightness=50) is True
        assert tx.frame_id == 1
        second_packets = [
            recv_sock.recvfrom(2048)[0]  # type: ignore[attr-defined]
            for _ in range(NUM_CHUNKS)
        ]
        for pkt in second_packets:
            _, _, _, frame_id, brightness, _ = struct.unpack(
                HEADER_FORMAT, pkt[:HEADER_SIZE]
            )
            assert frame_id == 0
            assert brightness == 50


def test_transport_handles_closed_socket_safely() -> None:
    frame = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH, 3), dtype=np.uint8)
    tx = UdpFrameTransport(host="127.0.0.1", port=5005)
    tx.close()
    assert tx.send_frame(frame, brightness=64) is False
    assert tx.get_status().last_error is not None


def test_cli_test_pattern_loopback(udp_loopback: tuple[object, int]) -> None:
    recv_sock, port = udp_loopback

    rc = cli_main(
        [
            "--test-pattern",
            "--pattern",
            "chunk_check",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--brightness",
            "200",
            "--fps",
            "60",
            "--duration",
            "0.05",
        ]
    )
    assert rc == 0
    pkt, _ = recv_sock.recvfrom(2048)  # type: ignore[attr-defined]
    assert len(pkt) == PACKET_SIZE
    magic, version, chunk_idx, _, brightness, flags = struct.unpack(
        HEADER_FORMAT, pkt[:HEADER_SIZE]
    )
    assert magic == MAGIC
    assert version == PROTOCOL_VERSION
    assert 0 <= chunk_idx <= 3
    assert brightness == MAX_BRIGHTNESS
    assert flags == 0


def test_telemetry_pack_and_parse_roundtrip_and_invalid_cases() -> None:
    pkt = pack_telemetry_packet(24.35, 51.2, valid=True, seq=42, uptime_ms=123456)
    assert len(pkt) == TELEMETRY_SIZE
    parsed = parse_telemetry_packet(pkt, received_at=100.0)
    assert parsed is not None
    assert parsed.valid is True
    assert parsed.temperature_c == pytest.approx(24.35, abs=0.01)
    assert parsed.humidity_pct == pytest.approx(51.2, abs=0.01)
    assert parsed.seq == 42
    assert parsed.uptime_ms == 123456
    assert parsed.received_at == 100.0

    # Negative temperature round-trip
    pkt_neg = pack_telemetry_packet(-5.25, 80.0, valid=True, seq=7, uptime_ms=99)
    parsed_neg = parse_telemetry_packet(pkt_neg)
    assert parsed_neg is not None
    assert parsed_neg.valid is True
    assert parsed_neg.temperature_c == pytest.approx(-5.25, abs=0.01)

    # Invalid flag returns valid=False with None readings
    pkt_invalid = pack_telemetry_packet(None, None, valid=False, seq=8, uptime_ms=100)
    parsed_invalid = parse_telemetry_packet(pkt_invalid)
    assert parsed_invalid is not None
    assert parsed_invalid.valid is False
    assert parsed_invalid.temperature_c is None
    assert parsed_invalid.humidity_pct is None

    # Wrong size / magic rejected
    assert parse_telemetry_packet(b"LT\x01") is None
    assert parse_telemetry_packet(b"XX" + pkt[2:]) is None


def test_transport_receives_telemetry_on_same_udp_socket(
    udp_loopback: tuple[object, int],
) -> None:
    recv_sock, port = udp_loopback
    frame = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH, 3), dtype=np.uint8)

    with UdpFrameTransport(host="127.0.0.1", port=port) as tx:
        assert tx.send_frame(frame, brightness=64) is True
        sender_addr = None
        for _ in range(NUM_CHUNKS):
            _, sender_addr = recv_sock.recvfrom(2048)  # type: ignore[attr-defined]
        assert sender_addr is not None

        # Simulate ESP32 echoing telemetry back to the host's source IP/port
        telemetry_pkt = pack_telemetry_packet(23.8, 48.5, valid=True, seq=3, uptime_ms=5000)
        recv_sock.sendto(telemetry_pkt, sender_addr)  # type: ignore[attr-defined]

        reading = tx.poll_telemetry(max_age_sec=5.0)
        assert reading is not None
        assert reading.valid is True
        assert reading.temperature_c == pytest.approx(23.8, abs=0.01)
        assert reading.humidity_pct == pytest.approx(48.5, abs=0.01)
        assert reading.seq == 3


def test_transport_preserves_cached_ip_on_transient_mdns_and_send_errors(
    monkeypatch: pytest.MonkeyPatch,
    udp_loopback: tuple[object, int],
) -> None:
    import socket

    recv_sock, port = udp_loopback
    del recv_sock
    frame = np.zeros((MATRIX_HEIGHT, MATRIX_WIDTH, 3), dtype=np.uint8)

    calls = 0

    def _mock_getaddrinfo(
        host: str,
        p: int,
        family: int = 0,
        type: int = 0,
    ) -> list[tuple[object, ...]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_DGRAM,
                    0,
                    "",
                    ("127.0.0.1", p),
                )
            ]
        raise OSError("temporary mDNS lookup failure")

    monkeypatch.setattr(socket, "getaddrinfo", _mock_getaddrinfo)

    with UdpFrameTransport(
        host="led-spec.local",
        port=port,
        async_resolve=True,
        resolve_ttl_sec=0.01,
        retry_interval_sec=0.01,
        max_send_errors_before_reset=3,
    ) as tx:
        # Initial synchronous resolve caches 127.0.0.1
        assert tx.resolve() == "127.0.0.1"

        # Wait past TTL so async re-resolve runs and fails with OSError
        import time

        time.sleep(0.03)
        assert tx.send_frame(frame, brightness=64) is True
        time.sleep(0.05)

        # Cached IP must remain intact even after transient mDNS failure
        assert tx.get_status().resolved_ip == "127.0.0.1"
        assert tx.send_frame(frame, brightness=64) is True

        # 1 or 2 transient sendto OSErrors must NOT clear cached IP; 3rd resets it
        def _fail_send(*_args: object, **_kwargs: object) -> int:
            raise OSError("ENOBUFS")

        monkeypatch.setattr(tx._socket, "sendto", _fail_send)  # type: ignore[arg-type]  # noqa: SLF001
        assert tx.send_frame(frame, brightness=64) is False
        assert tx.get_status().resolved_ip == "127.0.0.1"
        assert tx.send_frame(frame, brightness=64) is False
        assert tx.get_status().resolved_ip == "127.0.0.1"
        assert tx.send_frame(frame, brightness=64) is False
        assert tx.get_status().resolved_ip is None
