"""UDP frame transport strictly conforming to docs/udp_protocol.md."""

from __future__ import annotations

from dataclasses import dataclass
import socket
import struct
import threading
import time
from typing import Final

import numpy as np

MATRIX_WIDTH: Final[int] = 64
MATRIX_HEIGHT: Final[int] = 32
NUM_CHUNKS: Final[int] = 4
ROWS_PER_CHUNK: Final[int] = MATRIX_HEIGHT // NUM_CHUNKS  # 8 rows/chunk
PIXELS_PER_CHUNK: Final[int] = MATRIX_WIDTH * ROWS_PER_CHUNK  # 512 pixels/chunk

MAGIC: Final[bytes] = b"LS"
PROTOCOL_VERSION: Final[int] = 1
HEADER_FORMAT: Final[str] = "<2sBBHBB"
HEADER_SIZE: Final[int] = struct.calcsize(HEADER_FORMAT)  # 8 bytes
PAYLOAD_SIZE: Final[int] = PIXELS_PER_CHUNK * 2  # 1024 bytes
PACKET_SIZE: Final[int] = HEADER_SIZE + PAYLOAD_SIZE  # 1032 bytes

DEFAULT_HOST: Final[str] = "led-spec.local"
DEFAULT_PORT: Final[int] = 5005
MAX_BRIGHTNESS: Final[int] = 128  # 50% safety cap (128 / 255)

TELEMETRY_MAGIC: Final[bytes] = b"LT"
TELEMETRY_VERSION: Final[int] = 1
TELEMETRY_FLAG_AHT20_VALID: Final[int] = 0x01
TELEMETRY_FORMAT: Final[str] = "<2sBBhhHHI"
TELEMETRY_SIZE: Final[int] = struct.calcsize(TELEMETRY_FORMAT)  # 16 bytes
TELEMETRY_INVALID_I16: Final[int] = -32768


def clamp_brightness(brightness: int) -> int:
    """Clamp requested brightness to the safe hardware range [0, 128]."""
    return max(0, min(MAX_BRIGHTNESS, int(brightness)))


def rgb888_to_rgb565(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB888 (32, 64, 3) uint8 frame to little-endian RGB565 (<u2)."""
    arr = np.asarray(frame)
    if arr.shape != (MATRIX_HEIGHT, MATRIX_WIDTH, 3):
        raise ValueError(
            f"Expected frame shape ({MATRIX_HEIGHT}, {MATRIX_WIDTH}, 3), got {arr.shape}"
        )
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 frame dtype, got {arr.dtype}")

    r = arr[..., 0].astype(np.uint16)
    g = arr[..., 1].astype(np.uint16)
    b = arr[..., 2].astype(np.uint16)
    rgb565 = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
    return np.ascontiguousarray(rgb565, dtype="<u2")


def pack_frame_chunks(
    frame: np.ndarray,
    frame_id: int,
    brightness: int = 64,
    flags: int = 0,
) -> list[bytes]:
    """Pack a (32, 64, 3) uint8 RGB frame into 4 UDP packets of 1032 bytes each."""
    rgb565 = rgb888_to_rgb565(frame)
    safe_brightness = clamp_brightness(brightness)
    safe_frame_id = int(frame_id) & 0xFFFF
    safe_flags = int(flags) & 0xFF

    packets: list[bytes] = []
    for chunk_index in range(NUM_CHUNKS):
        y0 = chunk_index * ROWS_PER_CHUNK
        y1 = y0 + ROWS_PER_CHUNK
        payload = rgb565[y0:y1, :].tobytes(order="C")
        header = struct.pack(
            HEADER_FORMAT,
            MAGIC,
            PROTOCOL_VERSION,
            chunk_index,
            safe_frame_id,
            safe_brightness,
            safe_flags,
        )
        packets.append(header + payload)
    return packets


def _is_ipv4_literal(host: str) -> bool:
    try:
        socket.inet_aton(host)
        return host.count(".") == 3
    except OSError:
        return False


@dataclass(frozen=True)
class SensorTelemetry:
    """Snapshot of onboard sensor readings sent back from ESP32 over UDP."""

    temperature_c: float | None
    humidity_pct: float | None
    valid: bool
    seq: int
    uptime_ms: int
    received_at: float


def _quantize_centi_value(value: float | None) -> int:
    if value is None:
        return TELEMETRY_INVALID_I16
    scaled = int(round(float(value) * 100.0))
    return max(-32767, min(32767, scaled))


def pack_telemetry_packet(
    temperature_c: float | None,
    humidity_pct: float | None,
    *,
    valid: bool = True,
    seq: int = 0,
    uptime_ms: int = 0,
) -> bytes:
    """Pack a 16-byte ESP32 -> host sensor telemetry packet."""
    is_valid = bool(valid and temperature_c is not None and humidity_pct is not None)
    flags = TELEMETRY_FLAG_AHT20_VALID if is_valid else 0
    temp_centi = _quantize_centi_value(temperature_c) if is_valid else TELEMETRY_INVALID_I16
    hum_centi = _quantize_centi_value(humidity_pct) if is_valid else TELEMETRY_INVALID_I16
    return struct.pack(
        TELEMETRY_FORMAT,
        TELEMETRY_MAGIC,
        TELEMETRY_VERSION,
        flags,
        temp_centi,
        hum_centi,
        int(seq) & 0xFFFF,
        0,
        int(uptime_ms) & 0xFFFFFFFF,
    )


def parse_telemetry_packet(
    data: bytes,
    *,
    received_at: float | None = None,
) -> SensorTelemetry | None:
    """Parse a 16-byte ESP32 -> host telemetry packet; return None if invalid."""
    if len(data) != TELEMETRY_SIZE:
        return None
    magic, version, flags, temp_centi, hum_centi, seq, _reserved, uptime_ms = struct.unpack(
        TELEMETRY_FORMAT, data
    )
    if magic != TELEMETRY_MAGIC or version != TELEMETRY_VERSION:
        return None

    has_aht20 = bool(flags & TELEMETRY_FLAG_AHT20_VALID)
    valid = (
        has_aht20
        and temp_centi != TELEMETRY_INVALID_I16
        and hum_centi != TELEMETRY_INVALID_I16
    )
    temperature_c = (temp_centi / 100.0) if valid else None
    humidity_pct = (hum_centi / 100.0) if valid else None
    ts = time.monotonic() if received_at is None else float(received_at)
    return SensorTelemetry(
        temperature_c=temperature_c,
        humidity_pct=humidity_pct,
        valid=valid,
        seq=seq,
        uptime_ms=uptime_ms,
        received_at=ts,
    )


@dataclass(frozen=True)
class TransportStatus:
    """Snapshot of UDP transport connection and transmission state."""

    host: str
    port: int
    resolved_ip: str | None
    frames_sent: int
    last_frame_id: int
    last_error: str | None


class UdpFrameTransport:
    """Thread-safe UDP/IPv4 frame transmitter supporting mDNS and direct IP."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        *,
        async_resolve: bool = False,
        resolve_ttl_sec: float = 30.0,
        retry_interval_sec: float = 2.0,
        max_send_errors_before_reset: int = 3,
    ) -> None:
        self._lock = threading.Lock()
        self._socket: socket.socket | None = socket.socket(
            socket.AF_INET, socket.SOCK_DGRAM
        )
        self._host = host.strip() or DEFAULT_HOST
        self._port = int(port)
        self._async_resolve = async_resolve
        self._resolve_ttl_sec = resolve_ttl_sec
        self._retry_interval_sec = retry_interval_sec
        self._max_send_errors_before_reset = max(1, int(max_send_errors_before_reset))

        self._resolved_ip: str | None = (
            self._host if _is_ipv4_literal(self._host) else None
        )
        self._last_resolve_time: float = 0.0
        self._resolving: bool = False
        self._frame_id: int = 0
        self._frames_sent: int = 0
        self._last_error: str | None = None
        self._closed: bool = False
        self._has_sent: bool = False
        self._latest_telemetry: SensorTelemetry | None = None
        self._consecutive_send_errors: int = 0

    @property
    def host(self) -> str:
        with self._lock:
            return self._host

    @property
    def port(self) -> int:
        with self._lock:
            return self._port

    @property
    def frame_id(self) -> int:
        """Next frame_id that will be used on send_frame()."""
        with self._lock:
            return self._frame_id

    def set_target(self, host: str, port: int) -> None:
        """Update destination hostname/IP and UDP port."""
        clean_host = host.strip() or DEFAULT_HOST
        clean_port = max(1, min(65535, int(port)))
        with self._lock:
            if clean_host != self._host or clean_port != self._port:
                self._host = clean_host
                self._port = clean_port
                self._resolved_ip = (
                    clean_host if _is_ipv4_literal(clean_host) else None
                )
                self._last_resolve_time = 0.0
                self._last_error = None
                self._consecutive_send_errors = 0

    def get_status(self) -> TransportStatus:
        with self._lock:
            return TransportStatus(
                host=self._host,
                port=self._port,
                resolved_ip=self._resolved_ip,
                frames_sent=self._frames_sent,
                last_frame_id=(self._frame_id - 1) & 0xFFFF
                if self._frames_sent > 0
                else 0,
                last_error=self._last_error,
            )

    def resolve(self, *, clear_on_fail: bool = True) -> str | None:
        """Synchronously resolve the current target host to an IPv4 address."""
        with self._lock:
            host = self._host
            port = self._port

        if _is_ipv4_literal(host):
            with self._lock:
                self._resolved_ip = host
                self._last_resolve_time = time.monotonic()
                self._last_error = None
                self._consecutive_send_errors = 0
            return host

        try:
            infos = socket.getaddrinfo(
                host, port, family=socket.AF_INET, type=socket.SOCK_DGRAM
            )
            ip = str(infos[0][4][0])
            with self._lock:
                if self._host == host:
                    self._resolved_ip = ip
                    self._last_resolve_time = time.monotonic()
                    self._last_error = None
                    self._consecutive_send_errors = 0
            return ip
        except OSError as exc:
            with self._lock:
                if self._host == host:
                    if clear_on_fail:
                        self._resolved_ip = None
                    self._last_resolve_time = time.monotonic()
                    if clear_on_fail or self._resolved_ip is None:
                        self._last_error = f"Host resolve failed ({host}): {exc}"
            return None

    def _trigger_async_resolve(self, host: str, port: int) -> None:
        def _worker() -> None:
            try:
                infos = socket.getaddrinfo(
                    host, port, family=socket.AF_INET, type=socket.SOCK_DGRAM
                )
                ip = str(infos[0][4][0])
                err: str | None = None
            except OSError as exc:
                ip = None
                err = f"Host resolve failed ({host}): {exc}"

            with self._lock:
                self._resolving = False
                if self._host == host:
                    self._last_resolve_time = time.monotonic()
                    if ip is not None:
                        self._resolved_ip = ip
                        self._last_error = None
                        self._consecutive_send_errors = 0
                    elif self._resolved_ip is None:
                        self._last_error = err

        thread = threading.Thread(target=_worker, daemon=True, name="udp-mdns-resolve")
        thread.start()

    def _get_target_address(self) -> tuple[str, int] | None:
        now = time.monotonic()
        with self._lock:
            host = self._host
            port = self._port
            resolved_ip = self._resolved_ip
            last_time = self._last_resolve_time
            resolving = self._resolving

        if _is_ipv4_literal(host):
            return (host, port)

        ttl = self._resolve_ttl_sec if resolved_ip is not None else self._retry_interval_sec
        needs_resolve = resolved_ip is None or (now - last_time) >= ttl

        if needs_resolve:
            if self._async_resolve:
                should_spawn = False
                with self._lock:
                    if not self._resolving and (
                        self._last_resolve_time == 0.0
                        or (now - self._last_resolve_time) >= ttl
                    ):
                        self._resolving = True
                        should_spawn = True
                if should_spawn:
                    self._trigger_async_resolve(host, port)
                if resolved_ip is not None:
                    return (resolved_ip, port)
                return None
            else:
                if resolved_ip is None and last_time > 0.0 and (now - last_time) < self._retry_interval_sec:
                    return None
                ip = self.resolve(clear_on_fail=(resolved_ip is None))
                if ip is not None:
                    return (ip, port)
                return (resolved_ip, port) if resolved_ip is not None else None

        if resolved_ip is None and resolving:
            return None
        return (resolved_ip, port) if resolved_ip is not None else None

    def send_frame(
        self,
        frame: np.ndarray,
        brightness: int = 64,
        flags: int = 0,
    ) -> bool:
        """Encode and send a single 64x32 RGB888 frame as 4 UDP chunk packets.

        Returns True on success, False on resolution or socket errors (never raises
        network errors to callers so GUI/audio loops remain resilient).
        """
        with self._lock:
            if self._closed or self._socket is None:
                self._last_error = "UDP socket is closed"
                return False
            current_frame_id = self._frame_id

        packets = pack_frame_chunks(
            frame=frame,
            frame_id=current_frame_id,
            brightness=brightness,
            flags=flags,
        )

        target = self._get_target_address()
        if target is None:
            with self._lock:
                if self._last_error is None:
                    self._last_error = f"Resolving {self._host}..."
            return False

        with self._lock:
            sock = self._socket
            if self._closed or sock is None:
                self._last_error = "UDP socket is closed"
                return False
            try:
                for packet in packets:
                    sock.sendto(packet, target)
            except OSError as exc:
                self._last_error = f"UDP send error ({target[0]}:{target[1]}): {exc}"
                self._consecutive_send_errors += 1
                if (
                    not _is_ipv4_literal(self._host)
                    and self._consecutive_send_errors >= self._max_send_errors_before_reset
                ):
                    self._resolved_ip = None
                return False

            self._frame_id = (self._frame_id + 1) & 0xFFFF
            self._frames_sent += 1
            self._has_sent = True
            self._consecutive_send_errors = 0
            self._last_error = None
            self._drain_telemetry_locked()
            return True

    def _drain_telemetry_locked(self) -> None:
        sock = self._socket
        if self._closed or sock is None or not self._has_sent:
            return
        prev_timeout = sock.gettimeout() if hasattr(sock, "gettimeout") else None
        try:
            sock.settimeout(0.0)
            while True:
                try:
                    data, _addr = sock.recvfrom(64)
                except (BlockingIOError, TimeoutError, OSError):
                    break
                parsed = parse_telemetry_packet(data)
                if parsed is not None:
                    self._latest_telemetry = parsed
        finally:
            try:
                sock.settimeout(prev_timeout)
            except OSError:
                pass

    def poll_telemetry(self, max_age_sec: float = 10.0) -> SensorTelemetry | None:
        """Drain pending UDP telemetry packets and return the latest reading if fresh."""
        with self._lock:
            self._drain_telemetry_locked()
            return self._get_fresh_telemetry_locked(max_age_sec)

    def get_latest_telemetry(self, max_age_sec: float = 10.0) -> SensorTelemetry | None:
        """Return the latest cached telemetry reading without polling the socket."""
        with self._lock:
            return self._get_fresh_telemetry_locked(max_age_sec)

    def _get_fresh_telemetry_locked(self, max_age_sec: float) -> SensorTelemetry | None:
        latest = self._latest_telemetry
        if latest is None:
            return None
        if max_age_sec > 0.0 and (time.monotonic() - latest.received_at) > max_age_sec:
            return None
        return latest

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._socket is not None:
                try:
                    self._socket.close()
                except OSError:
                    pass
                self._socket = None

    def __enter__(self) -> UdpFrameTransport:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
