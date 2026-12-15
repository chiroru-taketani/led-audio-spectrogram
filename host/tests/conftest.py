"""Shared pytest fixtures, including real/sandbox-safe UDP loopback support."""

from __future__ import annotations

import errno
import queue
import socket
from typing import Iterator

import pytest


def _can_send_udp_loopback() -> bool:
    """Return True if the OS/sandbox permits AF_INET UDP sendto on 127.0.0.1."""
    recv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        recv.bind(("127.0.0.1", 0))
        addr = recv.getsockname()
        send.sendto(b"probe", addr)
        return True
    except PermissionError:
        return False
    except OSError as exc:
        if exc.errno in (errno.EPERM, errno.EACCES):
            return False
        raise
    finally:
        send.close()
        recv.close()


class _InProcessUdpRouter:
    """Minimal in-process UDP port table used only when sandbox blocks AF_INET sendto."""

    def __init__(self) -> None:
        self._next_port = 40000
        self._queues: dict[tuple[str, int], queue.Queue[tuple[bytes, tuple[str, int]]]] = {}

    def bind(self, host: str, port: int) -> tuple[str, int]:
        if port == 0:
            port = self._next_port
            self._next_port += 1
        addr = (host, port)
        self._queues[addr] = queue.Queue()
        return addr

    def unbind(self, addr: tuple[str, int] | None) -> None:
        if addr is not None:
            self._queues.pop(addr, None)

    def sendto(
        self,
        data: bytes,
        target: tuple[str, int],
        src: tuple[str, int],
    ) -> int:
        q = self._queues.get(target)
        if q is not None:
            q.put((bytes(data), src))
        return len(data)

    def recvfrom(
        self,
        addr: tuple[str, int],
        bufsize: int,
        timeout: float | None,
    ) -> tuple[bytes, tuple[str, int]]:
        q = self._queues[addr]
        try:
            data, src = q.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError("timed out") from exc
        return data[:bufsize], src


class _InProcessUdpSocket:
    def __init__(self, router: _InProcessUdpRouter) -> None:
        self._router = router
        self._addr: tuple[str, int] | None = None
        self._timeout: float | None = None
        self._closed = False

    def bind(self, address: tuple[str, int]) -> None:
        host, port = address
        self._addr = self._router.bind(host, port)

    def getsockname(self) -> tuple[str, int]:
        if self._addr is None:
            self._addr = self._router.bind("127.0.0.1", 0)
        return self._addr

    def gettimeout(self) -> float | None:
        return self._timeout

    def settimeout(self, timeout: float | None) -> None:
        self._timeout = timeout

    def sendto(self, data: bytes, address: tuple[str, int]) -> int:
        if self._closed:
            raise OSError(errno.EBADF, "Bad file descriptor")
        src = self._addr or self.getsockname()
        return self._router.sendto(data, address, src)

    def recvfrom(self, bufsize: int) -> tuple[bytes, tuple[str, int]]:
        if self._closed or self._addr is None:
            raise OSError(errno.EBADF, "Bad file descriptor")
        return self._router.recvfrom(self._addr, bufsize, self._timeout)

    def close(self) -> None:
        self._closed = True
        self._router.unbind(self._addr)
        self._addr = None


@pytest.fixture
def udp_loopback(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[object, int]]:
    """Provide a (recv_sock, port) UDP loopback endpoint on 127.0.0.1.

    Uses real kernel AF_INET UDP sockets whenever permitted, and transparently
    falls back to an in-process UDP router only if the execution sandbox denies
    AF_INET sendto with EPERM.
    """
    if _can_send_udp_loopback():
        recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        recv_sock.bind(("127.0.0.1", 0))
        recv_sock.settimeout(2.0)
        _, port = recv_sock.getsockname()
        try:
            yield recv_sock, port
        finally:
            recv_sock.close()
        return

    router = _InProcessUdpRouter()
    real_socket = socket.socket

    def _socket_factory(
        family: int = socket.AF_INET,
        type_: int = socket.SOCK_STREAM,
        proto: int = 0,
        fileno: int | None = None,
    ) -> object:
        if family == socket.AF_INET and type_ == socket.SOCK_DGRAM and fileno is None:
            return _InProcessUdpSocket(router)
        return real_socket(family, type_, proto, fileno)

    monkeypatch.setattr(socket, "socket", _socket_factory)
    recv_sock = _InProcessUdpSocket(router)
    recv_sock.bind(("127.0.0.1", 0))
    recv_sock.settimeout(2.0)
    _, port = recv_sock.getsockname()
    try:
        yield recv_sock, port
    finally:
        recv_sock.close()
