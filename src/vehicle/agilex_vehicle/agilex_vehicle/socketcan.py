"""Minimal SocketCAN bus using Python's built-in ``socket.AF_CAN``.

This replaces the C++ ros2socketcan bridge and the ``can_msgs`` package the old
stack needed: the vehicle node talks to the kernel CAN interface directly, so
there is one process and no CAN topics in between.
"""

from __future__ import annotations

import socket
import struct

# struct can_frame: u32 can_id, u8 len, 3 pad bytes, u8 data[8]
_CAN_FRAME = struct.Struct("=IB3x8s")
_EFF_FLAG = 0x80000000
_RTR_FLAG = 0x40000000
_ERR_FLAG = 0x20000000


class SocketCanBus:
    """Raw CAN socket bound to one interface (e.g. ``can0``)."""

    def __init__(self, interface: str, recv_timeout_s: float = 0.5) -> None:
        self.interface = interface
        self._sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            self._sock.bind((interface,))
        except OSError:
            self._sock.close()
            raise
        self._sock.settimeout(recv_timeout_s)

    def send(self, can_id: int, data: bytes) -> None:
        if len(data) > 8:
            raise ValueError(f"CAN payload too long: {len(data)} bytes")
        self._sock.send(_CAN_FRAME.pack(can_id, len(data), data.ljust(8, b"\x00")))

    def recv(self) -> tuple[int, bytes] | None:
        """Next standard data frame as (id, payload), or None on timeout.

        Extended, remote and error frames are skipped; the Hunter uses none.
        """
        try:
            raw = self._sock.recv(_CAN_FRAME.size)
        except socket.timeout:
            return None
        can_id, length, data = _CAN_FRAME.unpack(raw)
        if can_id & (_EFF_FLAG | _RTR_FLAG | _ERR_FLAG):
            return None
        return can_id, data[:length]

    def close(self) -> None:
        self._sock.close()
