"""WitMotion WT905 serial protocol (the standard 11-byte 0x55 packets).

Each packet is ``0x55, type, 8 data bytes, checksum`` where the checksum is the
low byte of the sum of the first 10 bytes and the data are little-endian int16.
No ROS here, so the parser is unit-testable. This replaces the Qt5-based
witmotion_ros driver.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

HEADER = 0x55
PACKET_LEN = 11
TYPE_ACCEL = 0x51
TYPE_GYRO = 0x52
TYPE_ANGLE = 0x53
TYPE_QUATERNION = 0x59

GRAVITY = 9.80665


@dataclass
class ImuSample:
    """Latest values; None until the corresponding packet has been seen."""

    accel: tuple[float, float, float] | None = None  # m/s^2
    gyro: tuple[float, float, float] | None = None  # rad/s
    euler: tuple[float, float, float] | None = None  # roll, pitch, yaw [rad]
    quaternion: tuple[float, float, float, float] | None = None  # x, y, z, w
    types_seen: set[int] = field(default_factory=set)


def checksum_ok(packet: bytes) -> bool:
    return len(packet) == PACKET_LEN and (sum(packet[:10]) & 0xFF) == packet[10]


def apply_packet(packet: bytes, sample: ImuSample) -> int | None:
    """Decode one valid packet into ``sample``. Returns its type, or None."""
    if not checksum_ok(packet) or packet[0] != HEADER:
        return None
    kind = packet[1]
    v = struct.unpack_from("<hhhh", packet, 2)
    if kind == TYPE_ACCEL:
        sample.accel = tuple(x / 32768.0 * 16.0 * GRAVITY for x in v[:3])
    elif kind == TYPE_GYRO:
        sample.gyro = tuple(math.radians(x / 32768.0 * 2000.0) for x in v[:3])
    elif kind == TYPE_ANGLE:
        sample.euler = tuple(math.radians(x / 32768.0 * 180.0) for x in v[:3])
    elif kind == TYPE_QUATERNION:
        w, x, y, z = (q / 32768.0 for q in v)
        sample.quaternion = (x, y, z, w)
    else:
        return kind  # valid but unused (temperature, magnetometer, ...)
    sample.types_seen.add(kind)
    return kind


class PacketParser:
    """Splits a byte stream into checksum-valid packets, resyncing on garbage."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self._buffer.extend(data)
        packets: list[bytes] = []
        while True:
            start = self._buffer.find(HEADER)
            if start < 0:
                self._buffer.clear()
                break
            if start:
                del self._buffer[:start]
            if len(self._buffer) < PACKET_LEN:
                break
            candidate = bytes(self._buffer[:PACKET_LEN])
            if checksum_ok(candidate):
                packets.append(candidate)
                del self._buffer[:PACKET_LEN]
            else:
                del self._buffer[0]  # false header: resync on the next 0x55
        return packets


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def make_packet(kind: int, values: tuple[int, int, int, int]) -> bytes:
    """Build a valid packet (used by the tests and handy for debugging)."""
    body = bytes([HEADER, kind]) + struct.pack("<hhhh", *values)
    return body + bytes([sum(body) & 0xFF])
