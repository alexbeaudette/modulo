"""RoboSense Airy MSOP/DIFOP packet decoder.

Implements the Airy 1248-byte UDP packet format and calibration/point
projection needed to publish XYZI clouds. Supported Airy channel modes are
48 and 96 channels.
"""

from __future__ import annotations

import math

import numpy as np


MSOP_ID = b"\x55\xaa\x05\x5a"
DIFOP_ID = b"\xa5\xff\x00\x5a\x11\x11\x55\x55"
PACKET_SIZE = 1248
MSOP_HEADER_SIZE = 42
BLOCK_SIZE = 148
BLOCK_COUNT = 8
BLOCK_ID = b"\xff\xee"
BLOCK_DURATION = 111.080e-6
DISTANCE_RESOLUTION = 0.005
DISTANCE_DTYPE = np.dtype([("distance", ">u2"), ("intensity", "u1")])
POINT_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")])

_FIRES_96_US = np.repeat(
    np.array([0.0, 7.616, 16.184, 24.752, 33.320, 42.840, 52.360, 61.880, 71.400, 79.968, 88.536, 97.104]),
    8,
)
_FIRES_48_US = np.repeat(_FIRES_96_US[::8], 4)


class AiryDecoder:
    def __init__(self, min_distance: float = 0.2, max_distance: float = 150.0) -> None:
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.vert_angles: np.ndarray | None = None
        self.horiz_angles: np.ndarray | None = None
        self.user_rings: np.ndarray | None = None
        self.rpm = 600
        self.fov_start = 0
        self.fov_end = 36000

    @property
    def calibrated(self) -> bool:
        return self.vert_angles is not None

    def process_difop(self, packet: bytes) -> bool:
        if len(packet) != PACKET_SIZE or not packet.startswith(DIFOP_ID):
            return False
        rpm = int.from_bytes(packet[8:10], "big")
        if rpm > 0:
            self.rpm = rpm
        self.fov_start = int.from_bytes(packet[32:34], "big")
        self.fov_end = int.from_bytes(packet[34:36], "big")

        vertical = []
        horizontal = []
        vert_offset = 468
        horiz_offset = vert_offset + 96 * 3
        for idx in range(96):
            sign = packet[vert_offset + idx * 3]
            value = int.from_bytes(packet[vert_offset + idx * 3 + 1:vert_offset + idx * 3 + 3], "big")
            hsign = packet[horiz_offset + idx * 3]
            hvalue = int.from_bytes(packet[horiz_offset + idx * 3 + 1:horiz_offset + idx * 3 + 3], "big")
            if sign == 0xFF or hsign == 0xFF:
                return False
            vangle = -value if sign else value
            hangle = -hvalue if hsign else hvalue
            if not (-9000 <= vangle < 18000 and -9000 <= hangle < 18000):
                return False
            vertical.append(vangle)
            horizontal.append(hangle)

        self.vert_angles = np.asarray(vertical, dtype=np.float32) / 100.0
        self.horiz_angles = np.asarray(horizontal, dtype=np.float32) / 100.0
        self.user_rings = np.asarray(
            [sum(other < angle for other in vertical) for angle in vertical], dtype=np.uint16
        )
        return True

    def decode_msop(self, packet: bytes):
        """Yield (azimuth, XYZI points) for each valid block in a packet."""
        if len(packet) != PACKET_SIZE or not packet.startswith(MSOP_ID):
            return
        if packet[16] != 0:
            return
        mode = packet[32]
        if mode not in (1, 2) or not self.calibrated:
            return

        firing_us = _FIRES_48_US if mode == 1 else _FIRES_96_US
        firing_fraction = firing_us / (BLOCK_DURATION * 1e6)
        dual = packet[17] == 0x03
        group_size = 4 if dual and mode == 2 else (2 if dual or mode == 2 else 1)
        rps = max(1.0, self.rpm / 60.0)
        default_az_diff = round(36000 * rps * BLOCK_DURATION)
        fov_range = (
            self.fov_end - self.fov_start
            if self.fov_start < self.fov_end
            else self.fov_end + 36000 - self.fov_start
        )
        blind_range = max(0, 36000 - fov_range)
        blind_time = blind_range / (36000.0 * rps)

        block_azimuths = []
        for block_index in range(BLOCK_COUNT):
            offset = MSOP_HEADER_SIZE + block_index * BLOCK_SIZE
            if packet[offset:offset + 2] != BLOCK_ID:
                return
            block_azimuths.append(int.from_bytes(packet[offset + 2:offset + 4], "big"))

        group_offsets = {}
        elapsed = 0.0
        for first in range(0, BLOCK_COUNT, group_size):
            target = first + group_size
            if target < BLOCK_COUNT:
                az_diff = (block_azimuths[target] - block_azimuths[first]) % 36000
            else:
                az_diff = default_az_diff
            time_delta = BLOCK_DURATION
            if az_diff > 100:
                az_diff = default_az_diff
                time_delta = blind_time
            for idx in range(first, min(first + group_size, BLOCK_COUNT)):
                group_offsets[idx] = (az_diff, elapsed)
            elapsed += time_delta

        # Decode all eight blocks together. Repeating the numpy/trigonometry
        # setup per 48-point block dominated CPU at the Airy's packet rate.
        # Keep per-block yields and point order for the existing frame builder.
        channels = np.ndarray((BLOCK_COUNT, 48), dtype=DISTANCE_DTYPE, buffer=packet,
                              offset=MSOP_HEADER_SIZE + 4, strides=(BLOCK_SIZE, 3))
        distances = (channels["distance"] & 0x3FFF).astype(np.float32) * DISTANCE_RESOLUTION
        offsets = np.zeros(BLOCK_COUNT, dtype=np.int32) if mode == 1 else (np.arange(BLOCK_COUNT) % 2) * 48
        ids = np.arange(48)[None, :] + offsets[:, None]
        differences = np.asarray([group_offsets[i][0] for i in range(BLOCK_COUNT)])[:, None]
        horizontal = np.asarray(block_azimuths)[:, None] + (differences * firing_fraction[ids]).astype(np.int32)
        # MSOP azimuths and the SDK's DIFOP angle correction are hundredths
        # of a degree. horiz_angles is stored in degrees after DIFOP parsing.
        horizontal_corrected = (horizontal + np.rint(self.horiz_angles[ids] * 100).astype(np.int32)) % 36000
        valid = (distances >= self.min_distance) & (distances <= self.max_distance) & (distances > 0)
        vert_rad = np.deg2rad(self.vert_angles[ids])
        horiz_rad = np.deg2rad(horizontal_corrected / 100.0)
        raw_horiz_rad = np.deg2rad((horizontal % 36000.0) / 100.0)
        lens_xy = math.hypot(0.0108, 0.00375)
        points = np.empty((BLOCK_COUNT, 48), dtype=POINT_DTYPE)
        points["x"] = distances * np.cos(vert_rad) * np.cos(horiz_rad) + lens_xy * np.cos(raw_horiz_rad)
        points["y"] = -distances * np.cos(vert_rad) * np.sin(horiz_rad) - lens_xy * np.sin(raw_horiz_rad)
        points["z"] = distances * np.sin(vert_rad) + 0.06056
        points["intensity"] = channels["intensity"].astype(np.float32)
        for index, azimuth in enumerate(block_azimuths):
            yield azimuth, points[index, valid[index]]
