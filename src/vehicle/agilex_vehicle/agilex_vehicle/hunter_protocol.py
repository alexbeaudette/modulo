"""AgileX Hunter 2.0 CAN protocol: frame IDs, encoding and decoding.

No ROS and no sockets here, so the byte layout can be unit-tested without the
robot. The calibration constants are the ones measured on this robot on
2026-07-01 (see ``Calibration``); they are applied symmetrically, to the
feedback (raw -> SI) and to the commands (SI -> raw), so a commanded speed or
tire angle is executed 1:1.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

# Chassis -> host
ID_SYSTEM_STATE = 0x211  # byte 1: chassis control mode
ID_MOTION_STATE = 0x221  # bytes 0-1: speed, bytes 6-7: steering (int16, big endian)

# Host -> chassis
ID_MOTION_COMMAND = 0x111  # bytes 0-1: speed, bytes 6-7: steering (int16, big endian)
ID_CONTROL_MODE = 0x421  # byte 0 = 0x01: enter CAN command mode
ID_BRAKE = 0x131  # byte 0 = 0x00: release the brake
ID_CLEAR_ERRORS = 0x441  # byte 0 = 0x00: clear all error flags

# Chassis control mode, byte 1 of ID_SYSTEM_STATE
MODE_STANDBY = 0x00  # e-stops released, not yet in CAN control
MODE_CAN = 0x01  # accepting ID_MOTION_COMMAND
MODE_REMOTE = 0x02  # RC transmitter has control
MODE_DISENGAGED = 0x03  # at least one e-stop is engaged

MODE_NAMES = {
    MODE_STANDBY: "STANDBY",
    MODE_CAN: "CAN_CONTROL",
    MODE_REMOTE: "REMOTE",
    MODE_DISENGAGED: "DISENGAGED (e-stop)",
}

# Hardware limits of the raw fields.
RAW_SPEED_HW_MAX = 1500


@dataclass(frozen=True)
class Calibration:
    """Raw-unit calibration and command limits.

    speed_scale: the CAN speed field is NOT mm/s. Calibrated against NDT
        distance on tape-measured straight drives: true m/s = raw / 1000 * 1.804.
    steer_scale: raw steering calibration on the original 0.65 m reference
        bicycle. Steering is converted through curvature to the shared 0.65 m
        planner/controller model, preserving the measured radius exactly.
    steering_reference_wheelbase: calibration basis, not vehicle geometry.
    max_steer_raw: the physical steering lock (about 637 raw units).
    """

    speed_scale: float = 1.804
    steer_scale: float = 0.657
    wheel_base: float = 0.65
    steering_reference_wheelbase: float = 0.65
    max_speed_mps: float = 0.5
    max_steer_raw: int = 640
    max_reverse_speed_mps: float | None = None

    def __post_init__(self):
        if self.max_reverse_speed_mps is None:
            object.__setattr__(self, "max_reverse_speed_mps", self.max_speed_mps)
        if any(not math.isfinite(v) or v <= 0 for v in (self.max_speed_mps, self.max_reverse_speed_mps)):
            raise ValueError("Speed limits must be finite and positive")

    @property
    def max_speed_raw(self) -> int:
        return min(int(max(self.max_speed_mps, self.max_reverse_speed_mps) * 1000.0 / self.speed_scale), RAW_SPEED_HW_MAX)

    @property
    def max_steer_rad(self) -> float:
        return self.steering_from_raw(self.max_steer_raw)

    def steering_from_raw(self, raw: int) -> float:
        reference_angle = raw / 1000.0 * self.steer_scale
        return math.atan(self.wheel_base / self.steering_reference_wheelbase * math.tan(reference_angle))

    def steering_to_raw(self, angle: float) -> int:
        angle = max(-self.max_steer_rad, min(self.max_steer_rad, angle))
        reference_angle = math.atan(self.steering_reference_wheelbase / self.wheel_base * math.tan(angle))
        return int(reference_angle * 1000.0 / self.steer_scale)


def _int16_be(data: bytes, offset: int) -> int:
    return struct.unpack_from(">h", data, offset)[0]


def encode_motion_command(speed_mps: float, steer_rad: float, cal: Calibration) -> bytes:
    """8-byte payload of ID_MOTION_COMMAND for a signed speed and tire angle.

    Non-finite inputs encode as a stop with straight wheels.
    """
    if not math.isfinite(speed_mps):
        speed_mps = 0.0
    if not math.isfinite(steer_rad):
        steer_rad = 0.0
    speed_mps = max(-cal.max_reverse_speed_mps, min(cal.max_speed_mps, speed_mps))
    speed_raw = int(speed_mps * 1000.0 / cal.speed_scale)  # truncates toward zero
    speed_raw = max(-cal.max_speed_raw, min(cal.max_speed_raw, speed_raw))
    steer_raw = cal.steering_to_raw(steer_rad)
    steer_raw = max(-cal.max_steer_raw, min(cal.max_steer_raw, steer_raw))
    return struct.pack(">hhhh", speed_raw, 0, 0, steer_raw)


def decode_motion_state(data: bytes, cal: Calibration) -> tuple[float, float]:
    """(speed m/s, tire angle rad) from an ID_MOTION_STATE payload."""
    speed = _int16_be(data, 0) / 1000.0 * cal.speed_scale
    steer = cal.steering_from_raw(_int16_be(data, 6))
    return speed, steer


def decode_system_state(data: bytes) -> int:
    """Chassis control mode from an ID_SYSTEM_STATE payload."""
    return int(data[1])


def heading_rate(speed_mps: float, steer_rad: float, cal: Calibration) -> float:
    """Kinematic yaw rate [rad/s] from speed and tire angle."""
    return speed_mps * math.tan(steer_rad) / cal.wheel_base


# Single-byte setup frames, exactly as the calibrated canbridge sent them.
CLEAR_ERRORS = (ID_CLEAR_ERRORS, bytes([0x00]))
ENTER_CAN_MODE = (ID_CONTROL_MODE, bytes([0x01]))
RELEASE_BRAKE = (ID_BRAKE, bytes([0x00]))
