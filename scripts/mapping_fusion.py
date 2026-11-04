"""Offline, loosely coupled planar LiDAR/gyro/wheel motion fusion.

The three sensor measurements enter a robust weighted least-squares solve.
Relative-motion variables keep a chain-only pose graph well conditioned;
composing the optimized increments produces the map trajectory. This is not
a tightly coupled inertial SLAM system and does not supply loop closure.
"""
from __future__ import annotations

import math
import struct

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import kron, csr_matrix, eye


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def remap_differential_velocity(speed, yaw_rate, recorded, corrected):
    """Recover wheel velocities from a recorded twist and reapply calibration.

    Encoder positions are centimetres, so wheel radius is not a scale factor.
    Both profiles are needed: changing signs on an already averaged body speed
    alone cannot fix a single reversed encoder.
    """
    for settings in (recorded, corrected):
        if not np.isfinite(settings["track_width"]) or settings["track_width"] <= 0:
            raise ValueError("Differential track width must be positive and finite")
        if any(settings[key] not in (-1., 1.) for key in ("left_feedback_sign", "right_feedback_sign")):
            raise ValueError("Encoder signs must be +1 or -1")
    left = (speed - recorded["track_width"] * yaw_rate / 2) / recorded["left_feedback_sign"]
    right = (speed + recorded["track_width"] * yaw_rate / 2) / recorded["right_feedback_sign"]
    if recorded["swap_wheels"] != corrected["swap_wheels"]:
        left, right = right, left
    left *= corrected["left_feedback_sign"]
    right *= corrected["right_feedback_sign"]
    return (left + right) / 2, (right - left) / corrected["track_width"]


def decode_legacy_frame(raw):
    """Decode the old workspace's exact can_msgs/Frame CDR schema.

    Header, uint32 id, uint8 dlc, uint8[8] data, uint8 err/rtr/eff.
    The caller checks the bag's embedded definition before using this reader.
    Both CDR byte orders and variable-length header frame IDs are supported.
    """
    if bytes(raw[:2]) not in (b"\x00\x01", b"\x00\x00"):
        raise ValueError("Unsupported CAN CDR encapsulation")
    endian = "<" if raw[1] else ">"
    payload = memoryview(raw)[4:]
    if len(payload) < 12:
        raise ValueError("Truncated CAN header")
    length = struct.unpack_from(endian + "I", payload, 8)[0]
    offset = (12 + length + 3) & ~3
    if length < 1 or len(payload) < offset + 16:
        raise ValueError("Truncated CAN frame")
    can_id = struct.unpack_from(endian + "I", payload, offset)[0]
    dlc = payload[offset + 4]
    if dlc > 8:
        raise ValueError("Invalid CAN DLC")
    flags = payload[offset + 13:offset + 16]
    if any(flags):
        return None
    return can_id, bytes(payload[offset + 5:offset + 5 + dlc])


class Samples:
    def __init__(self, samples, origin_ns, max_gap, name):
        if len(samples) < 2:
            raise ValueError(f"Need at least two {name} samples; fusion never falls back to LiDAR-only")
        samples = sorted(samples, key=lambda item: item[0])
        stamps = np.asarray([item[0] for item in samples], dtype=np.int64)
        times = (stamps - origin_ns).astype(float) / 1e9
        self.times, unique = np.unique(times, return_index=True)
        self.values = np.asarray([item[1] for item in samples], dtype=float)[unique]
        self.max_gap, self.name = max_gap, name
        if len(self.times) < 2 or not np.isfinite(self.values).all():
            raise ValueError(f"Invalid {name} samples")

    def interval(self, start, end):
        if start < self.times[0] - self.max_gap or end > self.times[-1] + self.max_gap:
            raise ValueError(f"{self.name} does not cover LiDAR interval [{start:.3f}, {end:.3f}] s")
        left = max(0, np.searchsorted(self.times, start, side="right") - 1)
        right = min(len(self.times) - 1, np.searchsorted(self.times, end, side="left"))
        if np.any(np.diff(self.times[left:right + 1]) > self.max_gap):
            raise ValueError(f"Gap in {self.name} near {start:.3f} s")
        return self.times[(self.times > start) & (self.times < end)]

    def at(self, times):
        return np.interp(times, self.times, self.values)


def preintegrate(scan_stamps, wheel, gyro, config, wheel_yaw=None):
    origin_ns = int(scan_stamps[0])
    maximum_gap = float(config["max_sensor_gap_s"])
    speed = Samples(wheel, origin_ns, maximum_gap, "wheel speed")
    rate = Samples(gyro, origin_ns, maximum_gap, "IMU gyro")
    bias = float(config.get("gyro_bias_radps", 0.0))
    times = (np.asarray(scan_stamps, dtype=np.int64) - origin_ns).astype(float) / 1e9
    # Estimate constant gyro bias only from an actually stationary opening.
    stationary = (rate.times >= 0) & (rate.times <= 1.0)
    wheel_turn = Samples(wheel_yaw, origin_ns, maximum_gap, "wheel yaw rate") if wheel_yaw else None
    if config.get("estimate_stationary_gyro_bias", True) and stationary.sum() >= 5:
        speeds = speed.at(rate.times[stationary])
        opening = rate.values[stationary]
        no_turn = (np.max(np.abs(wheel_turn.at(rate.times[stationary]))) < 0.001 if wheel_turn is not None
                   else not config.get("require_wheel_yaw_for_bias", False))
        if no_turn and np.max(np.abs(speeds)) < 0.02 and np.std(opening) < 0.01:
            bias = float(np.median(opening))
    edges = []
    for start, end in zip(times[:-1], times[1:]):
        knots = np.unique(np.r_[start, speed.interval(start, end), rate.interval(start, end), end])
        dx = dy = yaw = travel = 0.0
        for t0, t1 in zip(knots[:-1], knots[1:]):
            dt = t1 - t0
            v = float(speed.at(np.array([(t0 + t1) / 2]))[0])
            omega = float(rate.at(np.array([(t0 + t1) / 2]))[0]) - bias
            dtheta = omega * dt
            half = dtheta / 2
            length = v * dt * np.sinc(half / np.pi)
            dx += length * math.cos(yaw + half)
            dy += length * math.sin(yaw + half)
            yaw += dtheta
            travel += abs(v) * dt
        edges.append([dx, dy, yaw, end - start, travel])
    return np.asarray(edges), dict(gyro_bias_radps=bias, wheel_samples=len(wheel), imu_samples=len(gyro),
                                  wheel_distance_m=float(sum(edge[4] for edge in edges)))


def fuse_trajectory(stamps, lidar_poses, wheel, gyro, config, wheel_yaw=None):
    edges, report = preintegrate(stamps, wheel, gyro, config, wheel_yaw=wheel_yaw)
    lidar = np.asarray(lidar_poses)
    yaw = np.arctan2(lidar[:, 1, 0], lidar[:, 0, 0])
    change = np.diff(lidar[:, :2, 3], axis=0)
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    measurements = np.column_stack([c * change[:, 0] + s * change[:, 1],
                                    -s * change[:, 0] + c * change[:, 1], wrap(np.diff(yaw))])
    lidar_sigma = np.array([config["lidar_translation_std_m"], config["lidar_translation_std_m"],
                            config["lidar_yaw_std_rad"]])
    wheel_sigma = config["wheel_speed_std_mps"] * edges[:, 3] + config["wheel_slip_fraction"] * edges[:, 4] + 0.003
    gyro_sigma = config["gyro_rate_std_radps"] * edges[:, 3] + 0.001
    if np.any(lidar_sigma <= 0) or np.any(wheel_sigma <= 0) or np.any(gyro_sigma <= 0):
        raise ValueError("Fusion measurement uncertainties must be positive")
    # Wheel displacement is expressed in the initial body frame using gyro
    # rotation. Keep lateral uncertainty larger to account for slip and the
    # shared gyro contribution rather than overcounting this information.
    wheel_cov = np.column_stack([wheel_sigma, wheel_sigma + config["wheel_lateral_std_m"]])
    initial = measurements.copy()
    initial[:, :2] = (measurements[:, :2] / lidar_sigma[:2] ** 2 + edges[:, :2] / wheel_cov ** 2) / (
        1 / lidar_sigma[:2] ** 2 + 1 / wheel_cov ** 2)
    initial[:, 2] += wrap(edges[:, 2] - initial[:, 2]) * (lidar_sigma[2] ** 2 / (lidar_sigma[2] ** 2 + gyro_sigma ** 2))

    def residual(variables):
        motion = variables.reshape(-1, 3)
        lidar_error = motion - measurements
        lidar_error[:, 2] = wrap(lidar_error[:, 2])
        return np.column_stack([lidar_error / lidar_sigma,
                                (motion[:, :2] - edges[:, :2]) / wheel_cov,
                                wrap(motion[:, 2] - edges[:, 2]) / gyro_sigma]).ravel()

    sparsity = kron(eye(len(edges), format="csr"), csr_matrix(np.ones((6, 3))), format="csr")
    fit = least_squares(residual, initial.ravel(), jac_sparsity=sparsity, loss="soft_l1",
                        f_scale=2.0, max_nfev=100, ftol=1e-7, xtol=1e-7, gtol=1e-7)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Sensor fusion failed: {fit.message}")
    fused = lidar.copy()
    state = np.array([0.0, 0.0, 0.0])
    for index, motion in enumerate(np.vstack([np.zeros(3), fit.x.reshape(-1, 3)])):
        if index:
            c, s = math.cos(state[2]), math.sin(state[2])
            state[:2] += [c * motion[0] - s * motion[1], s * motion[0] + c * motion[1]]
            state[2] += motion[2]
        correction = state[2] - yaw[index]
        c, s = math.cos(correction), math.sin(correction)
        fused[index, :3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ lidar[index, :3, :3]
        fused[index, :2, 3] = state[:2]
        if config.get("flat_ground", True):
            c, s = math.cos(state[2]), math.sin(state[2])
            fused[index, :3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            fused[index, 2, 3] = 0.0
    report.update(method="robust planar relative-motion fusion", sensors=["lidar", "wheel_speed", "imu_gyro"],
                  fused_distance_m=float(np.linalg.norm(np.diff(fused[:, :2, 3], axis=0), axis=1).sum()),
                  lidar_wheel_disagreement_rmse_m=float(np.sqrt(np.mean((measurements[:, :2] - edges[:, :2]) ** 2))),
                  lidar_gyro_disagreement_rmse_rad=float(np.sqrt(np.mean(wrap(measurements[:, 2] - edges[:, 2]) ** 2))),
                  optimization_cost=float(fit.cost), uncertainty_config=config)
    return fused, report
