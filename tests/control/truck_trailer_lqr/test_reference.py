from math import atan2
from types import SimpleNamespace as NS

import numpy as np
import pytest
from truck_trailer_lqr.core import TrailerLQR
from truck_trailer_lqr.reference import matching_pair, paired_rows


def yaw(q):
    return atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z)


def pose(x, y, heading):
    return NS(
        position=NS(x=x, y=y),
        orientation=NS(x=0.0, y=0.0, z=np.sin(heading / 2), w=np.cos(heading / 2)),
    )


def messages(speed=0.3, steer=0.04):
    backend = TrailerLQR()
    truck_points, trailer_points = [], []
    header = NS(frame_id="map", stamp=NS(sec=10, nanosec=0))
    curvature = np.tan(steer) / 0.65
    gamma = np.arcsin(
        2.75 * curvature / np.sqrt(1 + (0.28 * curvature) ** 2)
    ) + np.arctan(0.28 * curvature)
    distance = np.arange(10) * 0.05 * np.sign(speed)
    heading = distance * curvature
    x = np.sin(heading) / curvature if curvature else distance
    y = (1 - np.cos(heading)) / curvature if curvature else np.zeros(10)
    for xi, yi, psi1 in zip(x, y, heading):
        psi2 = psi1 - gamma
        truck_points.append(
            NS(pose=pose(xi, yi, psi1), longitudinal_velocity_mps=speed)
        )
        x2 = xi - 0.28 * np.cos(psi1) - 2.75 * np.cos(psi2)
        y2 = yi - 0.28 * np.sin(psi1) - 2.75 * np.sin(psi2)
        trailer_points.append(NS(header=header, pose=pose(x2, y2, psi2)))
    return (
        NS(header=header, points=truck_points),
        NS(header=header, poses=trailer_points),
        backend,
    )


@pytest.mark.parametrize("speed", [-0.3, 0.3])
@pytest.mark.parametrize("steer", [-0.08, 0.0, 0.08])
def test_pair_reference_uses_trailer_pose_and_signed_truck_feedforward(speed, steer):
    truck, trailer, backend = messages(speed, steer)
    rows = paired_rows(truck, trailer, backend, yaw)
    np.testing.assert_allclose(rows[:, 7], steer, atol=1e-6)
    np.testing.assert_allclose(rows[:, 6], speed)
    np.testing.assert_allclose(rows[:, 8], np.sign(speed))
    assert np.max(np.abs(rows[:, 2] - rows[:, 5])) > 0.01 or steer == 0.0
    assert rows[0, 3] == pytest.approx(trailer.poses[0].pose.position.x)


@pytest.mark.parametrize("kind", ["stamp", "frame", "count"])
def test_pair_identity_checks(kind):
    truck, trailer, backend = messages()
    trailer.header = NS(frame_id="map", stamp=NS(sec=10, nanosec=0))
    if kind == "stamp":
        trailer.header.stamp.sec += 1
    if kind == "frame":
        trailer.header.frame_id = "odom"
    if kind == "count":
        trailer.poses.pop()
    assert not matching_pair(truck, trailer)
    with pytest.raises(ValueError, match="identical frame"):
        paired_rows(truck, trailer, backend, yaw)


def test_foreign_front_hitch_geometry_rejected():
    truck, trailer, backend = messages()
    trailer.poses[0].pose.position.x += 0.56
    with pytest.raises(ValueError, match="rearward-hitch geometry"):
        paired_rows(truck, trailer, backend, yaw)


def test_bad_pose_frame_and_nonfinite_reference_rejected():
    truck, trailer, backend = messages()
    trailer.poses[0].header = NS(frame_id="odom")
    with pytest.raises(ValueError, match="pose frame"):
        paired_rows(truck, trailer, backend, yaw)
    trailer.poses[0].header = truck.header
    truck.points[0].pose.position.x = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        paired_rows(truck, trailer, backend, yaw)


def test_excessive_planned_articulation_rejected_before_execution():
    truck, trailer, backend = messages()
    trailer.poses[0].pose.orientation = pose(0, 0, -np.deg2rad(81)).orientation
    with pytest.raises(ValueError, match="planned articulation"):
        paired_rows(truck, trailer, backend, yaw)
