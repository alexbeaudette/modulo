"""Tests for combining truck speed references with trailer path poses."""

from types import SimpleNamespace

import pytest

from four_state_mpc_controller.node import (
    FourStateMpcControllerNode,
    make_tracking_diagnostic,
)


def _pose(x: float, y: float, yaw: float):
    return SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=x, y=y),
            orientation=SimpleNamespace(yaw=yaw),
        )
    )


def _trajectory(frame_id: str = "map", stamp: int = 1):
    return SimpleNamespace(
        header=SimpleNamespace(frame_id=frame_id, stamp=stamp),
        points=[
            SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=0.0, y=0.0),
                    orientation=SimpleNamespace(yaw=0.0),
                ),
                longitudinal_velocity_mps=1.0,
            ),
            SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=1.0, y=0.0),
                    orientation=SimpleNamespace(yaw=0.0),
                ),
                longitudinal_velocity_mps=-1.0,
            ),
        ],
    )


def _adapter_without_ros():
    adapter = object.__new__(FourStateMpcControllerNode)
    adapter._yaw_from_quaternion = lambda quaternion: quaternion.yaw
    return adapter


def test_trailer_reference_uses_trailer_pose_and_truck_speed():
    trailer_path = SimpleNamespace(
        header=SimpleNamespace(frame_id="map", stamp=1),
        poses=[_pose(-4.0, 0.0, 0.1), _pose(-3.0, 0.2, 0.2)],
    )

    points = _adapter_without_ros()._trailer_trajectory_points_from_messages(
        _trajectory(), trailer_path
    )

    assert [(point.x, point.y, point.yaw) for point in points] == [
        (-4.0, 0.0, 0.1),
        (-3.0, 0.2, 0.2),
    ]
    assert [point.longitudinal_velocity_mps for point in points] == [1.0, -1.0]


def test_trailer_reference_rejects_unsynchronized_messages():
    trailer_path = SimpleNamespace(
        header=SimpleNamespace(frame_id="map", stamp=2),
        poses=[_pose(-4.0, 0.0, 0.1), _pose(-3.0, 0.2, 0.2)],
    )

    with pytest.raises(ValueError, match="timestamps do not match"):
        _adapter_without_ros()._trailer_trajectory_points_from_messages(
            _trajectory(), trailer_path
        )


def test_tracking_diagnostic_identifies_likely_tracking_limiters():
    diagnostic = make_tracking_diagnostic(
        tracking_error_m=1.2,
        planned_speed_mps=-1.0,
        commanded_speed_mps=1.0,
        current_steering_rad=0.40,
        commanded_steering_rad=0.436332,
        steering_limit_rad=0.436332,
        steering_rate_limit_step_rad=0.017453,
        saturation_margin_rad=0.01,
    )

    assert diagnostic.tracking_error_m == 1.2
    assert diagnostic.steering_saturated
    assert diagnostic.steering_rate_limited
    assert diagnostic.speed_direction_mismatch
