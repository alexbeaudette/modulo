"""Tests for trajectory-to-PathReference conversion helpers."""

import pytest

from four_state_mpc_controller.path_conversion import (
    TrajectoryPoint2D,
    build_path_reference,
    cumulative_station,
    direction_profile,
    nearest_velocity_reference,
    segment_labels,
)


def test_cumulative_station_rejects_duplicate_points():
    points = [
        TrajectoryPoint2D(0.0, 0.0, 0.0, 1.0),
        TrajectoryPoint2D(0.0, 0.0, 0.0, 1.0),
    ]

    with pytest.raises(ValueError, match="strictly increasing"):
        cumulative_station(points)


def test_reverse_direction_profile_uses_negative_sign():
    points = [
        TrajectoryPoint2D(0.0, 0.0, 0.0, -1.0),
        TrajectoryPoint2D(-1.0, 0.0, 0.0, -1.0),
    ]

    assert direction_profile(points).tolist() == [-1.0, -1.0]


def test_nearest_velocity_reference_uses_signed_velocity():
    points = [
        TrajectoryPoint2D(0.0, 0.0, 0.0, 0.0),
        TrajectoryPoint2D(-1.0, 0.0, 0.0, -0.5),
    ]

    assert nearest_velocity_reference(points, 0) == -0.5


def test_build_path_reference_adds_curvature_and_labels():
    points = [
        TrajectoryPoint2D(0.0, 0.0, 0.0, 1.0),
        TrajectoryPoint2D(1.0, 0.0, 0.0, 1.0),
        TrajectoryPoint2D(2.0, 0.0, 0.0, -1.0),
    ]

    path = build_path_reference(points)

    assert path.x.tolist() == [0.0, 1.0, 2.0]
    assert path.kappa.tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert path.label.tolist() == [1.0, 1.0, 2.0]


def test_segment_labels_increment_on_direction_change():
    assert segment_labels(direction_profile([
        TrajectoryPoint2D(0.0, 0.0, 0.0, 1.0),
        TrajectoryPoint2D(1.0, 0.0, 0.0, -1.0),
        TrajectoryPoint2D(2.0, 0.0, 0.0, -1.0),
    ])).tolist() == [1.0, 2.0, 2.0]


def test_planned_hitch_angles_are_truck_minus_trailer_yaw_wrapped():
    from four_state_mpc_controller.path_conversion import planned_hitch_angles

    truck = [TrajectoryPoint2D(0.0, 0.0, 3.0, 1.0), TrajectoryPoint2D(1.0, 0.0, 0.5, 1.0)]
    trailer = [TrajectoryPoint2D(-3.0, 0.0, -3.0, 1.0), TrajectoryPoint2D(-2.0, 0.0, 0.2, 1.0)]
    gamma = planned_hitch_angles(truck, trailer)
    assert gamma[0] == pytest.approx(6.0 - 2 * 3.141592653589793)
    assert gamma[1] == pytest.approx(0.3)


def test_build_path_reference_carries_the_planned_hitch_angle():
    points = [TrajectoryPoint2D(float(i), 0.0, 0.0, 1.0) for i in range(3)]
    path = build_path_reference(points, gamma=[0.1, 0.2, 0.3])
    assert list(path.gamma) == pytest.approx([0.1, 0.2, 0.3])
    assert build_path_reference(points).gamma is None
