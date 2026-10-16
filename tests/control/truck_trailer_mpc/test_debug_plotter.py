from types import SimpleNamespace

import pytest

from truck_trailer_mpc.debug_plotter import (
    build_sample,
    planner_trajectory_key,
    planner_trajectory_snapshot,
    yaw_from_quaternion,
)
def test_yaw_from_quaternion():
    quaternion = SimpleNamespace(x=0.0, y=0.0, z=2 ** -0.5, w=2 ** -0.5)
    assert yaw_from_quaternion(quaternion) == pytest.approx(0.5 * 3.141592653589793)


def test_build_sample_uses_exact_controller_state_and_reference():
    quaternion = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
    pose = SimpleNamespace(
        position=SimpleNamespace(x=10.0, y=20.0), orientation=quaternion
    )
    odometry = SimpleNamespace(
        pose=SimpleNamespace(pose=pose),
        twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0.8))),
    )
    trajectory = SimpleNamespace(
        points=[
            SimpleNamespace(pose=pose, longitudinal_velocity_mps=0.5),
            SimpleNamespace(pose=pose, longitudinal_velocity_mps=-1.2),
        ]
    )
    longitudinal = SimpleNamespace(velocity=-1.0, acceleration=-0.2, jerk=0.1)
    control = SimpleNamespace(
        lateral=SimpleNamespace(steering_tire_angle=0.2), longitudinal=longitudinal
    )
    diagnostic = SimpleNamespace(
        data=[1.0, 1.1, 2.0, 2.2, 0.3, 0.25, -0.1, -0.15,
              0.2236, 1.0, 0.05, -12.0, 25.0, -0.8, 0.2, 1.0, 2.5]
    )

    row = build_sample(
        now_s=12.0,
        start_s=10.0,
        odometry=odometry,
        trailer_state=SimpleNamespace(),
        steering_report=SimpleNamespace(steering_tire_angle=0.15),
        truck_trajectory=trajectory,
        trailer_path=SimpleNamespace(),
        mpc_control=control,
        control_mode=SimpleNamespace(mode=1),
        diagnostic_data=diagnostic,
    )

    assert row["state_x2_m"] == 1.0
    assert row["ref_gamma_rad"] == -0.15
    assert row["reference_velocity_mps"] == -1.2
    assert row["model_velocity_mps"] == -0.8
    assert row["remaining_segment_m"] == 2.5
    assert row["solver_iterations"] == 25.0
    assert row["control_mode"] == 1.0


def test_planner_trajectory_snapshot_keeps_complete_synchronized_plan():
    stamp = SimpleNamespace(sec=12, nanosec=34)
    header = SimpleNamespace(frame_id="map", stamp=stamp)
    truck_points = [
        SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x, y=x + 1.0)))
        for x in (0.0, 1.0, 2.0)
    ]
    trailer_poses = [
        SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x, y=x - 1.0)))
        for x in (0.0, 1.0, 2.0)
    ]
    truck = SimpleNamespace(header=header, points=truck_points)
    trailer = SimpleNamespace(header=header, poses=trailer_poses)

    snapshot = planner_trajectory_snapshot(truck, trailer)

    assert snapshot["truck_x_m"] == [0.0, 1.0, 2.0]
    assert snapshot["trailer_y_m"] == [-1.0, 0.0, 1.0]
    assert len(planner_trajectory_key(snapshot)) == 12


def test_planner_trajectory_key_deduplicates_republished_coordinates():
    first = {
        "truck_x_m": [0.0, 1.0], "truck_y_m": [2.0, 3.0],
        "trailer_x_m": [4.0, 5.0], "trailer_y_m": [6.0, 7.0],
        "stamp_sec": 1, "stamp_nanosec": 0, "frame_id": "map",
    }
    republished = {**first, "stamp_sec": 2}

    assert planner_trajectory_key(first) == planner_trajectory_key(republished)


def test_native_diagnostic_columns_render_without_external_control_chain(tmp_path):
    from truck_trailer_mpc.debug_plotter import CSV_FIELDS, render_plots

    rows = [{name: 0.0 for name in CSV_FIELDS}]
    produced = render_plots(rows, None, None, tmp_path)
    assert "04_control_actions.png" in produced
    assert "05_control_mode.png" in produced
    assert all((tmp_path / name).is_file() for name in produced)
