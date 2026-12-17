"""Failure diagnostics and final publication guards with real ROS messages."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

from agilex_msgs.msg import SteeringReport, TrailerState, Trajectory, TrajectoryPoint
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from thesis_controllers.backend import ControlResult
from thesis_controllers.node import ThesisControllerNode


@pytest.fixture
def node():
    rclpy.init()
    n = ThesisControllerNode("thesis_new_mpc")
    truck, trailer = Trajectory(), Path()
    truck.header.frame_id = trailer.header.frame_id = "map"
    truck.header.stamp = trailer.header.stamp = n.get_clock().now().to_msg()
    for x in (0.0, 1.0, 2.0):
        point = TrajectoryPoint()
        point.pose.position.x = x
        point.pose.orientation.w = 1.0
        point.longitudinal_velocity_mps = 0.3 if x < 2.0 else 0.0
        truck.points.append(point)
        pose = PoseStamped()
        pose.header = trailer.header
        pose.pose.position.x = x - 3.03
        pose.pose.orientation.w = 1.0
        trailer.poses.append(pose)
    odometry = Odometry()
    odometry.header.frame_id, odometry.child_frame_id = "map", "base_link"
    odometry.pose.pose.orientation.w = 1.0
    n._on_odometry(odometry)
    n._on_steering(SteeringReport())
    n._on_trailer_state(TrailerState())
    n._on_trajectory(truck)
    n._on_trailer_path(trailer)
    yield n
    n.destroy_node()
    rclpy.shutdown()


def capture(node):
    commands, diagnostics = [], []
    node._control_pub = SimpleNamespace(publish=commands.append)
    node._diagnostics = SimpleNamespace(publish=lambda msg: diagnostics.append(json.loads(msg.data)))
    return commands, diagnostics


def test_solver_failure_is_timed_and_publishes_stop_with_current_inputs(node, monkeypatch):
    commands, diagnostics = capture(node)

    def fail(*args, **kwargs):
        raise RuntimeError("OSQP failed: primal infeasible")

    monkeypatch.setattr(node.follower.backend, "evaluate", fail)
    node._on_timer()
    assert commands[-1].longitudinal.velocity == 0.0
    np.testing.assert_allclose(node.follower.previous, [0.0, 0.0])
    report = diagnostics[-1]
    assert report["controller_pipeline_ms"] is not None
    assert "primal infeasible" in report["cycle_error"]
    assert set(report["inputs"]["input_ages_s"]) == {"odometry", "steering", "hitch"}
    assert "shared_core" not in report["debug"]
    assert len(report["debug"]["preview"]["positions"]) == 41


def test_overspeed_hold_reports_reason_and_survives_coasting(node):
    commands, diagnostics = capture(node)
    for velocity in (.52, .25):
        node.odometry.twist.twist.linear.x = velocity
        node._on_timer()
        assert commands[-1].longitudinal.velocity == 0.
        assert diagnostics[-1]["status"] == "overspeed_stop"
        assert "overspeed" in diagnostics[-1]["stop_reason"]
        assert diagnostics[-1]["cycle_error"] is None
        assert diagnostics[-1]["debug"]["overspeed_ceiling_mps"] == 0.


def test_new_feedback_during_solve_cannot_refresh_the_inputs_used(node, monkeypatch):
    commands, diagnostics = capture(node)
    clock = [0.25]
    monkeypatch.setattr(node, "_now_s", lambda: clock[0])
    node._odometry_s = node._steering_s = node._trailer_state_s = 0.0

    def evaluate(*args, **kwargs):
        clock[0] = 0.31
        node._odometry_s = node._steering_s = node._trailer_state_s = clock[0]
        return ControlResult(0.0, 0.02, 0.0, 0.02, {"solver_status": "solved"})

    monkeypatch.setattr(node.follower.backend, "evaluate", evaluate)
    node._on_timer()
    assert commands[-1].longitudinal.velocity == 0.0
    assert "command discarded" in diagnostics[-1]["cycle_error"]
    assert diagnostics[-1]["inputs"]["input_ages_s"] == {
        "odometry": 0.31, "steering": 0.31, "hitch": 0.31,
    }


def test_presteer_timeout_keeps_zero_speed_across_transport_resets(node, monkeypatch):
    commands, diagnostics = capture(node)
    clock = [0.0]
    monkeypatch.setattr(node, "_now_s", lambda: clock[0])
    node.steering.steering_tire_angle = float(np.deg2rad(18.6))

    def evaluate(*args, **kwargs):
        steer = float(np.deg2rad(20.6))
        return ControlResult(steer, 0.3, steer, 0.3, {"solver_status": "solved"})

    monkeypatch.setattr(node.follower.backend, "evaluate", evaluate)
    for t in (0.0, 1.0, 5.0, 6.0):
        clock[0] = t
        node._odometry_s = node._steering_s = node._trailer_state_s = t
        node._on_timer()
        assert commands[-1].longitudinal.velocity == 0.0
    assert diagnostics[-1]["status"] == "presteer_timeout"
    assert "restart controller" in diagnostics[-1]["stop_reason"]
    assert "presteer timeout" in diagnostics[-1]["cycle_error"]


@pytest.mark.parametrize("pedestrian_enabled", [False, True])
def test_history_matches_published_clamps_and_stops(node, pedestrian_enabled):
    commands, _ = capture(node)
    node.pedestrian_safety_enabled = pedestrian_enabled
    node._pedestrian_decision = SimpleNamespace(current=lambda: SimpleNamespace(
        stop_requested=False, speed_limit_mps=0.1,
    ))
    node._publish((2.0, 2.0))
    command = commands[-1]
    assert command.longitudinal.velocity == (0.1 if pedestrian_enabled else node.max_speed_mps)
    assert command.lateral.steering_tire_angle == node.max_steer_rad
    np.testing.assert_allclose(node.follower.previous, [
        command.lateral.steering_tire_angle, command.longitudinal.velocity,
    ])
    node._publish(None)
    np.testing.assert_allclose(node.follower.previous, [0.0, 0.0])
