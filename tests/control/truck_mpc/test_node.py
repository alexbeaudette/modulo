import time

import math

import pytest

rclpy = pytest.importorskip("rclpy")

from truck_mpc.node import TruckMpcNode  # noqa: E402


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def run(node, seconds):
    received = []
    from agilex_msgs.msg import Control

    node.create_subscription(Control, "/control/command/control_cmd", received.append, 10)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.01)
    return received


def feed_inputs(node):
    from agilex_msgs.msg import Trajectory, TrajectoryPoint
    from agilex_msgs.msg import SteeringReport
    from nav_msgs.msg import Odometry

    trajectory = Trajectory()
    trajectory.header.frame_id = "map"
    point = TrajectoryPoint()
    point.pose.orientation.w = 1.0
    point.longitudinal_velocity_mps = 0.3
    end = TrajectoryPoint()
    end.pose.position.x = 3.0
    end.pose.orientation.w = 1.0
    end.longitudinal_velocity_mps = 0.3
    trajectory.points = [point, end]
    node._on_trajectory(trajectory)
    odometry = Odometry()
    odometry.header.frame_id = "map"
    odometry.pose.pose.orientation.w = 1.0
    node._on_odometry(odometry)
    node._on_steering(SteeringReport())


def test_mpc_launches_from_rest_with_velocity_commands(ros):
    node = TruckMpcNode()
    feed_inputs(node)
    received = run(node, 0.3)
    assert received
    assert all(0 < m.longitudinal.velocity <= 0.5 for m in received)
    assert all(not m.longitudinal.is_defined_acceleration for m in received)
    node.destroy_node()


def test_subclass_command_is_clamped_and_published(ros):
    class Fast(TruckMpcNode):
        def compute(self):
            ref = self.reference_array()
            assert ref.shape == (2, 4)
            return 2.0, -1.0

    node = Fast()
    feed_inputs(node)
    received = run(node, 0.3)
    assert received[-1].longitudinal.velocity == pytest.approx(0.5)
    assert received[-1].lateral.steering_tire_angle == pytest.approx(-math.radians(25))
    node.destroy_node()


def test_stale_odometry_stops(ros):
    class Drive(TruckMpcNode):
        def compute(self):
            return 0.3, 0.0

    node = Drive()
    feed_inputs(node)
    node._odometry_s -= 10.0
    received = run(node, 0.2)
    assert received[-1].longitudinal.velocity == 0.0
    node.destroy_node()


@pytest.mark.parametrize("invalid", ["frame", "nan", "solver", "empty", "jump"])
def test_bad_inputs_and_failed_solve_publish_finite_stop(ros, monkeypatch, invalid):
    import numpy as np

    node = TruckMpcNode()
    feed_inputs(node)
    if invalid == "frame":
        node.odometry.header.frame_id = "odom"
    elif invalid == "nan":
        node.steering.steering_tire_angle = float("nan")
    elif invalid == "empty":
        from agilex_msgs.msg import Trajectory
        node._on_trajectory(Trajectory())
    elif invalid == "jump":
        node._localization_jumped = True
        # Check the cycle that detects the jump; later cycles may reproject.
        assert node.compute() is None
        node.destroy_node()
        return
    else:
        def fail(*args):
            raise RuntimeError("injected solver failure")
        monkeypatch.setattr(node.follower.controller, "step", fail)
    received = run(node, 0.15)
    assert received
    assert all(m.longitudinal.velocity == 0 for m in received)
    assert all(np.isfinite(m.lateral.steering_tire_angle) for m in received)
    node.destroy_node()


def test_native_planner_message_presteers_and_empty_message_stops(ros):
    from truck_hybrid_astar.msg import Trajectory, TrajectoryPoint

    from rclpy.parameter import Parameter
    node = TruckMpcNode(parameter_overrides=[Parameter('reference_format', value='hybrid_astar')])
    from nav_msgs.msg import Odometry
    from agilex_msgs.msg import SteeringReport
    odom = Odometry()
    odom.header.frame_id = 'map'
    odom.pose.pose.orientation.w = 1.0
    node._on_odometry(odom)
    node._on_steering(SteeringReport())
    trajectory = Trajectory()
    trajectory.header.frame_id = 'map'
    trajectory.points = [TrajectoryPoint(velocity=.2, steering=.3, direction=1),
                         TrajectoryPoint(x=1., steering=.3, direction=1)]
    node._on_trajectory(trajectory)
    assert node.compute() == (0., .3)
    node._on_steering(SteeringReport(steering_tire_angle=.3))
    assert node.compute()[0] > 0
    node._on_trajectory(Trajectory())
    assert node._missing_input() == 'missing reference'
    assert not node.follower.segments
    node.destroy_node()


def test_mpc_horizon_is_published_as_a_path(ros):
    from nav_msgs.msg import Path

    node = TruckMpcNode()
    paths = []
    node.create_subscription(Path, "/control/predicted_path", paths.append, 10)
    feed_inputs(node)
    run(node, 0.3)
    assert paths and paths[-1].header.frame_id == "map"
    assert len(paths[-1].poses) == node.get_parameter("horizon").value + 1
    node.destroy_node()
