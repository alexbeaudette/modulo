import time

import math

import pytest

rclpy = pytest.importorskip("rclpy")

from truck_controller.truck_controller_node import TruckControllerNode  # noqa: E402


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def run(node, seconds):
    received = []
    from autoware_control_msgs.msg import Control

    node.create_subscription(Control, "/control/command/control_cmd", received.append, 10)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.01)
    return received


def feed_inputs(node):
    from autoware_planning_msgs.msg import Trajectory, TrajectoryPoint
    from autoware_vehicle_msgs.msg import SteeringReport
    from nav_msgs.msg import Odometry

    trajectory = Trajectory()
    point = TrajectoryPoint()
    point.pose.orientation.w = 1.0
    point.longitudinal_velocity_mps = 0.3
    trajectory.points = [point, point]
    node._on_trajectory(trajectory)
    odometry = Odometry()
    odometry.pose.pose.orientation.w = 1.0
    node._on_odometry(odometry)
    node._on_steering(SteeringReport())


def test_skeleton_publishes_safe_stop(ros):
    node = TruckControllerNode()
    feed_inputs(node)
    received = run(node, 0.3)
    assert received
    assert all(m.longitudinal.velocity == 0.0 and m.longitudinal.acceleration < 0 for m in received)
    node.destroy_node()


def test_subclass_command_is_clamped_and_published(ros):
    class Fast(TruckControllerNode):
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
    class Drive(TruckControllerNode):
        def compute(self):
            return 0.3, 0.0

    node = Drive()
    feed_inputs(node)
    node._odometry_s -= 10.0
    received = run(node, 0.2)
    assert received[-1].longitudinal.velocity == 0.0
    node.destroy_node()
