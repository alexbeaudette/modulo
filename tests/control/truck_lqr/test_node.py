"""ROS integration checks run on the ROS machine; skipped without rclpy."""

import numpy as np
import pytest

pytest.importorskip("rclpy")
import rclpy
from agilex_msgs.msg import SteeringReport, Trajectory, TrajectoryPoint
from nav_msgs.msg import Odometry
from truck_lqr.node import TruckLqrNode


@pytest.fixture
def node():
    rclpy.init()
    n = TruckLqrNode()
    odom = Odometry()
    odom.header.frame_id, odom.child_frame_id = "map", "base_link"
    odom.pose.pose.orientation.w = 1.0
    n._on_odometry(odom)
    n._on_steering(SteeringReport())
    path = Trajectory()
    path.header.frame_id = "map"
    for x in (0.0, 3.0):
        p = TrajectoryPoint()
        p.pose.position.x = x
        p.pose.orientation.w = 1.0
        p.longitudinal_velocity_mps = 0.3
        path.points.append(p)
    n._on_trajectory(path)
    yield n
    n.destroy_node()
    rclpy.shutdown()


def test_launches_bounded_from_rest(node):
    assert node._missing_input() is None
    speed, steering = node.compute()
    assert 0 < speed <= 0.5 * 0.05
    assert steering == pytest.approx(0.0)


@pytest.mark.parametrize("bad", ["stale", "frame", "child", "nan", "empty", "jump"])
def test_guards_stop_on_invalid_feedback_and_reference(node, bad):
    if bad == "stale":
        node._odometry_s -= 2.0
    elif bad == "frame":
        node.odometry.header.frame_id = "odom"
    elif bad == "child":
        node.odometry.child_frame_id = "lidar"
    elif bad == "nan":
        node.steering.steering_tire_angle = np.nan
    elif bad == "empty":
        node._on_trajectory(Trajectory())
    else:
        node._localization_jumped = True
    commands = []
    node._publish = commands.append
    node._on_timer()
    assert commands == [None]
    if bad == "jump":
        assert not node.follower.segments
        assert "new reference" in node._reference_error
