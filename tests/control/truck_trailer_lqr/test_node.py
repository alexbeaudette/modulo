"""Real ROS adapter checks; require built messages and rclpy on the ROS machine."""

import copy
import math

import pytest

rclpy = pytest.importorskip("rclpy")

from truck_trailer_lqr.node import TruckTrailerLqrNode


@pytest.fixture
def node():
    rclpy.init()
    instance = TruckTrailerLqrNode()
    yield instance
    instance.destroy_node()
    rclpy.shutdown()


def pair(node):
    from agilex_msgs.msg import (
        SteeringReport,
        TrailerState,
        Trajectory,
        TrajectoryPoint,
    )
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path

    truck, trailer = Trajectory(), Path()
    truck.header.frame_id = trailer.header.frame_id = "map"
    truck.header.stamp = trailer.header.stamp = node.get_clock().now().to_msg()
    for i in range(3):
        point = TrajectoryPoint()
        point.pose.position.x = float(i)
        point.pose.orientation.w = 1.0
        point.longitudinal_velocity_mps = 0.3 if i != 2 else 0.0
        truck.points.append(point)
        pose = PoseStamped()
        pose.header = trailer.header
        pose.pose.position.x = float(i) - 3.03
        pose.pose.orientation.w = 1.0
        trailer.poses.append(pose)
    odometry = Odometry()
    odometry.header.frame_id = "map"
    odometry.child_frame_id = "base_link"
    odometry.pose.pose.orientation.w = 1.0
    node._on_odometry(odometry)
    node._on_steering(SteeringReport())
    node._on_trailer_state(TrailerState())
    return truck, trailer


def test_pair_commit_is_atomic_and_stop_messages_clear_motion(node):
    truck, trailer = pair(node)
    node._on_trajectory(truck)
    assert node.trajectory is None
    node._on_trailer_path(trailer)
    assert node._missing_input() is None
    assert node.compute()[0] > 0.0
    updated = copy.deepcopy(truck)
    updated.header.stamp.sec += 1
    node._on_trajectory(updated)
    assert node.trajectory.header.stamp == truck.header.stamp
    stop = copy.deepcopy(updated)
    for point in stop.points:
        point.longitudinal_velocity_mps = 0.0
    matching = copy.deepcopy(trailer)
    matching.header.stamp = stop.header.stamp
    node._on_trajectory(stop)
    node._on_trailer_path(matching)
    assert node.compute()[0] == 0.0


def test_stale_hitch_and_articulation_limit_stop(node):
    truck, trailer = pair(node)
    node._on_trajectory(truck)
    node._on_trailer_path(trailer)
    node._trailer_state_s -= 10.0
    assert "stale hitch" in node._missing_input()
    node._trailer_state_s = node._now_s()
    node.trailer_state.hitch_angle = math.radians(81)
    assert "physical limit" in node._missing_input()


def test_state_uses_measured_articulation_with_correct_sign(node):
    pair(node)
    node.trailer_state.hitch_angle = 0.2
    state = node.current_state()
    assert state[2] == pytest.approx(0.0)
    assert state[3] == pytest.approx(-0.2)


def test_invalid_matched_pair_cancels_old_reference(node):
    truck, trailer = pair(node)
    node._on_trajectory(truck)
    node._on_trailer_path(trailer)
    bad = copy.deepcopy(trailer)
    bad.poses[0].pose.position.x += 1.0
    node._on_trailer_path(bad)
    assert "rearward-hitch geometry" in node._missing_input()
    assert node.follower.path is None
