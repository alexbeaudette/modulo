"""Waiting for a planner must publish stops rather than terminate the node."""
import time

import rclpy

from agilex_msgs.msg import Control
from truck_trailer_mpc.node import TruckTrailerMpcNode


def test_waiting_for_first_reference_keeps_publishing_stop():
    rclpy.init()
    adapter = TruckTrailerMpcNode()
    commands = []
    try:
        adapter._node.create_subscription(Control, "/control/command/control_cmd", commands.append, 10)
        deadline = time.monotonic() + 0.25
        while time.monotonic() < deadline:
            rclpy.spin_once(adapter._node, timeout_sec=0.01)
        assert len(commands) >= 2
        assert all(message.longitudinal.velocity == 0.0 for message in commands)
    finally:
        adapter.destroy()
        rclpy.shutdown()


def test_command_rate_anchor_is_separate_from_lagged_steering_feedback():
    from unittest.mock import Mock
    import numpy as np
    from agilex_msgs.msg import SteeringReport, TrailerState, Trajectory, TrajectoryPoint
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path

    rclpy.init()
    adapter = TruckTrailerMpcNode()
    try:
        trajectory, path = Trajectory(), Path()
        trajectory.header.frame_id = path.header.frame_id = "map"
        stamp = adapter._node.get_clock().now().to_msg()
        trajectory.header.stamp = path.header.stamp = stamp
        for index in range(30):
            truck, trailer = TrajectoryPoint(), PoseStamped()
            truck.pose.position.x = 3.03 + 0.1 * index
            trailer.pose.position.x = 0.1 * index
            truck.pose.orientation.w = trailer.pose.orientation.w = 1.0
            truck.longitudinal_velocity_mps = 0.2
            trajectory.points.append(truck)
            path.poses.append(trailer)
        odometry, steering, hitch = Odometry(), SteeringReport(), TrailerState()
        odometry.header.frame_id = "map"
        odometry.pose.pose.position.x = 3.03
        odometry.pose.pose.orientation.w = 1.0
        steering.steering_tire_angle = -0.1
        for cache, msg in (
            (adapter._latest_trajectory, trajectory), (adapter._latest_trailer_path, path),
            (adapter._latest_odometry, odometry), (adapter._latest_steering, steering),
            (adapter._latest_trailer_state, hitch),
        ):
            adapter._cache(cache, msg)
        adapter._previous_steering_command = 0.2
        adapter._previous_v1_command = 0.0
        adapter._controller.step = Mock(wraps=adapter._controller.step)
        adapter._on_timer()
        adapter._controller.step.assert_called_once()
        args, kwargs = adapter._controller.step.call_args
        np.testing.assert_allclose(args[1], [0.2, 0.0])
        assert abs(kwargs["measured_delta"] + 0.1) < 1e-6
        # The next rate constraint starts at the published command, even if
        # feedback still reports the old wheel position.
        assert adapter._previous_steering_command > 0.17
    finally:
        adapter.destroy()
        rclpy.shutdown()
