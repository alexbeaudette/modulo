"""Synthetic encoders + IMU + LiDAR through the real sensor localizer."""
import json
import os
import time

import numpy as np
import pytest


@pytest.mark.skipif(os.environ.get("RUN_ROS_INTEGRATION") != "1", reason="Requires local DDS sockets")
def test_sensor_pose_alignment_and_input_loss(tmp_path):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header, String
    from nav_msgs.msg import Odometry
    from differential_drive.state_node import StateNode
    from agilex_localization.localization_node import LocalizationNode

    along, height = np.meshgrid(np.linspace(-4, 4, 60), np.linspace(.3, 1.8, 15))
    a, z = along.ravel(), height.ravel()
    wall = np.full_like(a, 4.)
    points = np.vstack([np.column_stack((a, wall, z)), np.column_stack((a, -wall, z)),
                        np.column_stack((wall, a, z)), np.column_stack((-wall, a, z))]).astype(np.float32)
    map_path = tmp_path / "room.pcd"
    with map_path.open("w") as output:
        output.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                     f"WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA ascii\n")
        np.savetxt(output, points, fmt="%.5f")
    rclpy.init(args=["--ros-args", "-p", "velocity_only:=true", "-p", "require_velocity:=true",
                     "-p", "require_imu:=true", "-p", "scan_match_timeout_s:=0.7",
                     "-p", "planar_mode:=true", "-p", f"map_pcd_path:={map_path}",
                     "-p", "initial_pose:=[0.15, 0.1, 0.0, 0.03]"])
    executor, nodes = SingleThreadedExecutor(), []
    try:
        state = StateNode()
        nodes.append(state)
        localizer = LocalizationNode()
        nodes.append(localizer)
        source = Node("synthetic_differential_sensors")
        nodes.append(source)
        assert state.publisher is None and state.tf is None
        encoders = source.create_publisher(String, "/vehicle/status_json", 10)
        imu_pub = source.create_publisher(Imu, "/sensing/imu/imu_data", qos_profile_sensor_data)
        cloud_pub = source.create_publisher(PointCloud2, "/rslidar_points", 1)
        poses, enabled = [], dict(wheel=True, imu=True, scan=True)
        source.create_subscription(Odometry, "/localization/kinematic_state", poses.append, 10)
        ticks = 0

        def emit():
            nonlocal ticks
            stamp = source.get_clock().now().to_msg()
            if enabled["wheel"]:
                encoders.publish(String(data=json.dumps(dict(LEFT_Feedback=0., RIGHT_Feedback=0., position_ok=True))))
            if enabled["imu"]:
                imu = Imu()
                imu.header = Header(stamp=stamp, frame_id="base_link")
                imu_pub.publish(imu)
            if enabled["scan"] and ticks % 5 == 0:
                cloud_pub.publish(point_cloud2.create_cloud_xyz32(Header(stamp=stamp, frame_id="base_link"), points))
            ticks += 1

        source.create_timer(.02, emit)
        for node in nodes:
            executor.add_node(node)

        def spin(seconds, until=lambda: False):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline and not until():
                executor.spin_once(timeout_sec=.02)

        spin(8., lambda: len(poses) >= 10)
        assert len(poses) >= 10
        assert abs(poses[-1].pose.pose.position.x) < .05
        assert abs(poses[-1].pose.pose.position.y) < .05
        for missing in ("imu", "scan", "wheel"):
            enabled[missing] = False
            spin(1.1)  # drain output and wait past every configured timeout
            count = len(poses)
            spin(.3)
            assert len(poses) == count, f"Pose stayed fresh without {missing}"
            enabled[missing] = True
            spin(4., lambda: len(poses) > count + 5)
            assert len(poses) > count + 5, f"No recovery after {missing} returned"
    finally:
        executor.shutdown()
        for node in reversed(nodes):
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
