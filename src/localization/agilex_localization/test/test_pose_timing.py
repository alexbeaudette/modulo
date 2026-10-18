"""Exercise the production executor with sensor traffic and active ICP.

Uses a private ROS domain and synthetic data; no vehicle driver is launched.
"""
import os
import subprocess
import sys
import time

import numpy as np
import pytest

pytest.importorskip("rclpy")
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
import rclpy
from agilex_msgs.msg import VelocityReport
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header


def test_pose_stays_fresh_during_scan_matching(tmp_path):
    # Four walls, observed from the centre. Enough points to exercise normal
    # estimation, scan preprocessing and ICP at the configured production rates.
    along, height = np.meshgrid(np.linspace(-5, 5, 100), np.linspace(0.2, 2, 30))
    a, z = along.ravel(), height.ravel()
    wall = np.full_like(a, 5.0)
    points = np.vstack([np.column_stack((a, wall, z)), np.column_stack((a, -wall, z)),
                        np.column_stack((wall, a, z)), np.column_stack((-wall, a, z))])
    map_path = tmp_path / "room.pcd"
    with map_path.open("w") as output:
        output.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                     f"WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA ascii\n")
        np.savetxt(output, points, fmt="%.5f")

    domain = 150 + os.getpid() % 50
    context = Context()
    rclpy.init(context=context, domain_id=domain)
    source = Node("localization_timing_source", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(source)
    cloud_pub = source.create_publisher(PointCloud2, "/rslidar_points", qos_profile_sensor_data)
    imu_pub = source.create_publisher(Imu, "/sensing/imu/imu_data", 10)
    velocity_pub = source.create_publisher(VelocityReport, "/vehicle/status/velocity_status", 10)
    arrivals = []
    source.create_subscription(Odometry, "/localization/kinematic_state",
                               lambda msg: arrivals.append(time.monotonic()), 10)
    ticks = 0

    def emit():
        nonlocal ticks
        stamp = source.get_clock().now().to_msg()
        imu = Imu()
        imu.header = Header(stamp=stamp, frame_id="base_link")
        imu_pub.publish(imu)
        velocity = VelocityReport()
        velocity.header.stamp = stamp
        velocity_pub.publish(velocity)
        if ticks % 5 == 0:
            cloud_pub.publish(point_cloud2.create_cloud_xyz32(
                Header(stamp=stamp, frame_id="base_link"), points.astype(np.float32)))
        ticks += 1

    source.create_timer(0.02, emit)
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_LOG_DIR=str(tmp_path / "ros_logs"))
    process = None
    log_path = tmp_path / "localization.log"
    try:
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "agilex_localization.localization_node", "--ros-args",
                 "-p", f"map_pcd_path:={map_path}", "-p", "planar_mode:=true",
                 "-p", "initial_pose:=[0.0, 0.0, 0.0, 0.0]"], env=env, stdout=log, stderr=log)
            deadline = time.monotonic() + 10.0
            while not arrivals and time.monotonic() < deadline and process.poll() is None:
                executor.spin_once(timeout_sec=0.02)
            assert arrivals, log_path.read_text()
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and process.poll() is None:
                executor.spin_once(timeout_sec=0.02)
            assert process.poll() is None, log_path.read_text()
            assert len(arrivals) >= 150, f"Only {len(arrivals)} poses in 4 seconds"
            assert max(np.diff(arrivals)) < 0.5, "Pose went stale during sensor traffic / ICP"
            assert "initial alignment ok" in log_path.read_text()
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        executor.shutdown()
        source.destroy_node()
        context.shutdown()
