"""Real planner adapter with synthetic scans and timestamped transforms only."""
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml


@pytest.mark.skipif(os.environ.get("RUN_ROS_INTEGRATION") != "1", reason="Requires local DDS sockets")
def test_live_scan_clearance_quality_gates_replanning_and_new_obstacles(tmp_path):
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header, Float32MultiArray
    from differential_planner.node import PlannerNode
    from differential_planner.grid import load_map
    from differential_controller.node import ControllerNode

    pixels = np.full((40, 60), 254, dtype=np.uint8)
    pixels[10, 14] = 0  # A saved 10 cm obstacle inside the starting footprint.
    image = tmp_path / 'physical.pgm'
    image.write_bytes(b'P5\n60 40\n255\n' + pixels[::-1].tobytes())
    path = tmp_path / 'physical.yaml'
    path.write_text(yaml.safe_dump(dict(image=image.name, resolution=.1, origin=[-1., -1., 0.])))
    rclpy.init(args=['--ros-args', '-p', f'map_file:={path}', '-p', 'footprint_model:=oriented_rectangle',
                     '-p', 'live_mapping:=true', '-p', 'length:=0.62', '-p', 'width:=0.39',
                     '-p', 'rear_overhang:=0.24', '-p', 'track_width:=0.2', '-p', 'wheel_radius:=0.08',
                     '-p', 'wheel_width:=0.09'])
    node = PlannerNode()
    controller = ControllerNode()
    try:
        assert controller.rectangular and controller.follower.p.stop_at_corners
        calls = []
        transform = TransformStamped()
        transform.transform.rotation.w = 1.
        node.tf_buffer = SimpleNamespace(lookup_transform=lambda target, source, stamp:
                                        calls.append((target, source, stamp.nanoseconds)) or transform)
        node.pose, node.speed, node.yaw_rate = (0., 0., 0.), 0., 0.
        assert not node.footprint.free(node.pose)

        def scan(points):
            header = Header(frame_id='test_lidar', stamp=node.get_clock().now().to_msg())
            node.scan = point_cloud2.create_cloud_xyz32(header, points)
            node.pose_at = time.monotonic()
            node.live_at = -float('inf')
            node.update_live_map()

        wall = [[2., y, .8] for y in (.1, .3, .5)]
        scan(wall)
        assert not calls  # No accepted localization: no clearing.
        node.match_score(Float32MultiArray(data=[.8, .03, 5., 10., 1.]))
        node.pose_at = time.monotonic() - 1.
        node.update_live_map()
        assert not calls  # Stale pose cannot clear the map either.
        node.last_goal = (1.2, 0., 0.)
        for _ in range(6):
            scan(wall)
        assert node.footprint.free(node.pose)
        controller.costmap(node.costmap_message)
        from differential_planner.grid import FootprintGrid
        assert FootprintGrid(controller.grid, controller.geometry, controller.margin).free(node.pose)
        assert node.pending == node.last_goal
        assert calls and all(call[2] > 0 for call in calls)
        # The same scan cannot vote twice, even if delivered again.
        old = node.live.evidence.copy()
        node.scan = point_cloud2.create_cloud_xyz32(Header(frame_id='test_lidar'), wall)
        node.scan.header.stamp.sec, node.scan.header.stamp.nanosec = divmod(node.last_scan_stamp, 10**9)
        node.live_at = -float('inf')
        node.update_live_map()
        np.testing.assert_array_equal(node.live.evidence, old)
        node.tick()
        assert node.route is not None
        for _ in range(6):
            scan([[.8, y, .8] for y in (0., .02, .04)])
        assert node.route is None and node.pending == node.last_goal
        assert not node.grid.free((.8, 0.))
        assert not load_map(path).free((.425, .025))  # Saved map remains unchanged.
    finally:
        controller.destroy_node()
        node.destroy_node()
        rclpy.shutdown()
