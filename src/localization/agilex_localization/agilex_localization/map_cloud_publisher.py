"""Publish the point-cloud map once, latched, for RViz.

Separate from the localization node so the map shows in simulation too, where
localization does not run. Downsampled because RViz chokes on the full 3D map
(4.6 M points) and a display copy needs nothing like 5 cm resolution.
"""

from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from .pcd_io import load_pcd_xyz, voxel_downsample


class MapCloudPublisher(Node):
    def __init__(self) -> None:
        super().__init__("map_cloud_publisher")
        self.declare_parameter("map_pcd_path", "")
        self.declare_parameter("viz_voxel_m", 0.25)
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("topic", "/map/pointcloud")

        from sensor_msgs.msg import PointCloud2
        from sensor_msgs_py import point_cloud2
        from std_msgs.msg import Header

        path = str(self.get_parameter("map_pcd_path").value)
        if not path:
            self.get_logger().error("map_pcd_path is empty; nothing to publish")
            return
        points = voxel_downsample(load_pcd_xyz(path), float(self.get_parameter("viz_voxel_m").value))
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self._publisher = self.create_publisher(PointCloud2, str(self.get_parameter("topic").value), qos)
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id=str(self.get_parameter("frame_id").value))
        self._publisher.publish(point_cloud2.create_cloud_xyz32(header, points.astype(np.float32)))
        self.get_logger().info(f"published {points.shape[0]} map points from {path} (latched)")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MapCloudPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
