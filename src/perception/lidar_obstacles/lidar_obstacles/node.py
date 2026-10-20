"""LiDAR obstacle points: each scan without the floor, the truck and the trailer.

  inputs
    /rslidar_points          sensor_msgs/PointCloud2, any frame with TF to base_link
    /vehicle/trailer_state   hitch angle, to place the trailer (trailer mode)

  output
    /perception/obstacle_points  sensor_msgs/PointCloud2 in base_link, one per scan,
                                 stamped with the scan; may be empty

In trailer mode nothing is published while the hitch angle is stale: the
trailer cannot be told apart from an obstacle, and consumers treat the check
as unavailable (the controller already stops on a stale hitch angle).
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time

from agilex_localization.localization_node import _matrix_from_transform, xyz_from_cloud
from agilex_localization.pcd_io import voxel_downsample

from .obstacles import ObstacleFilter, RigGeometry, obstacle_points


class LidarObstaclesNode(Node):
    def __init__(self) -> None:
        super().__init__("lidar_obstacles")
        from agilex_msgs.msg import TrailerState
        from sensor_msgs.msg import PointCloud2
        from tf2_ros import Buffer, TransformListener

        defaults = {"lidar_topic": "/rslidar_points", "trailer_state_topic": "/vehicle/trailer_state",
                    "output_topic": "/perception/obstacle_points", "base_frame": "base_link", "trailer": True,
                    "trailer_state_timeout_s": 0.5, "voxel_m": 0.05}
        for name, value in {**defaults, **RigGeometry().__dict__, **ObstacleFilter().__dict__}.items():
            self.declare_parameter(name, value)
        parameter = lambda name: self.get_parameter(name).value  # noqa: E731
        self.rig = RigGeometry(**{name: float(parameter(name)) for name in RigGeometry().__dict__})
        self.config = ObstacleFilter(**{name: float(parameter(name)) for name in ObstacleFilter().__dict__})
        self.base_frame = str(parameter("base_frame"))
        self.trailer = bool(parameter("trailer"))
        self.hitch_timeout_s = float(parameter("trailer_state_timeout_s"))
        self.voxel_m = float(parameter("voxel_m"))
        self.hitch: tuple[float, float] | None = None   # (angle, monotonic arrival)
        self.extrinsics: dict[str, np.ndarray] = {}

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.publisher = self.create_publisher(PointCloud2, str(parameter("output_topic")), qos_profile_sensor_data)
        self.create_subscription(TrailerState, str(parameter("trailer_state_topic")),
                                 lambda msg: setattr(self, "hitch", (float(msg.hitch_angle), time.monotonic())), 10)
        self.create_subscription(PointCloud2, str(parameter("lidar_topic")), self._on_scan, qos_profile_sensor_data)
        self.get_logger().info(f"lidar_obstacles up: trailer={'on' if self.trailer else 'off'}, "
                               f"{self.config.min_height_m:.2f}-{self.config.max_height_m:.2f} m above the floor")

    def _extrinsic(self, frame_id: str) -> np.ndarray | None:
        if frame_id not in self.extrinsics:
            if frame_id == self.base_frame:
                self.extrinsics[frame_id] = np.eye(4)
            else:
                try:
                    transform = self.tf_buffer.lookup_transform(self.base_frame, frame_id, Time())
                except Exception as error:  # noqa: BLE001 - wait for the static TF
                    self.get_logger().warning(f"no TF {self.base_frame} <- {frame_id} yet ({error})",
                                              throttle_duration_sec=5.0)
                    return None
                self.extrinsics[frame_id] = _matrix_from_transform(transform.transform)
        return self.extrinsics[frame_id]

    def _on_scan(self, msg) -> None:
        from sensor_msgs_py import point_cloud2

        hitch = None
        if self.trailer:
            if self.hitch is None or time.monotonic() - self.hitch[1] > self.hitch_timeout_s:
                self.get_logger().warning("no fresh hitch angle: obstacle points paused",
                                          throttle_duration_sec=5.0)
                return
            hitch = self.hitch[0]
        extrinsic = self._extrinsic(msg.header.frame_id)
        if extrinsic is None:
            return
        points = xyz_from_cloud(msg) @ extrinsic[:3, :3].T + extrinsic[:3, 3]
        points = voxel_downsample(obstacle_points(points, self.rig, self.config, hitch), self.voxel_m)
        header = msg.header
        header.frame_id = self.base_frame
        self.publisher.publish(point_cloud2.create_cloud_xyz32(header, points.astype(np.float32)))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LidarObstaclesNode()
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
