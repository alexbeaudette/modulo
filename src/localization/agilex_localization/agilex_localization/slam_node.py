"""Profile-calibrated 3D-to-2D scans, app pose/map output, and map saving."""
from copy import deepcopy
import json
from math import atan2, pi
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener
from agilex_msgs.srv import SessionCommand

from .localization_node import _matrix_from_transform, xyz_from_cloud
from .slam_io import occupied_points, project_scan, save_map


class SlamBridge(Node):
    def __init__(self):
        super().__init__('slam_bridge')
        self.declare_parameter('vehicle_profile', '')
        self.declare_parameter('maps_root', '')
        self.declare_parameter('min_z', .25)
        self.declare_parameter('max_z', 1.5)
        self.profile = json.loads(Path(self.get_parameter('vehicle_profile').value).read_text())
        self.maps_root = Path(self.get_parameter('maps_root').value)
        self.min_z, self.max_z = (self.get_parameter(key).value for key in ('min_z', 'max_z'))
        if not 0 <= self.min_z < self.max_z:
            raise ValueError('SLAM height band must be nonnegative and increasing')
        lidar = next(s for s in self.profile['sensors'] if s['type'] in ('airy', 'helios') and s.get('connection', {}).get('transport', 'none') != 'none')
        self.origin = [float(lidar['x']), float(lidar['y'])]
        g = self.profile['geometry']
        half_width = max(g['width'], g['track_width'] + g['wheel_width']) / 2 + .03
        self.body_box = [-max(g['rear_overhang'], g['wheel_radius']) - .03,
                         max(g['length'] - g['rear_overhang'], g['wheel_radius']) + .03,
                         -half_width, half_width]
        self.return_boxes = lidar.get('self_return_boxes', [])
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.static_tf = StaticTransformBroadcaster(self)
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id, transform.child_frame_id = 'base_link', 'slam_laser'
        transform.transform.translation.x, transform.transform.translation.y = self.origin
        transform.transform.rotation.w = 1.
        self.static_tf.sendTransform(transform)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.scans = self.create_publisher(LaserScan, '/slam/scan', qos_profile_sensor_data)
        self.poses = self.create_publisher(Odometry, '/localization/kinematic_state', 10)
        self.clouds = self.create_publisher(PointCloud2, '/map/pointcloud', latched)
        self.grid, self.odom, self.pending = None, None, None
        self.grid_at = self.odom_at = self.scan_at = -float('inf')
        self.create_subscription(PointCloud2, '/rslidar_points', self.cloud, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odometry, 10)
        self.create_subscription(OccupancyGrid, '/map', self.map, latched)
        self.create_service(SessionCommand, '/agilex/slam/save', self.save)
        self.create_timer(.02, self.tick)

    def cloud(self, msg):
        self.pending = msg, time.monotonic()

    def odometry(self, msg):
        self.odom, self.odom_at = msg, time.monotonic()

    def tick(self):
        if self.pending:
            msg, received = self.pending
            try:
                transform = self.buffer.lookup_transform('base_link', msg.header.frame_id,
                                                         Time.from_msg(msg.header.stamp))
                matrix = _matrix_from_transform(transform.transform)
                points = xyz_from_cloud(msg) @ matrix[:3, :3].T + matrix[:3, 3]
                ranges = project_scan(points, self.origin, self.body_box, self.return_boxes,
                                      min_z=self.min_z, max_z=self.max_z)
                scan = LaserScan()
                scan.header = Header(stamp=msg.header.stamp, frame_id='slam_laser')
                scan.angle_min, scan.angle_increment = -pi, 2 * pi / len(ranges)
                scan.angle_max = scan.angle_min + (len(ranges) - 1) * scan.angle_increment
                scan.range_min, scan.range_max = .15, 20.
                # No per-point timing in the Airy output: do not invent deskew times.
                scan.ranges = ranges.tolist()
                if np.isfinite(ranges).sum() >= 20:
                    self.scans.publish(scan)
                    self.scan_at = time.monotonic()
                self.pending = None
            except TransformException:
                if time.monotonic() - received > .5:
                    self.pending = None
                    self.get_logger().warning('Dropped SLAM cloud: missing calibrated sensor TF', throttle_duration_sec=5.)
        if (self.odom is None or time.monotonic() - self.odom_at > .5
                or time.monotonic() - self.scan_at > .5):
            return
        try:
            correction = self.buffer.lookup_transform('map', 'odom', Time())
        except TransformException:
            return
        age = (self.get_clock().now().nanoseconds - Time.from_msg(correction.header.stamp).nanoseconds) * 1e-9
        if age > 2. or age < -1.:
            return
        matrix = _matrix_from_transform(correction.transform)
        pose = self.odom.pose.pose
        xy = matrix @ [pose.position.x, pose.position.y, 0., 1.]
        q = pose.orientation
        yaw = atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z) + atan2(matrix[1, 0], matrix[0, 0])
        output = deepcopy(self.odom)
        output.header.frame_id = 'map'
        output.pose.pose.position.x, output.pose.pose.position.y = float(xy[0]), float(xy[1])
        output.pose.pose.orientation.z, output.pose.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
        self.poses.publish(output)

    def map(self, msg):
        if msg.header.frame_id != 'map' or msg.info.width * msg.info.height != len(msg.data):
            return
        self.grid, self.grid_at = msg, time.monotonic()
        data, origin = self.grid_data()
        points = occupied_points(data, msg.info.resolution, origin)
        self.clouds.publish(create_cloud_xyz32(Header(stamp=msg.header.stamp, frame_id='map'), points))

    def grid_data(self):
        grid = self.grid
        p, q = grid.info.origin.position, grid.info.origin.orientation
        return (np.asarray(grid.data).reshape(grid.info.height, grid.info.width),
                (p.x, p.y, atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z)))

    def save(self, request, response):
        try:
            if self.grid is None or time.monotonic() - self.grid_at > 5.:
                raise ValueError('Waiting for a fresh SLAM map; keep the mapping session running')
            data, origin = self.grid_data()
            path = save_map(self.maps_root, request.map, data, self.grid.info.resolution, origin,
                            self.profile, wall_band=(self.min_z, self.max_z))
            response.accepted, response.message = True, str(path)
        except (ValueError, OSError) as error:
            response.accepted, response.message = False, str(error)
        return response


def main(args=None):
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = SlamBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
