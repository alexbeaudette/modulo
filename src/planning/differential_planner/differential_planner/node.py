"""Footprint-aware routes and live occupancy, using the stack's goal/pose topics."""
from math import atan2, cos, isfinite, sin
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_msgs.msg import String
from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import MarkerArray

from differential_drive.kinematics import Geometry, wrap
from differential_drive.state_node import pose_of
from .grid import FootprintGrid, load_map
from .planner import plan, plan_footprint, round_corners
from .visualization import path_markers
from .live_grid import LiveGrid


class PlannerNode(Node):
    def __init__(self):
        super().__init__("planner")
        defaults = {**Geometry().__dict__, "map_file": "", "resolution": .05, "collision_margin": .08,
                    "corner_distance": .45, "footprint_model": "circle", "live_mapping": False,
                    "obstacle_min_z": .25, "obstacle_max_z": 1.5, "self_return_boxes": [0.0]}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        p = {key: self.get_parameter(key).value for key in defaults}
        geometry = Geometry(**{key: p[key] for key in Geometry.__dataclass_fields__})
        self.geometry, self.corner_distance = geometry, p["corner_distance"]
        raw_grid = load_map(p["map_file"], p["resolution"])
        if p["footprint_model"] not in ("circle", "oriented_rectangle"):
            raise ValueError("Unknown footprint model")
        if p["footprint_model"] == "oriented_rectangle":
            raw_grid = raw_grid.refined(p["resolution"])
        self.footprint = (FootprintGrid(raw_grid, geometry, p["collision_margin"])
                          if p["footprint_model"] == "oriented_rectangle" else None)
        self.grid = raw_grid if self.footprint else raw_grid.inflated(geometry.radius + p["collision_margin"])
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pub = self.create_publisher(Path, "/planning/differential/path", qos)
        self.map_pub = self.create_publisher(OccupancyGrid, "/planning/differential/costmap", qos)
        self.updates_pub = self.create_publisher(OccupancyGrid, "/planning/differential/map_updates", qos)
        self.status_pub = self.create_publisher(String, "/planning/differential/status", qos)
        self.marker_pub = self.create_publisher(MarkerArray, "/planning/differential/markers", qos)
        self.pose, self.pose_at, self.pending = None, -float("inf"), None
        self.last_status = None
        self.last_goal, self.route = None, None
        self.route_index = 1
        self.live = LiveGrid(self.grid) if p["live_mapping"] and self.footprint else None
        self.scan, self.score_at, self.live_at = None, -float("inf"), -float("inf")
        self.last_scan_stamp = 0
        self.obstacle_band = p["obstacle_min_z"], p["obstacle_max_z"]
        if (not all(map(isfinite, self.obstacle_band)) or self.obstacle_band[0] >= self.obstacle_band[1]):
            raise ValueError("Invalid live obstacle height band")
        boxes = p["self_return_boxes"]
        self.self_boxes = [] if boxes == [0.0] else [boxes[i:i+6] for i in range(0, len(boxes), 6)]
        if any(len(box) != 6 or not all(map(isfinite, box))
               or not (box[0] < box[1] and box[2] < box[3] and box[4] < box[5]) for box in self.self_boxes):
            raise ValueError("Invalid live self-return boxes")
        if self.live:
            from tf2_ros import Buffer, TransformListener
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.create_subscription(PointCloud2, "/rslidar_points", lambda msg: setattr(self, "scan", msg), 1)
            self.create_subscription(Float32MultiArray, "/localization/scan_matching/score", self.match_score, 1)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.odometry, 1)
        self.create_subscription(PoseStamped, "/planning/mission_planning/goal", self.goal, 1)
        self.create_timer(.1, self.tick)
        msg = OccupancyGrid()
        msg.header.frame_id, msg.header.stamp = "map", self.get_clock().now().to_msg()
        msg.info.resolution = float(self.grid.resolution)
        msg.info.height, msg.info.width = self.grid.blocked.shape
        msg.info.origin.position.x, msg.info.origin.position.y, yaw = self.grid.origin
        msg.info.origin.orientation.z, msg.info.origin.orientation.w = sin(yaw / 2), cos(yaw / 2)
        msg.data = (self.grid.blocked.astype("int8") * 100).ravel().tolist()
        self.costmap_message = msg
        self.publish_map()
        self.status("Ready for a differential goal")

    def status(self, text):
        if text != self.last_status:
            self.last_status = text
            self.status_pub.publish(String(data=text))
            self.get_logger().info(text)

    def publish_map(self):
        from copy import deepcopy
        msg = self.costmap_message
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.data = (self.grid.blocked.astype("int8") * 100).ravel().tolist()
        self.map_pub.publish(msg)
        if self.live:
            changes = deepcopy(msg)
            changes.data = self.live.changes().ravel().tolist()
            self.updates_pub.publish(changes)

    def match_score(self, msg):
        self.score_at = (time.monotonic() if len(msg.data) >= 5 and msg.data[4] == 1.
                         and all(map(isfinite, msg.data[:2]))
                         and msg.data[0] >= .5 and msg.data[1] <= .15 else -float("inf"))

    def update_live_map(self):
        now = time.monotonic()
        if (not self.live or self.scan is None or now - self.live_at < .2
                or now - self.pose_at > .3 or now - self.score_at > .5):
            return
        from rclpy.time import Time
        from agilex_localization.localization_node import _matrix_from_transform, xyz_from_cloud
        import numpy as np
        scan = self.scan
        stamp = Time.from_msg(scan.header.stamp)
        if stamp.nanoseconds <= self.last_scan_stamp:
            self.scan = None
            return
        age = (self.get_clock().now() - stamp).nanoseconds / 1e9
        if not 0 <= age <= .5:
            self.scan = None
            return
        try:
            world = _matrix_from_transform(self.tf_buffer.lookup_transform("map", scan.header.frame_id, stamp).transform)
            base = _matrix_from_transform(self.tf_buffer.lookup_transform("base_link", scan.header.frame_id, stamp).transform)
        except Exception:
            return  # Wait for the scan's own localized transform, never use latest TF.
        points = xyz_from_cloud(scan)
        local = points @ base[:3, :3].T + base[:3, 3]
        points = points @ world[:3, :3].T + world[:3, 3]
        own = ((local[:, 0] >= -max(self.geometry.rear_overhang, self.geometry.wheel_radius) - .02)
               & (local[:, 0] <= max(self.geometry.length - self.geometry.rear_overhang, self.geometry.wheel_radius) + .02)
               & (np.abs(local[:, 1]) <= max(self.geometry.width, self.geometry.track_width + self.geometry.wheel_width) / 2 + .02))
        for box in self.self_boxes:
            own |= ((local[:, 0] >= box[0]) & (local[:, 0] <= box[1])
                    & (local[:, 1] >= box[2]) & (local[:, 1] <= box[3])
                    & (local[:, 2] >= box[4]) & (local[:, 2] <= box[5]))
        obstacle = (points[:, 2] >= self.obstacle_band[0]) & (points[:, 2] <= self.obstacle_band[1]) & ~own
        self.live_at, self.scan = now, None
        self.last_scan_stamp = stamp.nanoseconds
        changed = self.live.observe(world[:2, 3], points[:, :2], obstacle)
        self.publish_map()
        if changed:
            if self.last_goal is not None:
                # A blocked plan can recover when repeated rays clear space.
                # A newly obstructed plan is cancelled before replanning.
                clear = self.route is not None
                pose = self.pose
                if clear:
                    for index in range(self.route_index, len(self.route)):
                        point = self.route[index]
                        final_yaw = self.last_goal[2] if index == len(self.route) - 1 else None
                        if not self.footprint.leg_free(pose, point, final_yaw):
                            clear = False
                            break
                        yaw = atan2(point[1] - pose[1], point[0] - pose[0])
                        pose = (*point, yaw)
                if not clear:
                    self.route = None
                    cancelled = Path()
                    cancelled.header.frame_id = "map"
                    self.path_pub.publish(cancelled)
                    self.pending = self.last_goal
                    self.status("Live LiDAR changed clearance; stopping before replanning")

    def odometry(self, msg):
        try:
            if msg.header.frame_id != "map" or msg.child_frame_id != "base_link":
                raise ValueError("Invalid odometry frame")
            pose = pose_of(msg.pose.pose)
            if (self.live and self.pose is not None and
                    ((pose[0] - self.pose[0]) ** 2 + (pose[1] - self.pose[1]) ** 2 > .3 ** 2
                     or abs(wrap(pose[2] - self.pose[2])) > .4)):
                self.live.reset()
                self.route, self.last_goal, self.pending = None, None, None
                empty = Path()
                empty.header.frame_id = "map"
                self.path_pub.publish(empty)
                self.publish_map()
                self.status("Pose reset/jump: live map reset; send a new goal")
            self.pose = pose
            if self.route:
                while self.route_index < len(self.route) - 1:
                    a, b = self.route[self.route_index - 1], self.route[self.route_index]
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    if ((pose[0] - b[0]) ** 2 + (pose[1] - b[1]) ** 2 > .08 ** 2
                            and (pose[0] - a[0]) * dx + (pose[1] - a[1]) * dy < dx * dx + dy * dy):
                        break
                    self.route_index += 1
            self.speed, self.yaw_rate = msg.twist.twist.linear.x, msg.twist.twist.angular.z
            self.pose_at = time.monotonic()
        except ValueError:
            self.pose_at = -float("inf")

    def goal(self, msg):
        empty = Path()
        empty.header.frame_id = "map"
        empty.header.stamp = self.get_clock().now().to_msg()
        self.path_pub.publish(empty)
        self.marker_pub.publish(path_markers(empty, self.geometry))
        self.pending = None
        self.route, self.last_goal = None, None
        try:
            if msg.header.frame_id != "map":
                raise ValueError("Goal must be in map")
            self.pending = pose_of(msg.pose)
            self.last_goal = self.pending
            self.status("Stopping before planning")
        except ValueError as error:
            self.status(str(error))

    def tick(self):
        self.update_live_map()
        if self.pending is None:
            return
        if self.pose is None or time.monotonic() - self.pose_at > .5:
            self.status("Waiting for fresh differential odometry")
            return
        if abs(self.speed) > .025 or abs(self.yaw_rate) > .05:
            self.status("Stopping before planning: waiting for measured standstill")
            return
        goal, self.pending = self.pending, None
        self.status(f"Planning from ({self.pose[0]:.2f}, {self.pose[1]:.2f}) to ({goal[0]:.2f}, {goal[1]:.2f})")
        try:
            points = (plan_footprint(self.footprint, self.pose, goal) if self.footprint else
                      round_corners(self.grid, plan(self.grid, self.pose, goal), self.corner_distance))
            msg = Path()
            msg.header.frame_id, msg.header.stamp = "map", self.get_clock().now().to_msg()
            for index, (x, y) in enumerate(points):
                pose = PoseStamped()
                pose.header = msg.header
                pose.pose.position.x, pose.pose.position.y = x, y
                yaw = goal[2] if index == len(points) - 1 else atan2(points[index + 1][1] - y, points[index + 1][0] - x)
                pose.pose.orientation.z, pose.pose.orientation.w = sin(yaw / 2), cos(yaw / 2)
                msg.poses.append(pose)
            self.path_pub.publish(msg)
            self.route = points
            self.route_index = 1
            self.marker_pub.publish(path_markers(msg, self.geometry))
            self.status(f"Path ready · {len(msg.poses)} poses")
        except ValueError as error:
            self.route = None
            self.status(f"Planning stopped: {error}")


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
