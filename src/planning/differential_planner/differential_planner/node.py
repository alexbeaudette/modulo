"""Latched path + footprint-inflated costmap, using the stack's goal/pose topics."""
from math import atan2, cos, sin
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

from differential_drive.kinematics import Geometry
from differential_drive.state_node import pose_of
from .grid import load_map
from .planner import plan, round_corners
from .visualization import path_markers


class PlannerNode(Node):
    def __init__(self):
        super().__init__("planner")
        defaults = {**Geometry().__dict__, "map_file": "", "resolution": .05, "collision_margin": .08,
                    "corner_distance": .45}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        p = {key: self.get_parameter(key).value for key in defaults}
        geometry = Geometry(**{key: p[key] for key in Geometry.__dataclass_fields__})
        self.geometry, self.corner_distance = geometry, p["corner_distance"]
        self.grid = load_map(p["map_file"], p["resolution"]).inflated(geometry.radius + p["collision_margin"])
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pub = self.create_publisher(Path, "/planning/differential/path", qos)
        self.map_pub = self.create_publisher(OccupancyGrid, "/planning/differential/costmap", qos)
        self.status_pub = self.create_publisher(String, "/planning/differential/status", qos)
        self.marker_pub = self.create_publisher(MarkerArray, "/planning/differential/markers", qos)
        self.pose, self.pose_at, self.pending = None, -float("inf"), None
        self.last_status = None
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
        self.map_pub.publish(msg)
        self.status("Ready for a differential goal")

    def status(self, text):
        if text != self.last_status:
            self.last_status = text
            self.status_pub.publish(String(data=text))
            self.get_logger().info(text)

    def odometry(self, msg):
        try:
            if msg.header.frame_id != "map" or msg.child_frame_id != "base_link":
                raise ValueError("Invalid odometry frame")
            self.pose = pose_of(msg.pose.pose)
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
        try:
            if msg.header.frame_id != "map":
                raise ValueError("Goal must be in map")
            self.pending = pose_of(msg.pose)
            self.status("Stopping before planning")
        except ValueError as error:
            self.status(str(error))

    def tick(self):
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
            points = round_corners(self.grid, plan(self.grid, self.pose, goal), self.corner_distance)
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
            self.marker_pub.publish(path_markers(msg, self.geometry))
            self.status(f"Path ready · {len(msg.poses)} poses")
        except ValueError as error:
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
