"""Fresh-feedback controller adapter, physical wheel RPM and body Twist outputs."""
from math import cos, hypot, isfinite, sin
import time

import numpy as np
from scipy.spatial import cKDTree
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from agilex_msgs.msg import ControlModeReport, WheelRpm
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, String

from differential_drive.kinematics import Geometry, wrap
from differential_drive.state_node import pose_of
from differential_planner.grid import FootprintGrid, Grid
from .controller import Follower, Parameters, collision_free, collision_source, sweep


class ControllerNode(Node):
    def __init__(self):
        super().__init__("differential_controller")
        defaults = {**Geometry().__dict__, **Parameters().__dict__, "max_rpm": 150.,
                    "require_session": True, "require_lidar": False, "collision_margin": .08,
                    "footprint_model": "circle"}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        p = {key: self.get_parameter(key).value for key in defaults}
        self.geometry = Geometry(**{key: p[key] for key in Geometry.__dataclass_fields__})
        self.follower = Follower(Parameters(**{key: p[key] for key in Parameters.__dataclass_fields__}))
        self.limit, self.require_session, self.require_lidar = p["max_rpm"], p["require_session"], p["require_lidar"]
        self.radius = self.geometry.radius + p["collision_margin"]
        if p["footprint_model"] not in ("circle", "oriented_rectangle"):
            raise ValueError("Unknown footprint model")
        self.rectangular = p["footprint_model"] == "oriented_rectangle"
        self.margin = p["collision_margin"]
        if self.rectangular:
            # The heading-aware planner verifies pivots at its line endpoints.
            from dataclasses import replace
            self.follower.p = replace(self.follower.p, stop_at_corners=True)
        self.pose, self.pose_at, self.grid = None, -float("inf"), None
        self.velocity = self.yaw_rate = 0.
        self.inhibited, self.inhibit_at = True, -float("inf")
        self.auto_enabled, self.mode_at = False, -float("inf")
        self.obstacles, self.obstacles_at = (), -float("inf")
        self.last, self.last_status = time.monotonic(), None
        self.map_stop = self.lidar_stop = True
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.rpm_pub = self.create_publisher(WheelRpm, "/vehicle/rpm_command", 1)
        self.twist_pub = self.create_publisher(TwistStamped, "/control/differential/cmd_vel", 1)
        self.preview_pub = self.create_publisher(Path, "/control/predicted_path", 1)
        self.status_pub = self.create_publisher(String, "/control/differential/status", latched)
        self.create_subscription(Path, "/planning/differential/path", self.path, latched)
        self.create_subscription(OccupancyGrid, "/planning/differential/costmap", self.costmap, latched)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.odometry, 1)
        self.create_subscription(Bool, "/vehicle/auto_inhibit", self.inhibit, latched)
        self.create_subscription(ControlModeReport, "/vehicle/status/control_mode", self.control_mode, 1)
        self.create_subscription(PointCloud2, "/perception/obstacle_points", self.lidar, 1)
        self.create_subscription(Bool, "/safety/collision_stop/map", lambda msg: setattr(self, "map_stop", msg.data), latched)
        self.create_subscription(Bool, "/safety/collision_stop/lidar", lambda msg: setattr(self, "lidar_stop", msg.data), latched)
        self.timer = self.create_timer(.05, self.tick)
        empty = Path()
        empty.header.frame_id = "map"
        self.preview_pub.publish(empty)

    def status(self, text):
        if text != self.last_status:
            self.last_status = text
            self.status_pub.publish(String(data=text))
            self.get_logger().info(text)

    def inhibit(self, msg):
        self.inhibited, self.inhibit_at = msg.data, time.monotonic()

    def control_mode(self, msg):
        self.auto_enabled = msg.mode == ControlModeReport.AUTONOMOUS
        self.mode_at = time.monotonic()

    def odometry(self, msg):
        try:
            if msg.header.frame_id != "map" or msg.child_frame_id != "base_link":
                raise ValueError("Odometry frame mismatch")
            pose = pose_of(msg.pose.pose)
            velocity, yaw_rate = msg.twist.twist.linear.x, msg.twist.twist.angular.z
            if not all(map(isfinite, (velocity, yaw_rate))):
                raise ValueError("Invalid velocity feedback")
            if self.pose is not None and (hypot(pose[0] - self.pose[0], pose[1] - self.pose[1]) > .5
                                         or abs(wrap(pose[2] - self.pose[2])) > .8):
                self.follower.clear()
                self.status("Pose reset/jump: send a new goal")
            self.pose, self.pose_at = pose, time.monotonic()
            self.velocity, self.yaw_rate = velocity, yaw_rate
        except ValueError:
            self.pose_at = -float("inf")

    def path(self, msg):
        try:
            if msg.header.frame_id != "map" or len(msg.poses) > 10000:
                raise ValueError("Invalid reference frame/size")
            self.follower.set_path([pose_of(point.pose) for point in msg.poses])
        except ValueError as error:
            self.follower.clear()
            self.status(str(error))
        # Replacement/cancellation commands zero immediately, before next tick.
        self.publish(0., 0.)

    def costmap(self, msg):
        try:
            if msg.header.frame_id != "map" or len(msg.data) != msg.info.width * msg.info.height:
                raise ValueError("Invalid costmap")
            pose = pose_of(msg.info.origin)
            self.grid = Grid(np.asarray(msg.data).reshape(msg.info.height, msg.info.width) != 0,
                             msg.info.resolution, pose)
        except (ValueError, TypeError):
            self.grid = None

    def lidar(self, msg):
        from sensor_msgs_py import point_cloud2
        if msg.header.frame_id != "base_link" or self.pose is None:
            self.obstacles_at = -float("inf")
            return
        try:
            x, y, yaw = self.pose
            c, s = cos(yaw), sin(yaw)
            self.obstacles = tuple((x + c * float(point[0]) - s * float(point[1]),
                                    y + s * float(point[0]) + c * float(point[1]))
                                   for point in point_cloud2.read_points(msg, field_names=("x", "y"), skip_nans=True))
            if self.obstacles:
                self.obstacles = cKDTree(self.obstacles)
            self.obstacles_at = time.monotonic()
        except (ValueError, TypeError, AssertionError, KeyError):
            self.obstacles_at = -float("inf")

    def publish(self, velocity, yaw_rate):
        left, right = self.geometry.rpm(velocity, yaw_rate, self.limit)
        velocity, yaw_rate = self.geometry.twist(left, right)
        # Include externally imposed stops and wheel saturation in the next
        # ramp step. Holding/releasing the bumper must not preload a fast start.
        self.follower.last_command = (velocity, yaw_rate)
        self.rpm_pub.publish(WheelRpm(left_rpm=left, right_rpm=right))
        msg = TwistStamped()
        msg.header.frame_id, msg.header.stamp = "base_link", self.get_clock().now().to_msg()
        msg.twist.linear.x, msg.twist.angular.z = velocity, yaw_rate
        self.twist_pub.publish(msg)
        preview = Path()
        preview.header.frame_id, preview.header.stamp = "map", msg.header.stamp
        if self.pose is not None and (abs(velocity) > 1e-6 or abs(yaw_rate) > 1e-6):
            for x, y, yaw in sweep(self.pose, velocity, yaw_rate, self.follower.p.acceleration,
                                   angular_acceleration=self.follower.p.angular_acceleration):
                point = PoseStamped()
                point.header = preview.header
                point.pose.position.x, point.pose.position.y = x, y
                point.pose.orientation.z, point.pose.orientation.w = sin(yaw / 2), cos(yaw / 2)
                preview.poses.append(point)
        self.preview_pub.publish(preview)

    def tick(self):
        now = time.monotonic()
        dt, self.last = min(max(now - self.last, .001), .1), now
        reason = None
        if self.pose is None or not 0 <= now - self.pose_at < .5:
            reason = "Waiting for fresh differential odometry"
        elif self.require_session and (self.inhibited or not 0 <= now - self.inhibit_at < .3):
            reason = "Autonomous input inhibited"
        elif self.require_session and (not self.auto_enabled or not 0 <= now - self.mode_at < .3):
            reason = "Waiting for ROS enable bumper"
        elif self.grid is None:
            reason = "Waiting for planner costmap"
        elif self.require_lidar and self.lidar_stop and not 0 <= now - self.obstacles_at < .5:
            reason = "Waiting for fresh LiDAR obstacle checks"
        if reason:
            self.publish(0., 0.)
            self.status(reason)
            return
        try:
            obstacles = self.obstacles if self.lidar_stop and now - self.obstacles_at < .5 else ()
            # Map checks can be disabled with the existing app switch. Planning
            # always retains footprint clearance; LiDAR is checked independently.
            grid = self.grid if self.map_stop else Grid(np.zeros_like(self.grid.blocked), self.grid.resolution, self.grid.origin)
            if self.rectangular:
                grid = FootprintGrid(grid, self.geometry, self.margin)
            safe = lambda v, w: collision_free(grid, self.pose, v, w, acceleration=self.follower.p.acceleration,
                                               angular_acceleration=self.follower.p.angular_acceleration,
                                               obstacles=obstacles, radius=self.radius)
            velocity, yaw_rate = self.follower.command(self.pose, self.velocity, self.yaw_rate, dt, collision_check=safe)
            for v, w in ((velocity, yaw_rate), (self.velocity, self.yaw_rate)):
                source = collision_source(grid, self.pose, v, w, acceleration=self.follower.p.acceleration,
                                          angular_acceleration=self.follower.p.angular_acceleration,
                                          obstacles=obstacles, radius=self.radius)
                if source:
                    self.publish(0., 0.)
                    self.status("Motion paused: map blocks footprint/braking sweep" if source == "map" else
                                "Motion paused: LiDAR points inside footprint/braking clearance")
                    return
            self.publish(velocity, yaw_rate)
            self.status("Goal reached" if self.follower.phase == "done" else
                        f"{self.follower.phase.capitalize()} · segment {self.follower.index}/{max(0, len(self.follower.path) - 1)}")
        except Exception as error:
            self.follower.clear()
            self.publish(0., 0.)
            self.status(f"Controller stopped: {error}")


def main(args=None):
    rclpy.init(args=args)
    node = ControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publish(0., 0.)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
