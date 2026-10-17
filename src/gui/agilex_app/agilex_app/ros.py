"""The app's ROS side: one node spun in a background thread.

Callbacks only store the latest messages (attribute assignment is atomic in
Python); the Qt thread reads them on its timers. Session commands go to the GUI
session manager (agilex_bringup/session_node.py), exactly as the RViz panel does.
"""
import math
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

FEEDBACK_TIMEOUT = 0.5   # [s]
MANAGER_TIMEOUT = 2.0    # [s] status arrives at 4 Hz
MAX_LIDAR_POINTS = 6000


class Latest:
    """A value and when it arrived."""
    __slots__ = ("value", "at")

    def __init__(self, value=None):
        self.value, self.at = value, -math.inf

    def set(self, value):
        self.value, self.at = value, time.monotonic()

    def fresh(self, seconds):
        return self.value is not None and time.monotonic() - self.at < seconds


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def matrix(transform):
    """4x4 homogeneous matrix of a geometry_msgs/Transform."""
    t, q = transform.translation, transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), t.x],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), t.y],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), t.z],
        [0.0, 0.0, 0.0, 1.0]])


def path_points(msg):
    return np.array([(p.pose.position.x, p.pose.position.y) for p in msg.poses], dtype=float).reshape(-1, 2)


class RosBridge:
    def __init__(self):
        from agilex_msgs.msg import Control, ControlModeReport, SessionStatus, SteeringReport, TrailerState
        from agilex_msgs.srv import SessionCommand
        from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry, Path
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import String
        from tf2_ros import Buffer, TransformListener
        from visualization_msgs.msg import MarkerArray

        self.node = node = Node("agilex_app")
        self.Command, self.Status = SessionCommand, SessionStatus
        self.Pose, self.InitialPose = PoseStamped, PoseWithCovarianceStamped
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status = Latest()
        self.odometry = Latest()       # (x, y, yaw, speed)
        self.steering = Latest()
        self.hitch = Latest()
        self.control_mode = Latest()
        self.command = Latest()        # (speed, steering)
        self.planner_status = {}       # planner id -> latest status text
        self.goal = None               # (x, y, yaw) of the last goal
        self.goal_sent = False         # since the session started
        self.map_cloud = None          # (frame, Nx3 array)
        self.map_version = 0
        self.lidar = Latest()          # (frame, Nx3 array)
        self.paths = {name: Latest() for name in ("planned", "trailer", "prediction")}
        self.markers = {}              # (topic, ns, id) -> Marker
        self.descriptions = {"vehicle": None, "goal": None}
        self.reply = None              # (accepted, message) of the last command

        sub = node.create_subscription
        sub(SessionStatus, "/agilex/session/status", self.status.set, latched)
        sub(Odometry, "/localization/kinematic_state", self._odometry, 1)
        sub(SteeringReport, "/vehicle/status/steering_status", lambda m: self.steering.set(m.steering_tire_angle), 1)
        sub(TrailerState, "/vehicle/trailer_state", lambda m: self.hitch.set(m.hitch_angle), 1)
        sub(ControlModeReport, "/vehicle/status/control_mode", lambda m: self.control_mode.set(m.mode), 1)
        sub(Control, "/control/command/control_cmd",
            lambda m: self.command.set((m.longitudinal.velocity, m.lateral.steering_tire_angle)), 1)
        sub(String, "/planning/hybrid_astar/status", lambda m: self.planner_status.update(truck_hybrid_astar=m.data),
            latched)
        sub(String, "/planner/status", lambda m: self.planner_status.update(v5_planner=m.data), latched)
        sub(PoseStamped, "/planning/mission_planning/goal", self._goal, 1)
        sub(PointCloud2, "/map/pointcloud", self._map_cloud, latched)
        sub(PointCloud2, "/rslidar_points", self._lidar, qos_profile_sensor_data)
        sub(Path, "/viz/truck_reference", lambda m: self.paths["planned"].set(path_points(m)), latched)
        sub(Path, "/planning/planner/trailer_path", lambda m: self.paths["trailer"].set(path_points(m)), latched)
        sub(Path, "/control/predicted_path", lambda m: self.paths["prediction"].set(path_points(m)), 1)
        for topic in ("/planner/markers", "/planning/hybrid_astar/markers"):
            sub(MarkerArray, topic, lambda m, topic=topic: self._markers(topic, m), latched)
        sub(MarkerArray, "/viz/vehicle", lambda m: self._markers("/viz/vehicle", m), 1)
        sub(String, "/robot_description", lambda m: self.descriptions.update(vehicle=m.data), latched)
        sub(String, "/goal/robot_description", lambda m: self.descriptions.update(goal=m.data), latched)

        self.tf = Buffer()
        self._listener = TransformListener(self.tf, node)
        self._client = node.create_client(SessionCommand, "/agilex/session/command")
        self._goal_pub = node.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)
        self._initial_pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(node)
        self._running = True
        self._thread = threading.Thread(target=self._spin, daemon=True)

    # ------------------------------------------------------------ lifecycle

    def start(self):
        self._thread.start()

    def _spin(self):
        while self._running and rclpy.ok():
            self._executor.spin_once(timeout_sec=0.1)

    def shutdown(self):
        self._running = False
        self._thread.join(timeout=2.0)
        self._executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()

    # ------------------------------------------------------------ callbacks

    def _odometry(self, msg):
        p = msg.pose.pose
        self.odometry.set((p.position.x, p.position.y, yaw_of(p.orientation), msg.twist.twist.linear.x))

    def _goal(self, msg):
        self.goal = (msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose.orientation))
        self.goal_sent = True

    def _map_cloud(self, msg):
        from sensor_msgs_py.point_cloud2 import read_points_numpy

        points = read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        self.map_cloud = (msg.header.frame_id or "map", np.asarray(points, dtype=np.float32))
        self.map_version += 1

    def _lidar(self, msg):
        from sensor_msgs_py.point_cloud2 import read_points_numpy

        points = read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        stride = max(1, len(points) // MAX_LIDAR_POINTS)
        self.lidar.set((msg.header.frame_id, np.asarray(points[::stride], dtype=np.float32)))

    def _markers(self, topic, msg):
        markers = dict(self.markers)
        for marker in msg.markers:
            if marker.action == marker.DELETEALL:
                markers = {key: value for key, value in markers.items() if key[0] != topic}
            elif marker.action == marker.DELETE:
                markers.pop((topic, marker.ns, marker.id), None)
            else:
                markers[(topic, marker.ns, marker.id)] = marker
        self.markers = markers

    # ------------------------------------------------------------ queries

    def connected(self):
        return self.status.fresh(MANAGER_TIMEOUT)

    def transform(self, target, source):
        """Latest target <- source transform as a 4x4 matrix, or None."""
        try:
            return matrix(self.tf.lookup_transform(target, source, rclpy.time.Time()).transform)
        except Exception:
            return None

    # ------------------------------------------------------------ commands

    def send(self, command, **fields):
        request = self.Command.Request(command=getattr(self.Command.Request, command), **fields)
        if not self._client.service_is_ready():
            self.reply = (False, "Session manager not running. Start the app with ./scripts/app.sh.")
            return

        def done(future):
            try:
                response = future.result()
                self.reply = (bool(response.accepted), response.message)
            except Exception as error:
                self.reply = (False, str(error))
        self._client.call_async(request).add_done_callback(done)

    def publish_pose(self, goal, x, y, yaw):
        stamp = self.node.get_clock().now().to_msg()
        msg = self.Pose() if goal else self.InitialPose()
        msg.header.frame_id, msg.header.stamp = "map", stamp
        pose = msg.pose if goal else msg.pose.pose
        pose.position.x, pose.position.y = float(x), float(y)
        pose.orientation.z, pose.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        if goal:
            self._goal_pub.publish(msg)
        else:
            msg.pose.covariance[0] = msg.pose.covariance[7] = 0.25
            msg.pose.covariance[35] = math.radians(15) ** 2
            self._initial_pub.publish(msg)
