"""The app's ROS side: one node spun in a background thread.

Callbacks only store the latest messages (attribute assignment is atomic in
Python); the Qt thread reads them on its timers. Session commands go to the GUI
session manager (agilex_bringup/session_node.py), exactly as the RViz panel does.
"""
import math
import json
import threading
import time

import numpy as np

FEEDBACK_TIMEOUT = 0.5   # [s]
MANAGER_TIMEOUT = 2.0    # [s] status arrives at 4 Hz
MAX_LIDAR_POINTS = 6000
PEDESTRIAN_TIMEOUT = 0.3  # supervisor heartbeat, independent of the display-only HTTP client


def parse_pedestrian_decision(raw):
    """Validate runtime status before showing connected controls or release."""
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get('schema') != 'agilex.pedestrian_decision.v1':
        raise ValueError("Expected pedestrian supervisor object")
    for name in ("enabled", "stop_requested", "operator_release_required", "source_fresh"):
        if type(data.get(name)) is not bool:
            raise ValueError(f"Invalid pedestrian {name}")
    for name in ("state", "reason"):
        if not isinstance(data.get(name), str) or not data[name]:
            raise ValueError(f"Invalid pedestrian {name}")
    speed = data.get("speed_limit_mps")
    if type(speed) not in (int, float) or not math.isfinite(speed) or speed < 0:
        raise ValueError("Invalid pedestrian speed limit")
    for name in ("source_reason", "replan_state", "map_id"):
        if name in data and not isinstance(data[name], str):
            raise ValueError(f"Invalid pedestrian {name}")
    if "trailer" in data and type(data["trailer"]) is not bool:
        raise ValueError("Invalid pedestrian vehicle mode")
    boxes = data.get("retained_boxes", [])
    if not isinstance(boxes, list):
        raise ValueError("Invalid pedestrian collision boxes")
    for box in boxes:
        if (not isinstance(box, dict) or any(type(box.get(key)) not in (int, float)
                or not math.isfinite(box[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
                or box["xmin"] >= box["xmax"] or box["ymin"] >= box["ymax"]):
            raise ValueError("Invalid pedestrian collision box")
    circles = data.get('retained_circles', [])
    if not isinstance(circles, list):
        raise ValueError('Invalid pedestrian circles')
    for circle in circles:
        if (not isinstance(circle, dict) or any(type(circle.get(key)) not in (int, float)
                or not math.isfinite(circle[key]) for key in ('x', 'y', 'radius_m'))
                or circle['radius_m'] <= 0):
            raise ValueError('Invalid pedestrian circle')
    return data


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
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from agilex_msgs.msg import Control, ControlModeReport, SessionStatus, SteeringReport, TrailerState
        from agilex_msgs.srv import SessionCommand
        from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry, Path
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Bool, String
        from std_srvs.srv import Trigger
        from rcl_interfaces.srv import SetParametersAtomically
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
        self.hitch_calibration = Latest()
        self.hitch_points = Latest()
        self.hitch_reply = None
        self.pedestrian_decision = Latest()
        self.pedestrian_reply = None
        self.control_mode = Latest()
        self.command = Latest()        # (speed, steering)
        self.planner_status = {}       # planner id -> latest status text
        self.goal = None               # (x, y, yaw) of the last goal
        self.goal_sent = False         # since the session started
        self.pose_overlays_visible = True
        self.map_cloud = None          # (frame, Nx3 array)
        self.map_version = 0
        self.lidar = Latest()          # (frame, Nx3 array)
        self.obstacles = Latest()      # (frame, Nx3 array): what the LiDAR collision stop checks
        self.collision_stop = {"map": True, "lidar": True}
        self.collision_override = Latest()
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
        sub(String, "/safety/collision_override/status", self._collision_override_status, 1)
        sub(PoseStamped, "/planning/mission_planning/goal", self._goal, 1)
        sub(PointCloud2, "/map/pointcloud", self._map_cloud, latched)
        sub(PointCloud2, "/rslidar_points", self._lidar, qos_profile_sensor_data)
        sub(PointCloud2, "/hitch/selected_points", self._hitch_points, qos_profile_sensor_data)
        sub(PointCloud2, "/perception/obstacle_points", self._obstacles, qos_profile_sensor_data)
        sub(String, "/hitch/calibration_status", self._hitch_calibration, 1)
        sub(String, "/safety/pedestrian/decision", self._pedestrian_decision, 1)
        sub(MarkerArray, "/hitch_visualization", lambda m: self._markers("/hitch_visualization", m), 1)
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
        self._zero_client = node.create_client(Trigger, "/hitch/calibrate_zero")
        self._clear_goal_client = node.create_client(Trigger, "/agilex/session/clear_goal")
        self._pedestrian_release_client = node.create_client(Trigger, "/safety/pedestrian/release")
        self._pedestrian_reset_client = node.create_client(Trigger, "/safety/pedestrian/reset_source")
        self._hitch_parameters = node.create_client(SetParametersAtomically, "/hitch_angle_estimator/set_parameters_atomically")
        self._goal_pub = node.create_publisher(PoseStamped, "/planning/mission_planning/goal", 1)
        self._initial_pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        # Latched, so a planner started later still gets the switches.
        self._collision_pubs = {source: node.create_publisher(Bool, f"/safety/collision_stop/{source}", latched)
                                for source in self.collision_stop}
        self.Bool = Bool
        self._override_pub = node.create_publisher(Bool, "/safety/collision_override/command", 1)
        for source, on in self.collision_stop.items():
            self.set_collision_stop(source, on)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(node)
        self._running = True
        self._thread = threading.Thread(target=self._spin, daemon=True)

    # ------------------------------------------------------------ lifecycle

    def start(self):
        self._thread.start()

    def _spin(self):
        import rclpy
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
        if not self.pose_overlays_visible:
            self._clear_overlays()  # discard periodic old paths received while hidden
        self.pose_overlays_visible = True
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

    def _hitch_points(self, msg):
        from sensor_msgs_py.point_cloud2 import read_points_numpy
        points = read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        self.hitch_points.set((msg.header.frame_id, np.asarray(points, dtype=np.float32)))

    def _obstacles(self, msg):
        from sensor_msgs_py.point_cloud2 import read_points_numpy
        points = read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        self.obstacles.set((msg.header.frame_id, np.asarray(points, dtype=np.float32)))

    def _hitch_calibration(self, msg):
        try:
            self.hitch_calibration.set(json.loads(msg.data))
        except (ValueError, TypeError):
            pass

    def _pedestrian_decision(self, msg):
        try:
            self.pedestrian_decision.set(parse_pedestrian_decision(msg.data))
        except (ValueError, TypeError):
            self.pedestrian_decision.set(None)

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
        import rclpy
        try:
            return matrix(self.tf.lookup_transform(target, source, rclpy.time.Time()).transform)
        except Exception:
            return None

    # ------------------------------------------------------------ commands

    def pedestrian_action(self, *, reset_source=False):
        """Request explicit operator action; never publish a motion command."""
        latest = self.pedestrian_decision
        data = latest.value
        if not (latest.fresh(PEDESTRIAN_TIMEOUT) and data and (data["enabled"] or reset_source)):
            self.pedestrian_reply = (False, "Pedestrian supervisor is unavailable.")
            return
        if not reset_source and not (data["stop_requested"] and data["operator_release_required"]):
            self.pedestrian_reply = (False, "Supervisor is not requesting operator release.")
            return
        client = self._pedestrian_reset_client if reset_source else self._pedestrian_release_client
        if not client.service_is_ready():
            self.pedestrian_reply = (False, "Pedestrian supervisor service is unavailable.")
            return
        from std_srvs.srv import Trigger

        self.pedestrian_reply = (True, "Requesting source reset…" if reset_source else "Requesting hold release…")

        def done(future):
            try:
                result = future.result()
                self.pedestrian_reply = (bool(result.success), result.message)
            except Exception as error:
                self.pedestrian_reply = (False, str(error))

        client.call_async(Trigger.Request()).add_done_callback(done)

    def clear_map(self):
        self._clear_overlays()
        client = getattr(self, '_clear_goal_client', None)
        if client is not None and client.service_is_ready():
            from std_srvs.srv import Trigger
            client.call_async(Trigger.Request())

    def _clear_overlays(self):
        """Clear displayed pose/goal history; a new goal starts new overlays.

        Never reset localization or send a replacement driving goal.
        Periodic old paths stay hidden after clearing.
        """
        self.pose_overlays_visible = False
        self.goal = None
        self.goal_sent = False
        self.paths = {name: Latest() for name in self.paths}
        self.markers = {key: marker for key, marker in self.markers.items()
                        if key[0] in ('/viz/vehicle', '/hitch_visualization')}

    def calibrate_hitch(self, settings=None):
        from std_srvs.srv import Trigger
        from rcl_interfaces.srv import SetParametersAtomically
        from rclpy.parameter import Parameter
        status = self.status.value
        if not (self.connected() and status.mode == 'robot' and status.trailer and status.state in (2, 6)):
            self.hitch_reply = (False, 'Start a trailer sensor recording or observation session first.')
            return
        client = self._zero_client if settings is None else self._hitch_parameters
        if not client.service_is_ready():
            self.hitch_reply = (False, 'Hitch estimator is not available yet.')
            return
        if settings is None:
            request = Trigger.Request()
        else:
            request = SetParametersAtomically.Request(parameters=[
                Parameter(key, value=float(value)).to_parameter_msg() for key, value in settings.items()])
        self.hitch_reply = (True, 'Saving calibration…')
        def done(future):
            try:
                response = future.result()
                self.hitch_reply = ((response.success, response.message) if settings is None else
                                    (response.result.successful, 'Settings saved. Set straight / zero again.' if response.result.successful
                                     else response.result.reason))
            except Exception as error:
                self.hitch_reply = (False, str(error))
        client.call_async(request).add_done_callback(done)

    def set_collision_stop(self, source, on):
        """Switch the V5 planner's collision stop for "map" walls or "lidar" obstacles."""
        self.collision_stop[source] = bool(on)
        self._collision_pubs[source].publish(self.Bool(data=bool(on)))

    def _collision_override_status(self, msg):
        try:
            data = json.loads(msg.data)
            if (type(data.get("active")) is not bool or type(data.get("available")) is not bool
                    or data.get("source") not in ("", "map", "lidar")
                    or data.get("blocked_reason", "") not in ("", "pedestrian_hold")
                    or any(type(data.get(key)) not in (int, float) or not math.isfinite(data[key])
                           or data[key] < 0 for key in ("seconds", "metres"))):
                return
        except (ValueError, TypeError, AttributeError):
            return
        self.collision_override.set(data)

    def ignore_current_obstacle(self, ignore=True):
        self._override_pub.publish(self.Bool(data=bool(ignore)))

    def send(self, command, **fields):
        request = self.Command.Request(command=getattr(self.Command.Request, command), **fields)
        if not self._client.service_is_ready():
            self.reply = (False, "Session manager not running. Start the app with ./launch.sh.")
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
