"""Localization: wheel/IMU dead reckoning corrected by lidar scan-to-map ICP.

Replaces AgileX's NDT scan matcher + EKF + pose initializer for this stack.

Two layers, kept separate so slow ICP never stalls the pose output:

* **Dead reckoning** integrates the signed wheel speed
  (``/vehicle/status/velocity_status``) and the yaw rate (IMU gyro z, or the
  vehicle's kinematic ``heading_rate`` when the IMU is missing) into a private
  ``odom`` frame, on every velocity message (50 Hz). It is smooth and never
  jumps, but drifts.
* **Scan matching** aligns the latest lidar scan to the map with
  point-to-plane ICP, starting from the dead-reckoned pose at the scan's
  stamp. A match only ever updates the ``map -> odom`` correction, so the
  published pose stays smooth between scans, and scans that arrive late are
  still applied at the right time (the odom pose at the scan stamp comes from
  a short history).

Published pose = ``T_map_odom @ T_odom_base``, as ``/localization/kinematic_state``
and TF ``map -> base_link``. There is no ``odom`` frame in TF: the planner and
controllers only need ``map -> base_link``.

Lifecycle: nothing is published until a pose is set (``/initialpose`` from
RViz, or the ``initial_pose`` parameter). With scan matching on, the first
scan(s) after that run a wide initial alignment (several headings) and the
pose is only published once one succeeds, so a controller never acts on an
unverified click.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from math import atan2, cos, degrees, isfinite, pi, sin

import numpy as np
import rclpy
from rclpy.exceptions import ParameterUninitializedException
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time

from .pcd_io import load_pcd_xyz, voxel_downsample
from .scan_matcher import MatchResult, ScanMatcher, blend_toward, pose_from_xyz_yaw, transform_points, yaw_of

# Scan-matching states.
_UNINITIALIZED = "uninitialized"
_ALIGNING = "aligning"  # pose set, waiting for a scan to confirm it
_TRACKING = "tracking"


@dataclass
class _Stamped:
    value: float
    stamp_s: float


def _wrap(angle: float) -> float:
    return (angle + pi) % (2.0 * pi) - pi


def _planar(x: float, y: float, yaw: float) -> np.ndarray:
    return pose_from_xyz_yaw(x, y, 0.0, yaw)


def _quaternion_from_matrix(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """(x, y, z, w) of a rotation matrix (Shepperd's method)."""
    m = rotation
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        return (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    if m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        return ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
    return ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)


def xyz_from_cloud(msg) -> np.ndarray:
    """(N, 3) float64 x, y, z of a PointCloud2, NaNs dropped, any field layout.

    ``sensor_msgs_py.point_cloud2.read_points_numpy`` refuses clouds whose
    fields have mixed types (nebula/AgileX clouds carry uint8 intensity and
    uint16 channel next to float32 x/y/z), and ``read_points`` is a slow
    per-point path. A structured dtype over just the x/y/z offsets reads any
    layout at numpy speed.
    """
    fields = {field.name: field for field in msg.fields}
    formats = {7: "f4", 8: "f8"}  # sensor_msgs/PointField FLOAT32, FLOAT64
    try:
        kinds = [formats[fields[name].datatype] for name in ("x", "y", "z")]
    except KeyError as error:
        raise ValueError(f"cloud needs float32/float64 x, y, z fields (missing or unsupported: {error})") from error
    order = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [order + kind for kind in kinds],
            "offsets": [fields[name].offset for name in ("x", "y", "z")],
            "itemsize": msg.point_step,
        }
    )
    rows = max(int(msg.height), 1)
    row_points = int(msg.width)
    data = memoryview(msg.data)
    if msg.row_step == row_points * msg.point_step:
        records = np.frombuffer(data, dtype=dtype, count=rows * row_points)
    else:  # padded rows (organized clouds): read row by row
        records = np.concatenate(
            [np.frombuffer(data[r * msg.row_step:], dtype=dtype, count=row_points) for r in range(rows)]
        )
    xyz = np.stack([records["x"], records["y"], records["z"]], axis=1).astype(np.float64)
    return xyz[np.all(np.isfinite(xyz), axis=1)]


def _matrix_from_transform(transform) -> np.ndarray:
    t = transform.translation
    q = transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    matrix = np.eye(4)
    matrix[:3, :3] = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix[:3, 3] = (t.x, t.y, t.z)
    return matrix


class LocalizationNode(Node):
    def __init__(self) -> None:
        super().__init__("localization")
        self._declare_parameters()
        p = self._param

        self.map_frame = str(p("map_frame"))
        self.base_frame = str(p("base_frame"))
        self.scan_matching_enabled = bool(p("scan_matching_enabled"))
        self.planar = bool(p("planar_mode"))

        # --- map -----------------------------------------------------------
        self.matcher: ScanMatcher | None = None
        map_path = str(p("map_pcd_path"))
        if map_path:
            started = time.monotonic()
            self.matcher = ScanMatcher(
                load_pcd_xyz(map_path),
                map_voxel_m=float(p("map_voxel_m")),
                normal_k=int(p("normal_k")),
                normal_max_radius_m=float(p("normal_max_radius_m")),
                max_correspondence_schedule_m=tuple(float(d) for d in p("icp_max_correspondence_schedule_m")),
                max_iterations_per_stage=int(p("icp_max_iterations_per_stage")),
                huber_delta_m=float(p("icp_huber_delta_m")),
                inlier_distance_m=float(p("inlier_distance_m")),
                inlier_plane_m=float(p("inlier_plane_m")),
            )
            self.get_logger().info(
                f"map {map_path}: {self.matcher.points.shape[0]} points after "
                f"{p('map_voxel_m')} m voxel ({time.monotonic() - started:.1f} s); "
                f"scan height band {p('scan_min_z_m'):.3f}..{p('scan_max_z_m'):.3f} m in {self.base_frame}"
            )
        elif self.scan_matching_enabled:
            self.get_logger().error("scan_matching_enabled but map_pcd_path is empty: dead reckoning only")
            self.scan_matching_enabled = False

        # --- state (guarded by _lock) ----------------------------------------
        self._lock = threading.Lock()
        self._state = _UNINITIALIZED
        self._odom = [0.0, 0.0, 0.0]  # dead-reckoned x, y, yaw in the odom frame
        self._odom_stamp_s: float | None = None
        self._history: deque[tuple[float, float, float, float]] = deque()
        self._T_map_odom: np.ndarray | None = None
        self._speed = _Stamped(0.0, -1.0)
        self._kinematic_yaw_rate = 0.0
        self._imu_yaw_rate = _Stamped(0.0, -1.0)
        self._yaw_rate = 0.0
        self._gyro_bias = 0.0
        self._still_since_s: float | None = None
        self._trailer_hitch = _Stamped(0.0, -1.0)
        self._last_accept_s: float | None = None
        self._last_scan_s: float | None = None
        self._align_attempts = 0
        self._stats = {"scans": 0, "accepted": 0, "time_ms": 0.0, "inlier": 0.0, "rmse": 0.0}
        self._imu_rotation: np.ndarray | None = None
        self._lidar_extrinsics: dict[str, np.ndarray] = {}

        # --- ROS interfaces ----------------------------------------------------
        from agilex_msgs.msg import TrailerState, VelocityReport
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu, PointCloud2
        from std_msgs.msg import Float32MultiArray
        from tf2_ros import Buffer, TransformBroadcaster, TransformListener

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._tf_broadcaster = TransformBroadcaster(self)

        self.create_subscription(VelocityReport, str(p("velocity_topic")), self._on_velocity, 50)
        self.create_subscription(Imu, str(p("imu_topic")), self._on_imu, qos_profile_sensor_data)
        self.create_subscription(TrailerState, str(p("trailer_state_topic")), self._on_trailer_state, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self._on_initial_pose, 1)
        if self.scan_matching_enabled:
            # Bundled LiDAR drivers offer reliable delivery. A latest-only
            # reliable reader avoids losing entire fragmented clouds under load.
            self.create_subscription(
                PointCloud2, str(p("lidar_topic")), self._on_scan, 1
            )
        self._odometry_pub = self.create_publisher(Odometry, "/localization/kinematic_state", 10)
        self._aligned_pub = self.create_publisher(PointCloud2, "/localization/scan_matching/aligned_cloud", 1)
        self._score_pub = self.create_publisher(Float32MultiArray, "/localization/scan_matching/score", 10)
        self._odometry_type = Odometry
        self._score_type = Float32MultiArray

        rate = max(float(p("publish_rate_hz")), 1.0)
        self.create_timer(1.0 / rate, self._publish)
        self.create_timer(1.0, self._log_status)

        # ICP runs in its own thread on the latest scan only.
        self._pending_scan = None
        self._scan_ready = threading.Condition()
        self._running = True
        self._worker = threading.Thread(target=self._scan_worker, daemon=True)
        self._worker.start()

        try:
            initial = p("initial_pose")
        except ParameterUninitializedException:  # not set: wait for /initialpose
            initial = None
        if initial is not None and len(initial) == 4:
            x, y, z, yaw = (float(v) for v in initial)
            self._set_pose(x, y, None if np.isnan(z) else z, yaw, "initial_pose parameter")

    # ------------------------------------------------------------------ params
    def _declare_parameters(self) -> None:
        defaults = {
            "map_frame": "map",
            "base_frame": "base_link",
            "map_pcd_path": "",
            "publish_rate_hz": 50.0,
            "velocity_topic": "/vehicle/status/velocity_status",
            "imu_topic": "/sensing/imu/imu_data",
            "lidar_topic": "/rslidar_points",
            "trailer_state_topic": "/vehicle/trailer_state",
            "use_imu": True,
            "imu_timeout_s": 0.3,
            "velocity_timeout_s": 0.5,
            "require_velocity": False,
            "require_imu": False,
            "scan_match_timeout_s": 0.0,
            "gyro_bias_estimation": True,
            "scan_matching_enabled": True,
            "planar_mode": False,
            "map_voxel_m": 0.2,
            "normal_k": 12,
            "normal_max_radius_m": 1.0,
            "scan_voxel_m": 0.3,
            "scan_max_points": 3000,
            "scan_min_range_m": 1.0,
            "scan_max_range_m": 40.0,
            "scan_min_z_m": -100.0,
            "scan_max_z_m": 100.0,
            "self_filter_box": [-0.5, 1.1, -0.5, 0.5],
            "trailer_filter_enabled": True,
            "trailer_state_timeout_s": 1.0,
            "hitch_offset_m": 0.28,
            "trailer_wheelbase_m": 2.75,
            "trailer_front_overhang_m": 0.395,
            "trailer_rear_overhang_m": 0.51,
            "trailer_width_m": 0.62,
            "trailer_filter_margin_m": 0.15,
            "icp_max_correspondence_schedule_m": [1.5, 0.8, 0.4],
            "icp_max_iterations_per_stage": 10,
            "icp_huber_delta_m": 0.1,
            "inlier_distance_m": 0.4,
            "inlier_plane_m": 0.1,
            "min_inlier_ratio": 0.5,
            "max_rmse_m": 0.12,
            "init_min_inlier_ratio": 0.6,
            "init_yaw_offsets_deg": [0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0],
            "correction_gain": 0.5,
            "max_correction_m": 0.5,
            "max_correction_deg": 5.0,
            "lost_correction_growth_mps": 0.3,
            "ground_lookup_radius_m": 1.0,
            "ground_lookup_percentile": 5.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        # [x, y, z, yaw]; unset by default. z = NaN means "look up the ground".
        self.declare_parameter("initial_pose", Parameter.Type.DOUBLE_ARRAY)

    def _param(self, name: str):
        return self.get_parameter(name).value

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1.0e-9

    # ------------------------------------------------------------- inputs
    def _on_velocity(self, msg) -> None:
        stamp_s = Time.from_msg(msg.header.stamp).nanoseconds * 1.0e-9
        if stamp_s == 0.0:
            stamp_s = self._now_s()
        speed = float(msg.longitudinal_velocity)
        if not all(isfinite(v) for v in (speed, msg.heading_rate, stamp_s)):
            return
        with self._lock:
            self._speed = _Stamped(speed, stamp_s)
            self._kinematic_yaw_rate = float(msg.heading_rate)
            yaw_rate = self._current_yaw_rate(stamp_s)
            self._update_gyro_bias(speed, stamp_s)
            self._integrate(stamp_s, speed, yaw_rate)

    def _current_yaw_rate(self, now_s: float) -> float:
        imu = self._imu_yaw_rate
        if self._param("use_imu") and imu.stamp_s >= 0.0 and 0 <= now_s - imu.stamp_s <= float(self._param("imu_timeout_s")):
            return imu.value - self._gyro_bias
        return self._kinematic_yaw_rate

    def _update_gyro_bias(self, speed: float, now_s: float) -> None:
        """Learn the gyro z bias while the robot stands still.

        A still robot reads zero speed and zero kinematic yaw rate; after one
        second of that, the gyro's mean is its bias. A slow low-pass keeps one
        bump from moving it.
        """
        if not self._param("gyro_bias_estimation") or self._imu_yaw_rate.stamp_s < 0.0:
            return
        if abs(speed) > 1.0e-3 or abs(self._kinematic_yaw_rate) > 1.0e-3:
            self._still_since_s = None
            return
        if self._still_since_s is None:
            self._still_since_s = now_s
            return
        if now_s - self._still_since_s >= 1.0 and 0 <= now_s - self._imu_yaw_rate.stamp_s < 0.3:
            self._gyro_bias += 0.02 * (self._imu_yaw_rate.value - self._gyro_bias)

    def _integrate(self, stamp_s: float, speed: float, yaw_rate: float) -> None:
        if self._odom_stamp_s is not None:
            dt = stamp_s - self._odom_stamp_s
            if dt < 0.0:  # out-of-order or clock reset (bag loop): restart the history
                self._history.clear()
            elif dt < 0.5:
                x, y, yaw = self._odom
                mid = yaw + 0.5 * yaw_rate * dt
                self._odom = [x + speed * cos(mid) * dt, y + speed * sin(mid) * dt, _wrap(yaw + yaw_rate * dt)]
        self._odom_stamp_s = stamp_s
        self._yaw_rate = yaw_rate
        self._history.append((stamp_s, *self._odom))
        while self._history and stamp_s - self._history[0][0] > 2.0:
            self._history.popleft()

    def _on_imu(self, msg) -> None:
        stamp_s = Time.from_msg(msg.header.stamp).nanoseconds * 1.0e-9 or self._now_s()
        if msg.angular_velocity_covariance[0] == -1 or not all(isfinite(v) for v in
                (msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z)):
            return
        rotation = self._imu_rotation_for(msg.header.frame_id)
        if rotation is None:
            return
        omega = rotation @ np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        with self._lock:
            self._imu_yaw_rate = _Stamped(float(omega[2]), stamp_s)

    def _imu_rotation_for(self, frame_id: str) -> np.ndarray | None:
        if self._imu_rotation is not None:
            return self._imu_rotation
        if not frame_id or frame_id == self.base_frame:
            self._imu_rotation = np.eye(3)
            return self._imu_rotation
        try:
            transform = self._tf_buffer.lookup_transform(self.base_frame, frame_id, Time())
        except Exception as error:  # tf2 raises several exception types
            self.get_logger().warning(
                f"no TF {self.base_frame} <- {frame_id} for the IMU yet ({error}); using wheel yaw rate",
                throttle_duration_sec=5.0,
            )
            return None
        self._imu_rotation = _matrix_from_transform(transform.transform)[:3, :3]
        return self._imu_rotation

    def _on_trailer_state(self, msg) -> None:
        with self._lock:
            self._trailer_hitch = _Stamped(float(msg.hitch_angle), self._now_s())

    def _on_initial_pose(self, msg) -> None:
        if msg.header.frame_id not in ("", self.map_frame):
            self.get_logger().error(
                f"/initialpose is in frame '{msg.header.frame_id}', expected '{self.map_frame}'. "
                "Set the RViz/Foxglove fixed frame to map and publish again."
            )
            return
        pose = msg.pose.pose
        q = pose.orientation
        yaw = atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self._set_pose(pose.position.x, pose.position.y, None, yaw, "/initialpose")

    def _set_pose(self, x: float, y: float, z: float | None, yaw: float, source: str) -> None:
        if z is None:
            z = 0.0
            if self.matcher is not None and not self.planar:
                ground = self.matcher.ground_height(
                    x, y, float(self._param("ground_lookup_radius_m")), float(self._param("ground_lookup_percentile"))
                )
                if ground is not None:
                    z = ground
        T_map_base = pose_from_xyz_yaw(x, y, z, yaw)
        with self._lock:
            self._T_map_odom = T_map_base @ np.linalg.inv(_planar(*self._odom))
            self._state = _ALIGNING if self.scan_matching_enabled else _TRACKING
            self._align_attempts = 0
            self._last_accept_s = None
        self.get_logger().info(
            f"pose set from {source}: x={x:.2f} y={y:.2f} z={z:.2f} yaw={degrees(yaw):.1f} deg"
            + (" - aligning to the map on the next scan" if self.scan_matching_enabled else "")
        )

    # ------------------------------------------------------------- scans
    def _on_scan(self, msg) -> None:
        with self._scan_ready:
            self._pending_scan = msg
            self._scan_ready.notify()

    def _scan_worker(self) -> None:
        while self._running:
            with self._scan_ready:
                while self._pending_scan is None and self._running:
                    self._scan_ready.wait(timeout=0.5)
                msg, self._pending_scan = self._pending_scan, None
            if msg is None:
                continue
            try:
                self._process_scan(msg)
            except Exception as error:  # keep the worker alive on a bad scan
                self.get_logger().error(f"scan processing failed: {error}", throttle_duration_sec=2.0)

    def _process_scan(self, msg) -> None:
        stamp_s = Time.from_msg(msg.header.stamp).nanoseconds * 1.0e-9
        with self._lock:
            state = self._state
            self._last_scan_s = self._now_s()
        if state == _UNINITIALIZED or self.matcher is None:
            return
        extrinsic = self._lidar_extrinsic(msg.header.frame_id)
        if extrinsic is None:
            return
        scan = self._prepare_scan(msg, extrinsic)
        if scan.shape[0] < 50:
            self.get_logger().warning(f"only {scan.shape[0]} usable scan points; skipping", throttle_duration_sec=2.0)
            return

        with self._lock:
            T_odom_base = self._odom_at(stamp_s)
            T_map_odom = self._T_map_odom.copy()
            last_accept_s = self._last_accept_s
        prediction = T_map_odom @ T_odom_base

        started = time.monotonic()
        if state == _ALIGNING:
            result = self.matcher.initial_alignment(
                scan, prediction, tuple(float(v) for v in self._param("init_yaw_offsets_deg")), planar=self.planar
            )
            accepted = self._good_match(result, float(self._param("init_min_inlier_ratio")))
        else:
            result = self.matcher.align(scan, prediction, planar=self.planar)
            accepted = self._good_match(result, float(self._param("min_inlier_ratio"))) and self._plausible_jump(
                prediction, result.pose, stamp_s, last_accept_s
            )
        elapsed_ms = (time.monotonic() - started) * 1000.0

        with self._lock:
            # A new /initialpose while ICP ran wins over this result.
            if self._state == state and np.array_equal(self._T_map_odom, T_map_odom):
                if accepted:
                    # Tracking applies only part of each correction, so a single
                    # off match (a fast turn smears the scan; it is not deskewed)
                    # moves the published pose a few centimetres, not a step
                    # the controller reacts to. The initial alignment is applied
                    # in full.
                    gain = 1.0 if state == _ALIGNING else float(self._param("correction_gain"))
                    corrected = blend_toward(prediction, result.pose, gain)
                    self._T_map_odom = corrected @ np.linalg.inv(T_odom_base)
                    self._last_accept_s = stamp_s
                    if state == _ALIGNING:
                        self._state = _TRACKING
                elif state == _ALIGNING:
                    self._align_attempts += 1
            stats = self._stats
            stats["scans"] += 1
            stats["accepted"] += int(accepted)
            stats["time_ms"] += elapsed_ms
            stats["inlier"] += result.inlier_ratio
            stats["rmse"] += result.rmse if np.isfinite(result.rmse) else 0.0
            attempts = self._align_attempts

        if state == _ALIGNING:
            if accepted:
                self.get_logger().info(
                    f"initial alignment ok: inliers {result.inlier_ratio:.2f}, rmse {result.rmse:.3f} m, "
                    f"x={result.pose[0, 3]:.2f} y={result.pose[1, 3]:.2f} yaw={degrees(yaw_of(result.pose)):.1f} deg"
                )
            elif attempts % 10 == 1:
                self.get_logger().warning(
                    f"initial alignment failed (inliers {result.inlier_ratio:.2f} need >= "
                    f"{self._param('init_min_inlier_ratio'):.2f}, rmse {result.rmse:.3f} m need <= "
                    f"{self._param('max_rmse_m'):.3f} m); retrying. "
                    "Check /initialpose and scan/map height bands if this persists."
                )
        self._publish_match(msg.header.stamp, scan, result, elapsed_ms, accepted)

    def _lidar_extrinsic(self, frame_id: str) -> np.ndarray | None:
        cached = self._lidar_extrinsics.get(frame_id)
        if cached is not None:
            return cached
        if frame_id == self.base_frame:
            extrinsic = np.eye(4)
        else:
            try:
                transform = self._tf_buffer.lookup_transform(self.base_frame, frame_id, Time())
            except Exception as error:
                self.get_logger().warning(
                    f"no TF {self.base_frame} <- {frame_id} for the lidar yet ({error})", throttle_duration_sec=5.0
                )
                return None
            extrinsic = _matrix_from_transform(transform.transform)
        self._lidar_extrinsics[frame_id] = extrinsic
        return extrinsic

    def _prepare_scan(self, msg, extrinsic: np.ndarray) -> np.ndarray:
        points = xyz_from_cloud(msg)
        distance = np.linalg.norm(points, axis=1)
        points = points[(distance >= float(self._param("scan_min_range_m"))) & (distance <= float(self._param("scan_max_range_m")))]
        points = transform_points(extrinsic, points)
        keep = (points[:, 2] >= float(self._param("scan_min_z_m"))) & (points[:, 2] <= float(self._param("scan_max_z_m")))
        x0, x1, y0, y1 = (float(v) for v in self._param("self_filter_box"))
        keep &= ~((points[:, 0] > x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] < y1))
        points = points[keep]
        points = self._remove_trailer(points)
        points = voxel_downsample(points, float(self._param("scan_voxel_m")))
        cap = int(self._param("scan_max_points"))
        if points.shape[0] > cap:
            # Fixed seed: identical scans give identical matches (reproducible runs).
            points = points[np.random.default_rng(0).choice(points.shape[0], cap, replace=False)]
        return points

    def _remove_trailer(self, points: np.ndarray) -> np.ndarray:
        """Drop points inside the trailer body, placed from the hitch angle.

        The trailer is not in the map and fills a large part of the rear view;
        left in, its flat sides make convincing but wrong correspondences.
        """
        if not self._param("trailer_filter_enabled"):
            return points
        with self._lock:
            hitch = self._trailer_hitch
        if hitch.stamp_s < 0.0 or self._now_s() - hitch.stamp_s > float(self._param("trailer_state_timeout_s")):
            return points
        margin = float(self._param("trailer_filter_margin_m"))
        heading = -hitch.value  # hitch_angle = yaw_truck - yaw_trailer, so trailer yaw in base_link = -hitch
        direction = np.array([cos(heading), sin(heading)])
        normal = np.array([-direction[1], direction[0]])
        relative = points[:, :2] - np.array([-float(self._param("hitch_offset_m")), 0.0])
        along = relative @ direction
        across = relative @ normal
        front = float(self._param("trailer_front_overhang_m")) + margin
        back = -(float(self._param("trailer_wheelbase_m")) + float(self._param("trailer_rear_overhang_m")) + margin)
        half_width = 0.5 * float(self._param("trailer_width_m")) + margin
        inside = (along <= front) & (along >= back) & (np.abs(across) <= half_width)
        return points[~inside]

    def _odom_at(self, stamp_s: float) -> np.ndarray:
        """Dead-reckoned odom pose at ``stamp_s``, interpolated from the history."""
        history = self._history
        if not history:
            return _planar(*self._odom)
        if stamp_s <= history[0][0]:
            return _planar(*history[0][1:])
        if stamp_s >= history[-1][0]:
            return _planar(*history[-1][1:])
        stamps = [entry[0] for entry in history]
        index = int(np.searchsorted(stamps, stamp_s))
        t0, x0, y0, yaw0 = history[index - 1]
        t1, x1, y1, yaw1 = history[index]
        a = (stamp_s - t0) / max(t1 - t0, 1.0e-9)
        return _planar(x0 + a * (x1 - x0), y0 + a * (y1 - y0), yaw0 + a * _wrap(yaw1 - yaw0))

    def _good_match(self, result: MatchResult, min_inlier_ratio: float) -> bool:
        return result.inlier_ratio >= min_inlier_ratio and result.rmse <= float(self._param("max_rmse_m"))

    def _plausible_jump(self, prediction: np.ndarray, matched: np.ndarray, stamp_s: float, last_accept_s: float | None) -> bool:
        """Reject a match that moves the pose further than dead reckoning can drift.

        The allowance grows while no scan has been accepted, so after a stretch
        of bad scans (a crowd, an open door) matching can catch up with the
        accumulated drift instead of locking itself out.
        """
        lost_s = 0.0 if last_accept_s is None else max(0.0, stamp_s - last_accept_s)
        allowance = float(self._param("max_correction_m")) + float(self._param("lost_correction_growth_mps")) * lost_s
        jump = np.linalg.inv(prediction) @ matched
        jump_yaw = abs(degrees(atan2(jump[1, 0], jump[0, 0])))
        return float(np.linalg.norm(jump[:2, 3])) <= allowance and jump_yaw <= float(self._param("max_correction_deg")) + 5.0 * lost_s

    def _publish_match(self, stamp, scan: np.ndarray, result: MatchResult, elapsed_ms: float, accepted: bool) -> None:
        score = self._score_type()
        score.data = [float(result.inlier_ratio), float(result.rmse), float(result.iterations), float(elapsed_ms), float(accepted)]
        self._score_pub.publish(score)
        if self._aligned_pub.get_subscription_count() == 0:
            return
        from sensor_msgs_py import point_cloud2
        from std_msgs.msg import Header

        header = Header(stamp=stamp, frame_id=self.map_frame)
        self._aligned_pub.publish(
            point_cloud2.create_cloud_xyz32(header, transform_points(result.pose, scan).astype(np.float32))
        )

    # ------------------------------------------------------------- output
    def _inputs_fresh(self, now_s: float) -> bool:
        """Optional strict output gating for sensor-based differential autonomy."""
        if self._param("require_velocity") and not (
                self._speed.stamp_s >= 0 and 0 <= now_s - self._speed.stamp_s <= float(self._param("velocity_timeout_s"))):
            return False
        if self._param("require_imu") and not (
                self._imu_yaw_rate.stamp_s >= 0 and 0 <= now_s - self._imu_yaw_rate.stamp_s <= float(self._param("imu_timeout_s"))):
            return False
        timeout = float(self._param("scan_match_timeout_s"))
        return not (self.scan_matching_enabled and timeout > 0 and (
            self._last_accept_s is None or not 0 <= now_s - self._last_accept_s <= timeout))

    def _publish(self) -> None:
        now = self.get_clock().now()
        now_s = now.nanoseconds * 1.0e-9
        with self._lock:
            if not self._inputs_fresh(now_s):
                return
            if self._state != _TRACKING or self._T_map_odom is None:
                waiting = self._state
                pose = None
            else:
                x, y, yaw = self._odom
                speed, yaw_rate = self._speed.value, self._yaw_rate
                if self._speed.stamp_s < 0.0 or now_s - self._speed.stamp_s > float(self._param("velocity_timeout_s")):
                    speed, yaw_rate = 0.0, 0.0
                # Extrapolate the last dead-reckoned pose to now (at most 0.1 s).
                if self._odom_stamp_s is not None:
                    dt = min(max(now_s - self._odom_stamp_s, 0.0), 0.1)
                    x += speed * cos(yaw) * dt
                    y += speed * sin(yaw) * dt
                    yaw += yaw_rate * dt
                pose = self._T_map_odom @ _planar(x, y, yaw)
                lost_s = None if self._last_accept_s is None else now_s - self._last_accept_s
        if pose is None:
            if waiting == _UNINITIALIZED:
                self.get_logger().info("waiting for /initialpose (RViz 2D Pose Estimate, fixed frame map)", throttle_duration_sec=5.0)
            return

        from geometry_msgs.msg import TransformStamped

        qx, qy, qz, qw = _quaternion_from_matrix(pose[:3, :3])
        stamp = now.to_msg()
        odometry = self._odometry_type()
        odometry.header.stamp = stamp
        odometry.header.frame_id = self.map_frame
        odometry.child_frame_id = self.base_frame
        position = odometry.pose.pose.position
        position.x, position.y, position.z = (float(v) for v in pose[:3, 3])
        orientation = odometry.pose.pose.orientation
        orientation.x, orientation.y, orientation.z, orientation.w = (float(v) for v in (qx, qy, qz, qw))
        # Position uncertainty grows with time since the last accepted scan
        # (dead reckoning only), roughly 5 cm per second of driving blind.
        # Without scan matching the pose is dead reckoning since /initialpose:
        # report it as loosely known.
        blind_s = lost_s if (self.scan_matching_enabled and lost_s is not None) else 10.0
        sigma = 0.03 + 0.05 * blind_s
        yaw_sigma = 0.01 + 0.01 * blind_s
        covariance = [0.0] * 36
        for index, value in enumerate((sigma**2, sigma**2, 0.01, 1.0e-3, 1.0e-3, yaw_sigma**2)):
            covariance[index * 7] = float(value)
        odometry.pose.covariance = covariance
        odometry.twist.twist.linear.x = float(speed)
        odometry.twist.twist.angular.z = float(yaw_rate)
        twist_covariance = [0.0] * 36
        for index, value in enumerate((0.01, 0.01, 0.01, 1.0e-3, 1.0e-3, 1.0e-3)):
            twist_covariance[index * 7] = value
        odometry.twist.covariance = twist_covariance
        self._odometry_pub.publish(odometry)

        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = self.map_frame
        transform.child_frame_id = self.base_frame
        transform.transform.translation.x = position.x
        transform.transform.translation.y = position.y
        transform.transform.translation.z = position.z
        transform.transform.rotation = odometry.pose.pose.orientation
        self._tf_broadcaster.sendTransform(transform)

    def _log_status(self) -> None:
        now_s = self._now_s()
        with self._lock:
            state = self._state
            stats, self._stats = self._stats, {"scans": 0, "accepted": 0, "time_ms": 0.0, "inlier": 0.0, "rmse": 0.0}
            last_scan_s = self._last_scan_s
            pose = None if self._T_map_odom is None else self._T_map_odom @ _planar(*self._odom)
            bias = self._gyro_bias
        if state == _UNINITIALIZED:
            return
        if self.scan_matching_enabled and (last_scan_s is None or now_s - last_scan_s > 2.0):
            self.get_logger().warning(f"no lidar scans on {self._param('lidar_topic')} for 2 s: dead reckoning only")
        n = max(stats["scans"], 1)
        self.get_logger().info(
            f"{state}: x={pose[0, 3]:.2f} y={pose[1, 3]:.2f} yaw={degrees(yaw_of(pose)):.1f} deg | "
            f"scans {stats['scans']} accepted {stats['accepted']} inliers {stats['inlier'] / n:.2f} "
            f"rmse {stats['rmse'] / n:.3f} m icp {stats['time_ms'] / n:.0f} ms | gyro bias {bias:+.4f} rad/s"
        )

    def destroy_node(self) -> None:
        self._running = False
        with self._scan_ready:
            self._scan_ready.notify()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LocalizationNode()
    # These callbacks are short; ICP already has a separate worker. A thread
    # pool contends for the Python GIL at sensor rates and can starve the 50 Hz
    # pose timer long enough to trip the session's 0.5 s motion watchdog.
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
