"""
hitch_filter_vis.py
-------------------
Hitch-angle estimator with:
  - L-shape rectangle fitting  (robust to partial front + side face visibility)
  - 10-sample moving-average filter
  - Kalman filter  (constant-angular-velocity model, with innovation gating)
  - RViz2 visualization: 3-D ROI bounding box, filtered direction arrow, text overlay

All ROI geometry is configurable via ROS2 parameters – no recompile needed:

  ros2 run lidar_hitch_angle hitchangle_filtered --ros-args \
    -p roi_x_min:=-4.0  -p roi_x_max:=-1.5 \
    -p roi_y_half:=0.9  -p roi_z_min:=-0.3  -p roi_z_max:=2.5

The truck/trailer dimensions default to the measured geometry used by
agilex_truck_trailer_freespace_planner. They are used as priors during
rectangle fitting and heading-ambiguity resolution.

Topics published
----------------
  /hitch_angle_raw        (std_msgs/Float64)  – raw L-shape estimate  (deg)
  /hitch_angle_moving_avg (std_msgs/Float64)  – moving-average output (deg)
  /hitch_angle_kalman     (std_msgs/Float64)  – Kalman-filter output  (deg)
  /vehicle/trailer_state  (agilex_msgs/TrailerState) – AgileX input (rad)
  /hitch_visualization    (visualization_msgs/MarkerArray)
"""

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from agilex_msgs.msg import TrailerState
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from std_msgs.msg import Float64

import numpy as np
import json
import time
from pathlib import Path
import yaml
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import SetParametersResult
from std_srvs.srv import Trigger
from agilex_msgs.msg import VelocityReport
from std_msgs.msg import String
from .calibration import CalibrationWindow, save_calibration
from sensor_msgs_py import point_cloud2
from collections import deque

# Marker lifetime: stale markers disappear after this many seconds
_MARKER_LIFETIME = Duration(seconds=0.5)
_SIDE_OFFSET_TOLERANCE_M = .035


class HitchAngleEstimatorFiltered(Node):
    """
    L-shape rectangle fitting + temporal filters + RViz visualisation.

    L-shape fitting (closeness criterion, Zhang et al. 2017):
      For each candidate rectangle orientation θ ∈ [0, π):
        rotate points by θ, compute axis-aligned bounding box,
        score = Σ  min(dist_to_x_edge, dist_to_y_edge)²
      The θ that minimises the score aligns the bounding rectangle with the
      trailer's true face(s), regardless of whether one or two faces are visible.
    """

    def __init__(self):
        super().__init__('hitch_angle_estimator_filtered')

        # ── ROI parameters  ───────────────────────────────────────────────────
        # Tune these to put the green box on the trailer front face.
        # Use RViz's "Publish Point" tool to click on the trailer and read
        # the coordinates, then pass them with --ros-args -p roi_x_min:=...
        #
        # Configured front face: -0.28 + 0.395 - 0.82 = -0.705 m in LiDAR X.
        self.declare_parameter('roi_x_min',  -1.2)
        self.declare_parameter('roi_x_max',  -0.35)
        self.declare_parameter('roi_y_half',  0.65)
        self.declare_parameter('roi_z_min',  -0.1)
        self.declare_parameter('roi_z_max',   0.7)
        # Maximum ROI tracking shift in Y when the trailer turns
        self.declare_parameter('roi_max_y_shift', 1.2)

        # Geometry priors, matched to truck_trailer_freespace_planner.param.yaml.
        self.declare_parameter('tractor_base2hinge', 0.28)
        self.declare_parameter('lidar_x', 0.82)
        self.declare_parameter('lidar_y', 0.0)
        self.declare_parameter('trailer_front_oh', 0.395)
        self.declare_parameter('trailer_wheel_base', 2.82)
        self.declare_parameter('trailer_rear_oh', 0.46)
        self.declare_parameter('trailer_width', 0.62)
        self.declare_parameter('use_dimension_prior', True)
        self.declare_parameter('dimension_prior_weight', 1.0)
        self.declare_parameter('dimension_heading_weight', 3.0)
        self.declare_parameter('dimension_width_tolerance_m', 0.20)
        self.declare_parameter('dimension_length_margin_m', 0.50)

        # AgileX TrailerState output.
        # hitch_angle_sign lets field calibration match AgileX's convention:
        #   hitch_angle = theta_truck - theta_trailer, in radians.
        self.declare_parameter('publish_trailer_state', True)
        self.declare_parameter('trailer_state_topic', '/vehicle/trailer_state')
        self.declare_parameter('hitch_angle_sign', 1.0)
        self.declare_parameter('hitch_angle_offset_deg', 0.0)
        self.declare_parameter('max_abs_hitch_angle_deg', 90.0)
        self.declare_parameter('calibration_file', '')
        self.declare_parameter('hitch_angle_correction_input_deg', [-90.0, 0.0, 90.0])
        self.declare_parameter('hitch_angle_correction_output_deg', [-90.0, 0.0, 90.0])
        self.calibration = CalibrationWindow()
        self._latest_bounds = None
        self._settings = ('roi_x_min', 'roi_x_max', 'roi_y_half', 'roi_z_min', 'roi_z_max',
                          'roi_max_y_shift', 'hitch_angle_sign', 'hitch_angle_offset_deg')
        self._curve_settings = ('hitch_angle_correction_input_deg', 'hitch_angle_correction_output_deg')
        self._calibration_file = str(self.get_parameter('calibration_file').value)
        if self._calibration_file and Path(self._calibration_file).is_file():
            values = yaml.safe_load(Path(self._calibration_file).read_text()) or {}
            from rclpy.parameter import Parameter
            result = self.set_parameters_atomically([
                Parameter(key, value=([float(v) for v in value] if key in self._curve_settings else float(value)))
                for key, value in values.items() if key in self._settings + self._curve_settings])
            if not result.successful:
                raise ValueError(f'Could not load hitch calibration: {result.reason}')
        if not self._valid_curve(self._values()):
            raise ValueError('Hitch correction needs increasing paired angles including (0, 0)')
        self.add_on_set_parameters_callback(self._validate_settings)
        # Humble has no post-set callback; there the filters reset when a change is
        # accepted, which is equivalent (the reset does not read the new values).
        self._reset_on_accept = not hasattr(self, 'add_post_set_parameters_callback')
        if not self._reset_on_accept:
            self.add_post_set_parameters_callback(self._settings_changed)

        # ── subscriptions / publications ──────────────────────────────────────
        self.subscription = self.create_subscription(
            PointCloud2, '/rslidar_points', self.pointcloud_callback, qos_profile_sensor_data)
        self.create_subscription(VelocityReport, '/vehicle/status/velocity_status',
                                 lambda msg: self.calibration.speed(float(msg.longitudinal_velocity), time.monotonic()), 1)
        self.selected_pub = self.create_publisher(PointCloud2, '/hitch/selected_points', qos_profile_sensor_data)
        self.calibration_pub = self.create_publisher(String, '/hitch/calibration_status', 1)
        self.create_service(Trigger, '/hitch/calibrate_zero', self._zero)

        self.marker_pub = self.create_publisher(
            MarkerArray, '/hitch_visualization', 10)
        self.angle_raw_pub = self.create_publisher(
            Float64, '/hitch_angle_raw', 10)
        self.angle_moving_avg_pub = self.create_publisher(
            Float64, '/hitch_angle_moving_avg', 10)
        self.angle_kalman_pub = self.create_publisher(
            Float64, '/hitch_angle_kalman', 10)
        trailer_state_topic = str(
            self.get_parameter('trailer_state_topic').value)
        self.trailer_state_pub = self.create_publisher(
            TrailerState, trailer_state_topic, 10)

        # ── state ─────────────────────────────────────────────────────────────
        self.hitch_angle = 0.0          # last accepted estimate (drives ambiguity resolution)

        # ── moving-average filter ─────────────────────────────────────────────
        self.ma_window = 10
        self.angle_buffer: deque = deque(maxlen=self.ma_window)

        # ── Kalman filter ─────────────────────────────────────────────────────
        # State:  x = [angle (deg), angular_velocity (deg/s)]
        # Model:  constant angular-velocity  (angle_{k+1} = angle_k + vel_k * dt)
        self.kf_x = np.array([[0.0], [0.0]])
        self.kf_P = np.diag([100.0, 10.0])   # initial covariance (deg², (deg/s)²)
        self.kf_H = np.array([[1.0, 0.0]])    # observe angle only
        self.kf_R = np.array([[4.0]])         # measurement noise (deg²)  – ↑ = trust model more
        self.kf_Q = np.diag([0.5, 5.0])       # process noise             – ↑ = faster tracking
        # Q was diag(0.05, 0.5): the output lagged the raw angle by ~0.3 s, which
        # made the trailer MPC oscillate in reverse (robot bag 2026-10-20). Now
        # ~0.08 s lag; noise while driving 0.19 deg (raw 0.39 deg).

        # Innovation gating: reject measurement if Mahalanobis distance > gate
        # chi2(1) 99.7% confidence = 9.0  →  ~3σ gate on the innovation
        self.kf_innovation_gate = 9.0
        # Reacquire a nearby, repeatedly observed heading after a gate lockout.
        # Stay below the 45-degree boundary between rectangle axes; never grow
        # covariance until an unsupported 90-degree face switch passes.
        self._recovery_angles = deque(maxlen=5)
        self._recovery_time = 0.0

        self.last_stamp_ns: int | None = None
        self._last_accepted_ns: int | None = None
        self._supported_angle = None
        self._kf_initialized = False
        self._fit_source = 'none'

    # ══════════════════════════════════════════════════════════════════════════
    #  ROS callback
    # ══════════════════════════════════════════════════════════════════════════

    def pointcloud_callback(self, msg: PointCloud2) -> None:
        # Compute dt for Kalman prediction step
        stamp_msg = msg.header.stamp
        stamp_ns = self._stamp_to_nanoseconds(stamp_msg)
        if stamp_ns <= 0:
            stamp_msg = self.get_clock().now().to_msg()
            stamp_ns = self._stamp_to_nanoseconds(stamp_msg)

        dt = ((stamp_ns - self.last_stamp_ns) * 1e-9
              if self.last_stamp_ns is not None else 0.1)
        dt = float(np.clip(dt, 1e-3, 1.0))
        self.last_stamp_ns = stamp_ns

        self._fit_source = 'none'
        self._supported_angle = None
        points = self._cloud_to_numpy(msg)
        if points.shape[0] == 0:
            self._reset_recovery()
            self._latest_bounds = None
            self.calibration.samples.clear()
            self._publish_calibration(0, None, None, 'empty_cloud')
            self.get_logger().warning("Empty point cloud")
            return

        roi_points, roi_bounds = self._filter_roi(points)
        hinged = bool(self.get_parameter('use_dimension_prior').value)
        self._fit_source = 'hinged_faces' if hinged else 'rectangle'
        raw_angle = (self._compute_hitch_angle_lshape(roi_points)
                     if len(roi_points) >= 10 else float('nan'))
        # At a sharp bend the front becomes edge-on. A fit to the wrong face
        # can return a finite angle, including one with the opposite sign.
        prior = float(self.kf_x[0, 0])
        tracking = (self._last_accepted_ns is not None
                    and 0 <= stamp_ns - self._last_accepted_ns <= 300_000_000)
        if tracking:
            check_side = abs(prior) >= 55. and (
                not np.isfinite(raw_angle) or abs(raw_angle - prior) > 6.)
        else:
            check_side = not np.isfinite(raw_angle) or abs(raw_angle) >= 55.
        if hinged and check_side:
            roi_points, roi_bounds = self._filter_roi(points, include_side=True)
            side_angle = (self._fit_visible_side(roi_points, prior) if tracking
                          else self._acquire_visible_side(roi_points))
            if np.isfinite(side_angle) or not np.isfinite(raw_angle):
                self._fit_source = 'visible_side'
            if np.isfinite(side_angle):
                raw_angle = side_angle
                self._supported_angle = side_angle

        self._latest_bounds = roi_bounds
        n_roi = roi_points.shape[0]
        self.selected_pub.publish(point_cloud2.create_cloud_xyz32(msg.header, roi_points.astype(np.float32)))
        if n_roi < 10:
            self._reset_recovery()
            self.calibration.samples.clear()
            self._publish_calibration(n_roi, None, None, 'too_few_points')
            self.get_logger().warning(
                f"Only {n_roi} points in ROI – check roi_x/y/z parameters")
            return

        if not np.isfinite(raw_angle):
            self._reset_recovery()
            self.calibration.samples.clear()
            self._publish_calibration(n_roi, None, None, 'unsupported_geometry')
            self.get_logger().warning(
                f'No supported hitch fit ({self._fit_source}, {n_roi} points, '
                f'last filtered angle {self.kf_x[0, 0]:+.1f} deg)', throttle_duration_sec=1.)
            return
        self._pub_float(self.angle_raw_pub, raw_angle)
        limit = float(self.get_parameter('max_abs_hitch_angle_deg').value)
        if limit > 0 and abs(self._calibrated_angle(raw_angle)) > limit:
            self._reset_recovery()
            self.calibration.samples.clear()
            self._publish_calibration(n_roi, raw_angle, None, 'raw_angle_limit')
            return
        if not self._kf_initialized and self._supported_angle is not None:
            # Absolute hinged geometry supports starting with an already bent
            # trailer; zero is not an observation or a heading-ambiguity prior.
            self.kf_x[:] = [[raw_angle], [0.0]]
            self.kf_P = np.diag([4.0, 10.0])
            self._kf_initialized = True
        previous_x, previous_P = self.kf_x.copy(), self.kf_P.copy()
        kalman_angle = self._kalman_update(raw_angle, dt)
        if kalman_angle is None:
            self.calibration.samples.clear()
            self._publish_calibration(n_roi, raw_angle, None, 'innovation_gate')
            return
        if limit > 0 and abs(self._calibrated_angle(kalman_angle)) > limit:
            # Overshoot must not move the tracking reference outside its range.
            self.kf_x, self.kf_P = previous_x, previous_P
            self.kf_x[1, 0] = 0.0
            self._reset_recovery()
            self.calibration.samples.clear()
            self._publish_calibration(n_roi, raw_angle, None, 'filtered_angle_limit')
            self.get_logger().warning('Hitch estimate outside physical angle limit; withholding trailer state')
            return
        self.hitch_angle = raw_angle
        self._kf_initialized = True
        self._last_accepted_ns = stamp_ns

        # ── filters ──────────────────────────────────────────────────────────
        self.angle_buffer.append(raw_angle)
        moving_avg = float(np.mean(self.angle_buffer))
        now = time.monotonic()
        if self.calibration.summary(now)['stationary']:
            self.calibration.add(raw_angle, now)
        else:
            self.calibration.samples.clear()
        self._publish_calibration(n_roi, raw_angle, kalman_angle)

        # ── publish ───────────────────────────────────────────────────────────
        self._pub_float(self.angle_moving_avg_pub, moving_avg)
        self._pub_float(self.angle_kalman_pub,     kalman_angle)
        self._publish_trailer_state(kalman_angle, stamp_msg)
        self._publish_markers(roi_bounds, roi_points,
                              raw_angle, moving_avg, kalman_angle, msg.header)

        self.get_logger().info(
            f"pts={n_roi:3d}  "
            f"Raw:{raw_angle:+6.1f}°  "
            f"MA:{moving_avg:+6.1f}°  "
            f"KF:{kalman_angle:+6.1f}°  fit={self._fit_source}")

    # ══════════════════════════════════════════════════════════════════════════
    #  Point-cloud helper
    # ══════════════════════════════════════════════════════════════════════════

    def _values(self):
        values = {key: float(self.get_parameter(key).value) for key in self._settings}
        values.update({key: list(self.get_parameter(key).value) for key in self._curve_settings})
        return values

    @staticmethod
    def _valid_curve(values):
        x = np.asarray(values['hitch_angle_correction_input_deg'], dtype=float)
        y = np.asarray(values['hitch_angle_correction_output_deg'], dtype=float)
        return (x.ndim == y.ndim == 1 and len(x) == len(y) and len(x) >= 3
                and np.all(np.isfinite(x)) and np.all(np.isfinite(y))
                and np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)
                and np.any((x == 0.) & (y == 0.)))

    def _calibrated_angle(self, angle):
        baseline = (float(self.get_parameter('hitch_angle_sign').value) * float(angle)
                    + float(self.get_parameter('hitch_angle_offset_deg').value))
        x = self.get_parameter('hitch_angle_correction_input_deg').value
        y = self.get_parameter('hitch_angle_correction_output_deg').value
        # Piecewise linear interpolation cannot overshoot between measured poses.
        # Continue the end segment beyond the measured range; never clamp feedback.
        if baseline < x[0]:
            return float(y[0] + (baseline - x[0]) * (y[1] - y[0]) / (x[1] - x[0]))
        if baseline > x[-1]:
            return float(y[-1] + (baseline - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2]))
        return float(np.interp(baseline, x, y))

    def _calibrated_rate(self, angle, rate):
        sign = float(self.get_parameter('hitch_angle_sign').value)
        baseline = sign * float(angle) + float(self.get_parameter('hitch_angle_offset_deg').value)
        x = self.get_parameter('hitch_angle_correction_input_deg').value
        y = self.get_parameter('hitch_angle_correction_output_deg').value
        index = int(np.clip(np.searchsorted(x, baseline, side='right') - 1, 0, len(x) - 2))
        slope = (y[index + 1] - y[index]) / (x[index + 1] - x[index])
        return float(sign * slope * rate)

    def _validate_settings(self, parameters):
        values = self._values()
        changed = False
        for parameter in parameters:
            if parameter.name in values:
                try:
                    values[parameter.name] = ([float(v) for v in parameter.value]
                                              if parameter.name in self._curve_settings
                                              else float(parameter.value))
                except (TypeError, ValueError):
                    return SetParametersResult(successful=False, reason='Calibration settings must be numbers')
                changed = True
        if (not all(np.isfinite(values[key]) for key in self._settings)
                or not self._valid_curve(values)
                or values['roi_x_min'] >= values['roi_x_max']
                or values['roi_z_min'] >= values['roi_z_max']
                or values['roi_y_half'] <= 0 or values['roi_max_y_shift'] < 0
                or values['hitch_angle_sign'] not in (-1.0, 1.0)):
            return SetParametersResult(successful=False, reason='Invalid ROI bounds or hitch sign')
        if changed:
            try:
                if not self._calibration_file:
                    raise ValueError('No calibration file configured')
                save_calibration(self._calibration_file, values)
            except (OSError, ValueError) as error:
                return SetParametersResult(successful=False, reason=f'Could not save calibration: {error}')
        if self._reset_on_accept:
            self._settings_changed(parameters)
        return SetParametersResult(successful=True)

    def _settings_changed(self, parameters):
        if any(parameter.name in self._settings + self._curve_settings for parameter in parameters):
            self.calibration.samples.clear()
            self.angle_buffer.clear()
            self.kf_P = np.diag([100.0, 10.0])
            self._reset_recovery()

    def _zero(self, request, response):
        summary = self.calibration.summary(time.monotonic())
        if not summary['ready']:
            response.success = False
            response.message = 'Hold the aligned truck and trailer still for 3–5 seconds with steady detections and CAN feedback.'
            return response
        from rclpy.parameter import Parameter
        offset = -float(self.get_parameter('hitch_angle_sign').value) * summary['mean_deg']
        result = self.set_parameters_atomically([Parameter('hitch_angle_offset_deg', value=offset)])
        response.success = result.successful
        response.message = f'Straight zero saved ({offset:+.2f}° offset). Verify measured angles on both sides.' if result.successful else result.reason
        return response

    def _publish_calibration(self, count, raw, filtered, rejection_reason=None):
        status = self.calibration.summary(time.monotonic())
        status.update(self._values())
        status.update(points=count, raw_deg=raw, filtered_deg=filtered,
                      fit_source=self._fit_source, rejection_reason=rejection_reason,
                      roi_bounds=list(self._latest_bounds) if self._latest_bounds is not None else None,
                      angle_deg=self._calibrated_angle(filtered)
                      if filtered is not None else None)
        self.calibration_pub.publish(String(data=json.dumps(status, allow_nan=False)))

    def _cloud_to_numpy(self, cloud_msg: PointCloud2) -> np.ndarray:
        points = point_cloud2.read_points(cloud_msg, field_names=("x", "y", "z"), skip_nans=True).reshape(-1)
        return np.column_stack([points[name] for name in ('x', 'y', 'z')]).astype(np.float64)

    # ══════════════════════════════════════════════════════════════════════════
    #  ROI filter  (uses ROS2 parameters + trig-based Y tracking)
    # ══════════════════════════════════════════════════════════════════════════

    def _filter_roi(self, points: np.ndarray, *, include_side=False):
        """
        Return (roi_points, bounds) where bounds = (x_min, x_max, y_min, y_max, z_min, z_max).

        The ROI Y-centre tracks the trailer face as it turns.
        The shift is computed geometrically:
          y_shift = trailer_front_oh * sin(raw_trailer_heading)
        The front face is ahead of the hitch in the trailer's +X direction.
        The Kalman estimate is used (smoother than raw) to avoid feedback loops.
        """
        x_min = float(self.get_parameter('roi_x_min').value)
        x_max = float(self.get_parameter('roi_x_max').value)
        y_half = float(self.get_parameter('roi_y_half').value)
        z_min = float(self.get_parameter('roi_z_min').value)
        z_max = float(self.get_parameter('roi_z_max').value)
        max_shift = float(self.get_parameter('roi_max_y_shift').value)

        # Geometric Y-tracking: use the Kalman angle (smoothest estimate)
        kf_angle_rad = np.radians(float(self.kf_x[0, 0]))
        d_face = float(self.get_parameter('trailer_front_oh').value)
        y_shift = float(np.clip(d_face * np.sin(kf_angle_rad), -max_shift, max_shift))

        y_min = -y_half + y_shift
        y_max =  y_half + y_shift
        if include_side:
            # Include the unshifted window as well as the tracked front.
            y_min, y_max = min(y_min, -y_half), max(y_max, y_half)

        mask = (
            (points[:, 0] > x_min) & (points[:, 0] < x_max) &
            (points[:, 1] > y_min) & (points[:, 1] < y_max) &
            (points[:, 2] > z_min) & (points[:, 2] < z_max)
        )
        return points[mask], (x_min, x_max, y_min, y_max, z_min, z_max)

    # ══════════════════════════════════════════════════════════════════════════
    #  L-shape rectangle fitting
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_hitch_angle_lshape(self, points: np.ndarray) -> float:
        """
        Fit a minimum-closeness bounding rectangle to the XY projection.

        Closeness criterion (Zhang et al. 2017):
          For a candidate angle θ, rotate the 2-D cloud and compute the
          axis-aligned bounding box.  For each point, the "closeness" to the
          box is min(dist_to_near_x_edge, dist_to_near_y_edge).
          We minimise the sum of squared closeness values over all θ.

        Handles:
          – front face only  (straight / small hitch)
          – front + side     (L-shape, moderate hitch)
          – side face only   (large hitch)

        Heading ambiguity (four 90° candidates) resolved by picking the one
        closest to the previous Kalman estimate.
        """
        if bool(self.get_parameter('use_dimension_prior').value):
            return self._fit_hinged_faces(points)
        pts2d = points[:, :2]

        # ── coarse search: 1° steps over [0, π) ──────────────────────────────
        thetas = np.linspace(0.0, np.pi, 180, endpoint=False)
        best_score = np.inf
        best_theta = 0.0

        for theta in thetas:
            score = self._rectangle_fit_score(pts2d, theta)

            if score < best_score:
                best_score = score
                best_theta = theta

        # ── fine search: 0.1° steps in a ±1° window ──────────────────────────
        for theta in np.linspace(best_theta - np.radians(1.0),
                                 best_theta + np.radians(1.0), 20):
            score = self._rectangle_fit_score(pts2d, theta)

            if score < best_score:
                best_score = score
                best_theta = theta

        # ── resolve heading ambiguity with Kalman estimate ────────────────────
        candidates = np.array([
            best_theta,
            best_theta + np.pi / 2.0,
            best_theta + np.pi,
            best_theta + 3.0 * np.pi / 2.0,
        ]) % (2.0 * np.pi)

        # Use Kalman state for the reference (more stable than raw hitch_angle)
        prev_heading = np.radians(float(self.kf_x[0, 0])) % (2.0 * np.pi)

        def _adiff(a: float, b: float) -> float:
            d = abs(a - b) % (2.0 * np.pi)
            return float(min(d, 2.0 * np.pi - d))

        # Partial faces/clutter can make the longitudinal extent look like the
        # known trailer width. A dimension prior must not override continuity
        # and switch the measured axis by 90 degrees in one scan.
        best_heading = float(min(candidates,
                                 key=lambda c: (
                                     _adiff(c, prev_heading),
                                     self._heading_prior_penalty(pts2d, best_theta, c))))

        # ── signed hitch angle: +X is truck-forward, CCW positive ─────────────
        h_vec = np.array([np.cos(best_heading), np.sin(best_heading)])
        truck_fwd = np.array([1.0, 0.0])
        dot = float(np.dot(truck_fwd, h_vec))
        det = float(truck_fwd[0] * h_vec[1] - truck_fwd[1] * h_vec[0])
        return float(np.degrees(np.arctan2(det, dot)))

    def _acquire_visible_side(self, points: np.ndarray) -> float:
        """Find a high-angle panel without relying on a stale or zero heading."""
        if len(points) < 40:
            return float('nan')
        # Overlapping searches must agree on the same measured line. Near
        # +/-90 degrees the two sides can be indistinguishable without history.
        angles = []
        for sign in (-1., 1.):
            for seed in range(55, 91, 5):
                angle = self._fit_visible_side(points, sign * seed)
                if np.isfinite(angle) and abs(angle) >= 55.:
                    angles.append(angle)
        if len(angles) < 2 or np.ptp(angles) > 2.:
            return float('nan')
        return float(np.median(angles))

    def _fit_visible_side(self, points: np.ndarray, prior: float) -> float:
        """Measure a long side panel straddling the hinge at high articulation."""
        c, s = np.cos(np.radians(prior)), np.sin(np.radians(prior))
        x = (points[:, 0] + self.get_parameter('lidar_x').value
             + self.get_parameter('tractor_base2hinge').value)
        y = points[:, 1] + self.get_parameter('lidar_y').value
        u, v = x * c + y * s, -x * s + y * c
        # In the trailer frame the LiDAR sees the side facing the truck.
        side = -np.sign(prior) * self.get_parameter('trailer_width').value / 2
        front = self.get_parameter('trailer_front_oh').value
        mask = (u > -.5) & (u < front - .05) & (np.abs(v - side) < .075)
        if np.count_nonzero(mask) < 40:
            return float('nan')
        panel_u, panel_v, z = u[mask], v[mask], points[mask, 2]
        # Equal-length slices prevent dense rings or a single bright corner
        # from dominating the line. Require vertical support in each slice.
        bins = np.floor(panel_u / .04).astype(int)
        centers = []
        for index in np.unique(bins):
            selected = bins == index
            if np.count_nonzero(selected) >= 4 and np.ptp(z[selected]) >= .10:
                centers.append((np.median(panel_u[selected]), np.median(panel_v[selected])))
        if len(centers) < 10:
            return float('nan')
        along, across = np.asarray(centers).T
        if along.min() > -.12 or along.max() < .18 or np.ptp(along) < .45:
            return float('nan')
        # The prior only selects the panel. Its measured slope determines
        # the angle, and its perpendicular distance must match the half-width.
        slope, intercept = np.polyfit(along, across, 1)
        residual = across - (slope * along + intercept)
        correction = float(np.degrees(np.arctan(slope)))
        angle = prior + correction
        if (np.sqrt(np.mean(residual ** 2)) > .012
                or abs(intercept / np.hypot(1., slope) - side) > _SIDE_OFFSET_TOLERANCE_M
                or abs(correction) > 6. or abs(angle) > 90.):
            return float('nan')
        # Reject diffuse clutter whose bin medians happen to form a line,
        # and walls that continue past the expected front corner.
        distance = np.abs(v - (slope * u + intercept))
        distance_along = (u + slope * v) / np.hypot(1., slope)
        beyond = (distance_along > front + .08) & (distance < .075)
        if (np.mean(distance[mask] < .025) < .75
                or (np.count_nonzero(beyond) >= 10 and np.mean(distance[beyond] < .025) >= .75)):
            return float('nan')
        return angle

    def _fit_hinged_faces(self, points: np.ndarray) -> float:
        """Fit finite trailer faces about the physical hinge, including corners.

        A freely translated bounding box can fit the diagonal across a short
        L-shaped corner. Fixing the pivot and face offsets removes that freedom
        and distinguishes the front from the side even beyond 45 degrees.
        Equal XY cells prevent dense laser rings or heights dominating the fit.
        """
        xy = points[:, :2]
        xy = xy[np.all(np.isfinite(xy), axis=1)]
        if len(xy) < 10:
            return float('nan')
        _, indices = np.unique(np.round(xy / 0.01), axis=0, return_index=True)
        xy = xy[indices]
        if len(xy) < 6 or np.linalg.norm(np.ptp(xy, axis=0)) < 0.08:
            return float('nan')
        xy = xy[::max(1, len(xy) // 800)]
        lidar = np.array([float(self.get_parameter('lidar_x').value)
                          + float(self.get_parameter('tractor_base2hinge').value),
                          float(self.get_parameter('lidar_y').value)])
        relative = xy + lidar
        front = float(self.get_parameter('trailer_front_oh').value)
        back = -(float(self.get_parameter('trailer_wheel_base').value)
                 + float(self.get_parameter('trailer_rear_oh').value))
        half_width = 0.5 * float(self.get_parameter('trailer_width').value)

        # The reflecting front panel can sit several cm inside the nominal
        # overhang. Scoring only fixed offsets can then label it as a side.
        heading = self._dominant_front(relative, lidar, front, half_width)
        if heading is not None:
            # Use the same interior surface as calibration when visible.
            # Edge returns can bias the full-width normal by about a degree.
            refined = self._refine_visible_front(relative, heading, front, half_width)
            if refined is not None and abs(refined - heading) <= 2.:
                heading = refined
            self._fit_source = 'visible_front'
            self._supported_angle = heading
            return heading

        def residuals(angle):
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            u = relative[:, 0] * c + relative[:, 1] * s
            v = -relative[:, 0] * s + relative[:, 1] * c
            # Euclidean distance to finite front and side segments, rather
            # than infinite lines or an arbitrary bounding rectangle.
            front_d2 = (u - front) ** 2 + np.maximum(np.abs(v) - half_width, 0.) ** 2
            end_d2 = np.maximum(back - u, 0.) ** 2 + np.maximum(u - front, 0.) ** 2
            side_d2 = (np.abs(v) - half_width) ** 2 + end_d2
            return np.minimum(front_d2, side_d2)

        def score(angle):
            distances = residuals(angle)
            # Trim up to 30% clutter, but require the majority to support the
            # measured body rather than accepting a tiny accidental line.
            keep = max(6, int(np.ceil(0.7 * len(distances))))
            return float(np.mean(np.partition(distances, keep - 1)[:keep]))

        angles = np.arange(-90., 90.01, 0.5)
        scores = np.array([score(angle) for angle in angles])
        best = float(angles[np.argmin(scores)])
        fine = np.clip(np.arange(best - 0.5, best + 0.51, 0.05), -90., 90.)
        best = float(min(fine, key=score))
        distances = residuals(best)
        if np.mean(distances < 0.05 ** 2) < 0.6 or score(best) > 0.04 ** 2:
            return float('nan')
        # A complete front face supplies its own direction. Small mounting or
        # surface-offset errors must not rotate that face to satisfy the hinge
        # prior, particularly when no side face is visible near straight ahead.
        refined = self._refine_visible_front(relative, best, front, half_width)
        if refined is not None and score(refined) <= 0.04 ** 2:
            best = refined
        self._supported_angle = best
        return best

    @staticmethod
    def _panel_normal(points, half_width):
        """Robust line fit shared by the full scan and selected front cells."""
        if len(points) < 20:
            return None
        for _ in range(3):
            center = np.mean(points, axis=0)
            _, _, axes = np.linalg.svd(points - center, full_matrices=False)
            normal = axes[-1]
            if normal[0] < 0:
                normal = -normal
            distances = np.abs((points - center) @ normal)
            points = points[distances <= max(0.006, np.quantile(distances, 0.85))]
        span = np.ptp(points @ axes[0])
        rms = np.sqrt(np.mean(((points - center) @ normal) ** 2))
        if span < 1.29 * half_width or rms > 0.012:
            return None
        return normal

    def _dominant_front(self, relative, lidar, front, half_width):
        """Recognize a broad front independently of the fixed-face search."""
        normal = self._panel_normal(relative, half_width)
        if normal is None:
            return None
        u = relative @ normal
        offset = np.median(u)
        # Exclude the side panel's tolerance band and back-facing planes.
        if (abs(offset - front) > .05 or offset <= half_width + _SIDE_OFFSET_TOLERANCE_M
                or lidar @ normal <= offset):
            return None
        v = relative @ np.array([-normal[1], normal[0]])
        support = (np.abs(u - offset) < .025) & (np.abs(v) < half_width + .04)
        if np.mean(support) < .8:
            return None
        # A short corner or a panel entirely on one side is ambiguous.
        left, right = np.percentile(v[support], [5, 95])
        if left > -.5 * half_width or right < .5 * half_width:
            return None
        return float(np.degrees(np.arctan2(normal[1], normal[0])))

    def _refine_visible_front(self, relative, angle, front, half_width):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        u = relative[:, 0] * c + relative[:, 1] * s
        v = -relative[:, 0] * s + relative[:, 1] * c
        points = relative[(np.abs(u - front) < 0.08) & (np.abs(v) < half_width - 0.04)]
        normal = self._panel_normal(points, half_width)
        if normal is None:
            return None
        refined = float(np.degrees(np.arctan2(normal[1], normal[0])))
        if abs(refined - angle) > 12.0:
            return None
        return refined

    def _rectangle_fit_score(self, pts2d: np.ndarray, theta: float) -> float:
        c, s = np.cos(theta), np.sin(theta)
        u = pts2d[:, 0] * c + pts2d[:, 1] * s
        v = -pts2d[:, 0] * s + pts2d[:, 1] * c

        du = np.minimum(np.abs(u - u.min()), np.abs(u - u.max()))
        dv = np.minimum(np.abs(v - v.min()), np.abs(v - v.max()))
        closeness_score = float(np.sum(np.minimum(du, dv) ** 2))
        prior_score = self._dimension_prior_score(
            float(u.max() - u.min()), float(v.max() - v.min()), pts2d.shape[0])
        return closeness_score + prior_score

    def _dimension_prior_score(
        self, extent_u: float, extent_v: float, point_count: int
    ) -> float:
        if not bool(self.get_parameter('use_dimension_prior').value):
            return 0.0

        weight = float(self.get_parameter('dimension_prior_weight').value)
        if weight <= 0.0:
            return 0.0

        trailer_width = float(self.get_parameter('trailer_width').value)
        trailer_length = (
            float(self.get_parameter('trailer_front_oh').value) +
            float(self.get_parameter('trailer_wheel_base').value) +
            float(self.get_parameter('trailer_rear_oh').value)
        )
        width_tol = float(
            self.get_parameter('dimension_width_tolerance_m').value)
        length_margin = float(
            self.get_parameter('dimension_length_margin_m').value)
        if trailer_width <= 0.0 or trailer_length <= 0.0:
            return 0.0

        width_error = min(
            abs(extent_u - trailer_width), abs(extent_v - trailer_width))
        width_error = max(0.0, width_error - width_tol)
        length_excess = max(
            0.0, max(extent_u, extent_v) - (trailer_length + length_margin))
        return float(point_count) * weight * (width_error ** 2 + length_excess ** 2)

    def _heading_prior_penalty(
        self, pts2d: np.ndarray, rectangle_theta: float, heading: float
    ) -> float:
        if not bool(self.get_parameter('use_dimension_prior').value):
            return 0.0

        weight = float(self.get_parameter('dimension_heading_weight').value)
        if weight <= 0.0:
            return 0.0

        trailer_width = float(self.get_parameter('trailer_width').value)
        width_tol = float(
            self.get_parameter('dimension_width_tolerance_m').value)
        if trailer_width <= 0.0:
            return 0.0

        extent_u, extent_v = self._rectangle_extents(pts2d, rectangle_theta)
        err_u = abs(extent_u - trailer_width)
        err_v = abs(extent_v - trailer_width)
        if abs(err_u - err_v) < width_tol:
            return 0.0

        lateral_axis = rectangle_theta if err_u < err_v else rectangle_theta + np.pi / 2.0
        longitudinal_axes = [
            (lateral_axis + np.pi / 2.0) % (2.0 * np.pi),
            (lateral_axis + 3.0 * np.pi / 2.0) % (2.0 * np.pi),
        ]
        axis_error = min(self._angle_diff(heading, axis) for axis in longitudinal_axes)
        return weight * axis_error

    @staticmethod
    def _rectangle_extents(pts2d: np.ndarray, theta: float) -> tuple[float, float]:
        c, s = np.cos(theta), np.sin(theta)
        u = pts2d[:, 0] * c + pts2d[:, 1] * s
        v = -pts2d[:, 0] * s + pts2d[:, 1] * c
        return float(u.max() - u.min()), float(v.max() - v.min())

    @staticmethod
    def _angle_diff(a: float, b: float) -> float:
        d = abs(a - b) % (2.0 * np.pi)
        return float(min(d, 2.0 * np.pi - d))

    # ══════════════════════════════════════════════════════════════════════════
    #  Kalman filter  –  constant angular-velocity model
    # ══════════════════════════════════════════════════════════════════════════

    def _reset_recovery(self):
        self._recovery_angles.clear()
        self._recovery_time = 0.0

    def _kalman_update(self, measurement: float, dt: float) -> float | None:
        if not np.isfinite(measurement):
            self._reset_recovery()
            return None
        if dt > 0.3:
            self._reset_recovery()
        F = np.array([[1.0, dt],
                      [0.0, 1.0]])

        # Predict
        x_pred = F @ self.kf_x
        P_pred = F @ self.kf_P @ F.T + self.kf_Q

        # Innovation and Mahalanobis gating
        z = np.array([[measurement]])
        innovation = z - self.kf_H @ x_pred
        S = self.kf_H @ P_pred @ self.kf_H.T + self.kf_R
        mahal = float((innovation.T @ np.linalg.inv(S) @ innovation).item())

        if mahal > self.kf_innovation_gate:
            # Withhold feedback until consecutive nearby fits establish a new
            # heading. Isolated outliers and alternate rectangle axes remain
            # rejected indefinitely, without extrapolating stale velocity.
            # Even a repeatable hinged fit can be the wrong face.
            nearby = abs(measurement - float(self.kf_x[0, 0])) <= 40.0
            if not nearby:
                self._reset_recovery()
            else:
                if self._recovery_angles and abs(measurement - self._recovery_angles[-1]) > 3.0:
                    self._reset_recovery()
                self._recovery_angles.append(measurement)
                self._recovery_time += dt
                if len(self._recovery_angles) == 5 and self._recovery_time >= 0.4:
                    self.kf_x = np.array([[measurement], [0.0]])
                    self.kf_P = np.diag([4.0, 10.0])
                    self.angle_buffer.clear()
                    self._reset_recovery()
                    self.get_logger().info('Hitch tracking recovered from consistent nearby detections')
                    return float(measurement)
            self.get_logger().warning(
                f"KF gate reject: innovation={float(innovation[0,0]):+.1f}°  "
                f"mahal={mahal:.1f}")
            self.kf_x[1, 0] = 0.0
            return None
        else:
            self._reset_recovery()
            K = P_pred @ self.kf_H.T @ np.linalg.inv(S)
            self.kf_x = x_pred + K @ innovation
            self.kf_P = (np.eye(2) - K @ self.kf_H) @ P_pred

        return float(self.kf_x[0, 0])

    # ══════════════════════════════════════════════════════════════════════════
    #  Visualisation
    # ══════════════════════════════════════════════════════════════════════════

    def _publish_markers(self, roi_bounds, roi_points: np.ndarray,
                         raw_angle: float, moving_avg: float,
                         kalman_angle: float, header) -> None:
        markers = MarkerArray()
        lifetime_msg = _MARKER_LIFETIME.to_msg()
        x_min, x_max, y_min, y_max, z_min, z_max = roi_bounds

        # ── Marker 0: 3-D ROI bounding box (green wire-frame) ────────────────
        bbox = Marker()
        bbox.header = header
        bbox.ns = 'hitch_roi'
        bbox.id = 0
        bbox.type = Marker.LINE_LIST
        bbox.action = Marker.ADD
        bbox.lifetime = lifetime_msg
        bbox.scale.x = 0.03          # line width  (m)
        bbox.color.r = 0.0
        bbox.color.g = 1.0
        bbox.color.b = 0.0
        bbox.color.a = 0.9

        corners = [
            (x_min, y_min, z_min), (x_max, y_min, z_min),   # 0 1
            (x_min, y_max, z_min), (x_max, y_max, z_min),   # 2 3
            (x_min, y_min, z_max), (x_max, y_min, z_max),   # 4 5
            (x_min, y_max, z_max), (x_max, y_max, z_max),   # 6 7
        ]
        edges = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for a, b in edges:
            for idx in (a, b):
                cx, cy, cz = corners[idx]
                bbox.points.append(Point(x=cx, y=cy, z=cz))
        markers.markers.append(bbox)

        # ── Marker 1: Kalman-filtered heading arrow (orange) ─────────────────
        if roi_points.shape[0] >= 3:
            mean_pt = np.mean(roi_points, axis=0)
            heading_rad = np.radians(kalman_angle)
            arrow_len = abs(x_max - x_min) * 0.8   # scale with ROI size

            arrow = Marker()
            arrow.header = header
            arrow.ns = 'hitch_direction'
            arrow.id = 1
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.lifetime = lifetime_msg
            arrow.scale.x = 0.06    # shaft diameter
            arrow.scale.y = 0.12    # head diameter
            arrow.scale.z = 0.15    # head length
            arrow.color.r = 1.0
            arrow.color.g = 0.5
            arrow.color.b = 0.0
            arrow.color.a = 1.0
            arrow.points = [
                Point(x=float(mean_pt[0]),
                      y=float(mean_pt[1]),
                      z=float(mean_pt[2])),
                Point(x=float(mean_pt[0] + np.cos(heading_rad) * arrow_len),
                      y=float(mean_pt[1] + np.sin(heading_rad) * arrow_len),
                      z=float(mean_pt[2])),
            ]
            markers.markers.append(arrow)

        # ── Marker 2: text overlay ────────────────────────────────────────────
        text = Marker()
        text.header = header
        text.ns = 'hitch_text'
        text.id = 2
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.lifetime = lifetime_msg
        text.pose.position.x = float((x_min + x_max) / 2.0)
        text.pose.position.y = float((y_min + y_max) / 2.0)
        text.pose.position.z = float(z_max + 0.2)
        text.scale.z = 0.25
        text.color.r = 1.0
        text.color.g = 1.0
        text.color.b = 1.0
        text.color.a = 1.0
        text.text = (f"Raw:{raw_angle:+.1f}\n"
                     f"MA:{moving_avg:+.1f}\n"
                     f"KF:{kalman_angle:+.1f}")
        markers.markers.append(text)

        self.marker_pub.publish(markers)

    # ══════════════════════════════════════════════════════════════════════════
    #  Utility
    # ══════════════════════════════════════════════════════════════════════════

    def _pub_float(self, publisher, value: float) -> None:
        msg = Float64()
        msg.data = float(value)
        publisher.publish(msg)

    @staticmethod
    def _stamp_to_nanoseconds(stamp) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _publish_trailer_state(self, angle_deg: float, stamp) -> None:
        if not bool(self.get_parameter('publish_trailer_state').value):
            return

        max_abs_deg = float(self.get_parameter('max_abs_hitch_angle_deg').value)

        calibrated_deg = self._calibrated_angle(angle_deg)
        if not np.isfinite(calibrated_deg) or (max_abs_deg > 0.0 and abs(calibrated_deg) > max_abs_deg):
            return

        msg = TrailerState()
        msg.stamp = stamp
        msg.hitch_angle = float(np.radians(calibrated_deg))
        msg.hitch_rate = float(np.radians(self._calibrated_rate(angle_deg, float(self.kf_x[1, 0]))))
        self.trailer_state_pub.publish(msg)


# ─────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = HitchAngleEstimatorFiltered()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
