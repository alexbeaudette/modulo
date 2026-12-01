"""V5 yard planner node: lanelet2 map + robot state + goal -> MPC reference pair.

Runs the vendored V5 planner (``planner_core.v5``, see ``v5_adapter.py``) and
publishes its plan to ``truck_trailer_mpc`` through the same
reference pair contract as every planner in this package (``PlannerNode``).

  inputs
    lanelet2_map_path                 the AgileX lanelet2_map.osm (parameter)
    /localization/kinematic_state     truck rear-axle pose + speed
    /vehicle/trailer_state            hitch angle (psi_truck - psi_trailer)
    /vehicle/status/steering_status   current steering (start steering)
    /planning/mission_planning/goal   PoseStamped = parked TRAILER REAR-AXLE pose

  outputs
    /planning/planner/trajectory + /planning/planner/trailer_path  (one gear segment at a time)
    ~/status          std_msgs/String, latched: what the planner is doing
    ~/occupancy_grid  nav_msgs/OccupancyGrid, latched: how the map was read
    ~/markers         visualization_msgs/MarkerArray, latched: bays, plan, goal

Behaviour
  * A goal is planned once, from the measured state, when the vehicle is
    stopped. Planning runs in a worker thread (V5 budget ``total_seconds``).
  * The plan is published one single-gear segment at a time (as AgileX's
    freespace planner does): the MPC's nearest-point search would otherwise
    jump from a forward leg onto the reverse leg that passes beside it. The
    next segment is published once the vehicle has stopped within
    ``segment_arrival_tolerance_m`` of the current segment's end. (The
    controller stops by itself at the end of each published segment.)
  * At the end of the last segment the trailer rear axle is checked against
    the goal (``goal_position_tolerance_m``, ``goal_yaw_tolerance_deg``).
  * Replanning (``replan_on_goal_miss``, at most ``max_replans`` per goal): when
    the goal is missed, when the vehicle stops level with a segment end but
    outside ``segment_arrival_tolerance_m`` of it, or when it has been stopped
    short of the end for ``stall_replan_s``, the same goal is planned again
    from where the vehicle stands. With it off the vehicle stays stopped and
    ``~/status`` says why.
  * Collision stop (switched by the app or ``collision_stop_map`` /
    ``collision_stop_lidar``): while driving, the truck and trailer outlines
    are predicted ``LOOKAHEAD_S`` ahead at the measured speed and steering. If
    one would come within ``collision_margin`` of a mapped wall, or of LiDAR
    obstacle points (``/perception/obstacle_points``, on two scans in a row),
    a short stop reference ending at the vehicle is published (the controller
    holds stopped at a reference end) and the plan is dropped: send the goal
    again to continue. The hitch angle is not limited here.
  * Leaving the plan: when the trailer rear axle has been more than
    ``replan_deviation_m`` from its planned path for ``OFF_PATH_HOLD_S``, the
    vehicle is stopped the same way and, once stopped, the goal is replanned
    from there as above (same toggle and replan limit).
  * A new goal while driving: the current segment is finished (nothing new is
    published), then the new goal is planned from where the vehicle stopped.
  * A failed plan publishes nothing; check ``~/status`` and the log.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, replace
import json
from agilex_safety.planner import PlannerGate, overlay_polygons

import numpy as np
import rclpy

from .lanelet2_map import load_lanelet2_map
from .planner_node import PlannerNode
from .reference_publisher import ReferencePoint, reference_qos
from .v5_adapter import (
    PARAMETER_DEFAULTS,
    GoalPose,
    RobotV5Planner,
    StartState,
    collisions_ahead,
    goal_error,
    path_deviation,
    predicted_states,
    robot_from_parameters,
    segment_progress,
    stop_reference,
    stopped_action,
)

# Off the path for this long before stopping: rides out a single bad pose or
# hitch reading.
OFF_PATH_HOLD_S = 0.5
# Collision stop: how far ahead the rig is predicted (at the measured speed and
# steering, at least LOOKAHEAD_MIN_M), and what counts as a LiDAR obstacle.
LOOKAHEAD_S = 1.0
LOOKAHEAD_MIN_M = 0.1
LIDAR_MIN_POINTS = 3
LIDAR_SCANS = 2
OBSTACLE_POINTS_TIMEOUT_S = 0.3


def _yaw(quaternion) -> float:
    return math.atan2(2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
                      1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z))


class V5PlannerNode(PlannerNode):
    """``PlannerNode`` whose ``plan()`` serves V5 segments."""

    def __init__(self) -> None:
        super().__init__()
        self.declare_parameter("lanelet2_map_path", "")
        self.declare_parameter("steering_topic", "/vehicle/status/steering_status")
        # Robot geometry and V5 settings (l1/l1c/l2 are declared by PlannerNode).
        for name, default in PARAMETER_DEFAULTS.items():
            if not self.has_parameter(name):
                self.declare_parameter(name, default)
        self.declare_parameter("stopped_speed_mps", 0.02)
        self.declare_parameter("stopped_hold_s", 1.0)
        self.declare_parameter("segment_arrival_tolerance_m", 0.3)
        self.declare_parameter("goal_position_tolerance_m", 0.20)
        self.declare_parameter("goal_yaw_tolerance_deg", 5.0)
        self.declare_parameter("replan_on_goal_miss", True)
        self.declare_parameter("max_replans", 3)
        self.declare_parameter("stall_replan_s", 10.0)
        self.declare_parameter("replan_deviation_m", 0.5)
        self.declare_parameter("collision_stop_map", True)
        self.declare_parameter("collision_stop_lidar", True)
        self.declare_parameter("obstacle_points_topic", "/perception/obstacle_points")

        self.steering = None
        self._lock = threading.Lock()
        self._pending_goal = None          # PoseStamped waiting to be planned
        self._worker: threading.Thread | None = None
        self._cancel = threading.Event()
        self._plan = None                  # RobotPlan being executed
        self._segment = 0
        self._goal_msg = None              # goal of the current mission (replans reuse it)
        self._goal: GoalPose | None = None
        self._replans = 0                  # replans used for the current goal
        self._stopped_since: float | None = None
        self._off_path_since: float | None = None
        self._stop_reason: str | None = None   # why a stop reference replaced the segment
        self._stop_replans = False             # replan once stopped (else drop the plan)
        self._stop_points: list[ReferencePoint] | None = None
        self._collision_stop = {source: bool(self.get_parameter(f"collision_stop_{source}").value)
                                for source in ("map", "lidar")}
        self._obstacles = None                 # (N x 2 base_link points, stamp, monotonic arrival)
        self._lidar_hit_scans = 0
        self._lidar_counted_stamp = None
        self._last_wait_log_s = 0.0
        self._published_key = None
        self._published_points: list[ReferencePoint] = []
        self.declare_parameter('pedestrian_safety_enabled', False)
        self._pedestrian_enabled = bool(self.get_parameter('pedestrian_safety_enabled').value)
        self._pedestrian = PlannerGate()
        self._pedestrian_handled = 0
        self._pedestrian_yielded = False
        from std_msgs.msg import Float64MultiArray, String
        self._pedestrian_pub = self.create_publisher(String, '/safety/pedestrian/planner_status', 1)
        if self._pedestrian_enabled:
            self.create_subscription(Float64MultiArray, '/safety/pedestrian/planner',
                                     lambda msg: self._pedestrian.receive(msg.data), 1)

        self._create_v5_interfaces()
        self.planner = self._build_planner()
        if self.planner is not None:
            self._publish_map()

    # ------------------------------------------------------------ set-up

    def _create_v5_interfaces(self) -> None:
        from agilex_msgs.msg import SteeringReport
        from nav_msgs.msg import OccupancyGrid
        from std_msgs.msg import String
        from visualization_msgs.msg import MarkerArray

        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Bool

        self.create_subscription(SteeringReport, str(self.get_parameter("steering_topic").value),
                                 self._on_steering, 1)
        latched = reference_qos()
        self.create_subscription(PointCloud2, str(self.get_parameter("obstacle_points_topic").value),
                                 self._on_obstacles, qos_profile_sensor_data)
        for source in ("map", "lidar"):
            self.create_subscription(Bool, f"/safety/collision_stop/{source}",
                                     lambda msg, source=source: self._on_collision_stop(source, msg.data), latched)
        self._status_pub = self.create_publisher(String, "~/status", latched)
        self._grid_pub = self.create_publisher(OccupancyGrid, "~/occupancy_grid", latched)
        self._marker_pub = self.create_publisher(MarkerArray, "~/markers", latched)

    def _build_planner(self) -> RobotV5Planner | None:
        path = str(self.get_parameter("lanelet2_map_path").value)
        if not path:
            self._status("ERROR: lanelet2_map_path is not set; V5 cannot plan")
            return None
        robot, settings = robot_from_parameters(
            {name: self.get_parameter(name).value for name in PARAMETER_DEFAULTS})
        yard_map = load_lanelet2_map(path)
        planner = RobotV5Planner(yard_map, robot, settings)
        self._status(
            f"ready: map {path} ({len(yard_map.parking_spaces)} parking spaces, "
            f"{planner.raster.width}x{planner.raster.height} cells at {settings.grid_resolution_m} m), "
            f"V5 scale {planner.scale:.4f}"
        )
        return planner

    # ------------------------------------------------------------ inputs

    def _on_steering(self, msg) -> None:
        self.steering = msg

    def _on_obstacles(self, msg) -> None:
        from sensor_msgs_py.point_cloud2 import read_points_numpy

        points = read_points_numpy(msg, field_names=("x", "y"), skip_nans=True).reshape(-1, 2).astype(float)
        self._obstacles = (points, (msg.header.stamp.sec, msg.header.stamp.nanosec), time.monotonic())

    def _on_collision_stop(self, source: str, enabled: bool) -> None:
        if self._collision_stop[source] != enabled:
            self._collision_stop[source] = enabled
            self.get_logger().info(f"collision stop ({'map walls' if source == 'map' else 'LiDAR'}): "
                                   f"{'on' if enabled else 'off'}")

    def _on_goal(self, msg) -> None:
        super()._on_goal(msg)
        if msg.header.frame_id and msg.header.frame_id != self.frame_id:
            self._status(f"goal rejected: frame '{msg.header.frame_id}' is not '{self.frame_id}'")
            return
        with self._lock:
            self._pending_goal = msg
            self._replans = 0
            self._cancel.set()      # a running plan for an older goal is abandoned
        self._status("goal received: waiting for the vehicle to stop, then planning")

    # ------------------------------------------------------------ cycle

    def plan(self) -> list[ReferencePoint] | None:
        """Called at plan_rate_hz by PlannerNode; returns the active segment."""

        if self.planner is None:
            return None
        now = time.monotonic()
        stopped_for = self._update_stopped(now)
        stopped = stopped_for >= float(self.get_parameter("stopped_hold_s").value)
        with self._lock:
            pending = self._pending_goal
            busy = self._worker is not None and self._worker.is_alive()
            plan = self._plan
        yielded = self._pedestrian_enabled and self._pedestrian.holding()
        if self._pedestrian_yielded and not yielded:
            self._stopped_since = now
            stopped = False
        self._pedestrian_yielded = yielded
        if self._pedestrian_enabled and not self._pedestrian.fresh():
            self._stopped_since = self._off_path_since = None
            return self._published_points or None
        if (self._pedestrian_enabled and self._pedestrian.generation > self._pedestrian_handled
                and pending is None and self._goal_msg is not None and stopped and not busy):
            self._pedestrian_handled = self._pedestrian.generation
            reverse = bool(plan is not None and plan.segments[self._segment][0].velocity_mps < 0.)
            self._start_planning(self._goal_msg, arrived_in_reverse=reverse,
                                 detour_generation=self._pedestrian_handled)
            busy = True
        if pending is not None and not busy and stopped:
            self._start_planning(pending)
        elif plan is not None and pending is None and not busy and stopped and not yielded:
            self._on_stopped(plan, stopped_for)
        elif pending is not None and not stopped and now - self._last_wait_log_s > 5.0:
            self._last_wait_log_s = now
            self.get_logger().info("new goal pending: waiting for the vehicle to stop")
        if plan is not None and not busy and not stopped and not yielded:
            self._check_tracking(plan, now)
        if yielded:
            self._off_path_since = None
        with self._lock:
            if self._plan is None:
                return None
            if self._stop_points is not None:
                return self._stop_points
            key = (id(self._plan), self._segment)
            if self._published_key != key:
                self._published_key = key
                self._published_points = [ReferencePoint(**asdict(sample))
                                          for sample in self._plan.segments[self._segment]]
            return self._published_points

    def _update_stopped(self, now: float) -> float:
        """Seconds the vehicle has been stopped (0 while moving or unknown)."""
        if self.odometry is None:
            self._stopped_since = None
            return 0.0
        if abs(float(self.odometry.twist.twist.linear.x)) > float(self.get_parameter("stopped_speed_mps").value):
            self._stopped_since = None
            return 0.0
        if self._stopped_since is None:
            self._stopped_since = now
        return now - self._stopped_since

    def _trailer_pose(self) -> tuple[float, float, float]:
        """Trailer rear-axle (x, y, yaw) from the truck pose and hitch angle."""
        pose = self.odometry.pose.pose
        yaw = _yaw(pose.orientation)
        trailer_yaw = yaw - float(self.trailer_state.hitch_angle)
        hitch_x = pose.position.x - self.l1c * math.cos(yaw)
        hitch_y = pose.position.y - self.l1c * math.sin(yaw)
        return (hitch_x - self.l2 * math.cos(trailer_yaw), hitch_y - self.l2 * math.sin(trailer_yaw),
                trailer_yaw)

    def _check_tracking(self, plan, now: float) -> None:
        """Stop where the vehicle is when it would collide or has left the plan (see the module docstring)."""
        if self._stop_reason is not None or self.odometry is None or self.trailer_state is None:
            return
        segment = plan.segments[self._segment]
        x2, y2, _ = self._trailer_pose()
        collision = self._collision_ahead(segment)
        if collision:
            self._stop_here(segment, x2, y2, collision, replan=False)
            return
        limit = float(self.get_parameter("replan_deviation_m").value)
        deviation = path_deviation(segment, x2, y2)
        if limit <= 0.0 or deviation <= limit:
            self._off_path_since = None
            return
        if self._off_path_since is None:
            self._off_path_since = now
        if now - self._off_path_since >= OFF_PATH_HOLD_S:
            self._stop_here(segment, x2, y2, f"trailer {deviation:.2f} m off segment {self._segment + 1}/"
                                             f"{len(plan.segments)} (limit {limit:.2f} m)", replan=True)

    def _collision_ahead(self, segment) -> str | None:
        """Why to stop for a predicted collision (an enabled source), else None."""
        pose = self.odometry.pose.pose
        x, y, yaw = pose.position.x, pose.position.y, _yaw(pose.orientation)
        state = self.planner.start_state(StartState(x, y, yaw, float(self.trailer_state.hitch_angle)))
        speed = abs(float(self.odometry.twist.twist.linear.x))
        gear = 1.0 if segment[0].velocity_mps > 0.0 else -1.0
        steering = 0.0 if self.steering is None else float(self.steering.steering_tire_angle)
        geometry = self.planner.real_geometry
        states = predicted_states(state, steering, gear * max(speed * LOOKAHEAD_S, LOOKAHEAD_MIN_M), geometry)
        points, stamp = None, None
        if self._obstacles is not None and time.monotonic() - self._obstacles[2] <= OBSTACLE_POINTS_TIMEOUT_S:
            local, stamp, _ = self._obstacles
            cosine, sine = math.cos(yaw), math.sin(yaw)
            points = np.column_stack((x + local[:, 0] * cosine - local[:, 1] * sine,
                                      y + local[:, 0] * sine + local[:, 1] * cosine))
        found = collisions_ahead(states, geometry, self.planner.real_checker, points, LIDAR_MIN_POINTS)
        if stamp is not None and stamp != self._lidar_counted_stamp:   # count each scan once
            self._lidar_counted_stamp = stamp
            self._lidar_hit_scans = self._lidar_hit_scans + 1 if "lidar" in found else 0
        if self._lidar_hit_scans < LIDAR_SCANS:
            found.pop("lidar", None)
        margin = self.planner.robot.collision_margin
        for source, (distance, body) in found.items():
            what = "a mapped wall" if source == "map" else "a LiDAR obstacle"
            where = "now" if distance <= 0.0 else f"in {distance:.2f} m"
            reason = f"{body} would come within {margin:.2f} m of {what} {where}"
            if self._collision_stop[source]:
                return reason
            self.get_logger().info(f"collision stop is off ({source}); it would stop: {reason}",
                                   throttle_duration_sec=2.0)
        return None

    def _stop_here(self, segment, trailer_x: float, trailer_y: float, reason: str, *, replan: bool) -> None:
        self._off_path_since = None
        with self._lock:
            self._stop_points = [ReferencePoint(**asdict(sample))
                                 for sample in stop_reference(segment, trailer_x, trailer_y)]
            self._stop_reason = reason
            self._stop_replans = replan
        self._status(f"{'leaving the plan' if replan else 'collision stop'}: {reason}; stopping")

    def _goal_text(self) -> str:
        x2, y2, yaw2 = self._trailer_pose()
        position_error, yaw_error = goal_error(self._goal, x2, y2, yaw2)
        return f"trailer axle {position_error:.2f} m / {math.degrees(yaw_error):.1f} deg from the goal"

    def _on_stopped(self, plan, stopped_for: float) -> None:
        """Vehicle stopped while a plan is active: advance, finish or replan."""
        if self.trailer_state is None or self._goal is None:
            return
        segment = plan.segments[self._segment]
        if self._stop_reason is not None:
            if self._stop_replans:
                self._missed(f"stopped {self._stop_reason}", segment, give_up=True)
            else:
                with self._lock:
                    self._plan = None
                self._status(f"collision stop: {self._stop_reason}; stopped. Send the goal again to continue")
            return
        where = f"segment {self._segment + 1}/{len(plan.segments)}"
        x2, y2, yaw2 = self._trailer_pose()
        progress = segment_progress(segment, x2, y2)
        position_error, yaw_error = goal_error(self._goal, x2, y2, yaw2)
        tolerance = float(self.get_parameter("segment_arrival_tolerance_m").value)
        stall_s = float(self.get_parameter("stall_replan_s").value)
        action = stopped_action(
            progress,
            last_segment=self._segment + 1 == len(plan.segments),
            arrival_tolerance_m=tolerance,
            stalled=stall_s > 0.0 and stopped_for >= stall_s,
            goal_within_tolerance=(
                position_error <= float(self.get_parameter("goal_position_tolerance_m").value)
                and math.degrees(yaw_error) <= float(self.get_parameter("goal_yaw_tolerance_deg").value)
            ),
        )
        if action == "wait":
            now = time.monotonic()
            if now - self._last_wait_log_s > 5.0:
                self._last_wait_log_s = now
                self.get_logger().info(
                    f"vehicle stopped {progress.to_end_m:.2f} m from the end of {where} "
                    f"({progress.along_to_end_m:.2f} m along the path)")
        elif action == "advance":
            with self._lock:
                self._segment += 1
            self._stopped_since = None
            self._status(f"segment {self._segment + 1}/{len(plan.segments)} published")
        elif action == "goal_reached":
            with self._lock:
                self._plan = None
            self._status(f"goal reached: {self._goal_text()}")
        elif action == "goal_missed":
            self._missed(f"goal missed: {self._goal_text()}", segment, give_up=True)
        elif action == "segment_missed":
            self._missed(f"stopped {progress.to_end_m:.2f} m from the end of {where} "
                         f"(tolerance {tolerance:.2f} m)", segment, give_up=True)
        else:
            self._missed(f"stalled {progress.along_to_end_m:.2f} m before the end of {where}", segment,
                         give_up=False)

    def _missed(self, reason: str, segment, *, give_up: bool) -> None:
        """Replan the current goal from here if enabled; otherwise report.

        ``give_up``: without a replan the plan is dropped (the controller holds
        the vehicle at the segment end). A stall keeps the plan, since the
        controller may still move on.
        """
        limit = int(self.get_parameter("max_replans").value)
        if bool(self.get_parameter("replan_on_goal_miss").value) and self._replans < limit:
            self._replans += 1
            self._status(f"{reason}; replanning from here ({self._replans}/{limit})")
            self._start_planning(self._goal_msg, arrived_in_reverse=segment[0].velocity_mps < 0.0)
            return
        why = f"no replans left ({limit} used)" if bool(self.get_parameter("replan_on_goal_miss").value) \
            else "replanning is off"
        if give_up:
            with self._lock:
                self._plan = None
            self._status(f"{reason}; {why}, send a new goal")
        else:
            self._status(f"{reason}; {why}")

    def _start_planning(self, goal_msg, *, arrived_in_reverse: bool = False, detour_generation=None) -> None:
        missing = [name for name, value in (("odometry", self.odometry), ("trailer state", self.trailer_state))
                   if value is None]
        if missing:
            self._status(f"cannot plan yet: no {', '.join(missing)}")
            return
        pose = self.odometry.pose.pose
        start = StartState(
            pose.position.x, pose.position.y, _yaw(pose.orientation), float(self.trailer_state.hitch_angle),
            0.0 if self.steering is None else float(self.steering.steering_tire_angle),
            arrived_in_reverse,
        )
        goal = GoalPose(goal_msg.pose.position.x, goal_msg.pose.position.y, _yaw(goal_msg.pose.orientation))
        search_planner = self.planner
        if self._pedestrian_enabled:
            if not self._pedestrian.fresh():
                return
            yard = replace(self.planner.yard_map, obstacles=self.planner.yard_map.obstacles+
                overlay_polygons(self._pedestrian.boxes, self.planner.settings.grid_resolution_m))
            search_planner = RobotV5Planner(yard, self.planner.robot, self.planner.settings,
                                            self.planner.configuration)
        with self._lock:
            self._pending_goal = None
            self._goal_msg, self._goal = goal_msg, goal
            if detour_generation is None:
                self._plan = None
                self._stop_points = self._stop_reason = self._off_path_since = None
            self._cancel = threading.Event()
            cancel = self._cancel
            self._worker = threading.Thread(target=self._run_plan,
                args=(start, goal, cancel, search_planner, detour_generation), daemon=True)
            self._worker.start()
        self._status(f"planning: start ({start.x:.2f}, {start.y:.2f}, {math.degrees(start.yaw):.1f} deg, "
                     f"hitch {math.degrees(start.hitch_angle):.1f} deg) -> trailer goal ({goal.x:.2f}, "
                     f"{goal.y:.2f}, {math.degrees(goal.yaw):.1f} deg)")

    def _run_plan(self, start, goal, cancel, search_planner=None, detour_generation=None) -> None:
        def result_status(state):
            if detour_generation is not None:
                from std_msgs.msg import String
                self._pedestrian_pub.publish(String(data=json.dumps(dict(
                    schema='agilex.pedestrian_planner.v1', generation=detour_generation, state=state))))
        try:
            result = (search_planner or self.planner).plan(start, goal, cancel_requested=cancel.is_set)
        except Exception as exc:  # noqa: BLE001 - report, never kill the node
            self._status(f"planning error: {type(exc).__name__}: {exc}")
            result_status('failed')
            return
        if cancel.is_set() or (self._pedestrian_enabled and not self._pedestrian.fresh()):
            result_status('failed')
            self.get_logger().info("plan for a superseded goal discarded")
            return
        if not result.success:
            hint = "; V5 cannot start from this pose: move the vehicle and send the goal again" \
                if result.failure_reason.startswith("invalid_start") else ""
            self._status(result.summary() + hint)
            result_status('failed')
            return
        if result.already_at_goal:
            result_status('failed')
            self._status(f"goal reached: already inside the V5 goal region, {self._goal_text()}")
            return
        if self._pedestrian_enabled:
            # Replay every leg against a new occupancy snapshot. A result
            # computed against an earlier scene must not overwrite the held
            # reference when the person or measured vehicle moved meanwhile.
            try:
                pose = self.odometry.pose.pose
                angle = lambda a, b: abs(math.atan2(math.sin(a-b), math.cos(a-b)))
                if (abs(self.odometry.twist.twist.linear.x) > self.get_parameter('stopped_speed_mps').value
                        or math.hypot(pose.position.x-start.x, pose.position.y-start.y) > .05
                        or angle(_yaw(pose.orientation), start.yaw) > .05
                        or (self.steering is not None and abs(float(self.steering.steering_tire_angle)-start.steering) > .05)
                        or angle(float(self.trailer_state.hitch_angle), start.hitch_angle) > .05):
                    raise ValueError('measured stopped start changed during search')
                boxes = self._pedestrian.boxes
                yard = replace(self.planner.yard_map, obstacles=self.planner.yard_map.obstacles+
                    overlay_polygons(boxes, self.planner.settings.grid_resolution_m))
                latest = RobotV5Planner(yard, self.planner.robot, self.planner.settings,
                                        self.planner.configuration)
                reason = latest.verify_real_world(result.states)
                if reason or not self._pedestrian.fresh() or boxes != self._pedestrian.boxes or cancel.is_set():
                    raise ValueError(reason or 'occupancy changed during replacement validation')
            except Exception as error:
                result_status('failed')
                self._status(f'pedestrian replacement rejected: {error}')
                return
        with self._lock:
            self._plan = result
            self._segment = 0
            self._stop_points = self._stop_reason = self._off_path_since = None
        result_status('accepted')
        self._stopped_since = None
        self._status(result.summary() + f"; segment 1/{len(result.segments)} published")
        self._publish_markers(result, goal)

    # ------------------------------------------------------------ debug output

    def _status(self, text: str) -> None:
        from std_msgs.msg import String

        if text == getattr(self, "_last_status", None):
            return
        self._last_status = text
        if text.startswith(("ERROR", "planning error", "V5 failed", "cannot", "goal rejected")):
            self.get_logger().error(text)
        else:
            self.get_logger().info(text)
        self._status_pub.publish(String(data=text))

    def _publish_map(self) -> None:
        from geometry_msgs.msg import Pose
        from nav_msgs.msg import OccupancyGrid

        raster = self.planner.raster
        msg = OccupancyGrid()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = float(raster.resolution)
        msg.info.width, msg.info.height = int(raster.width), int(raster.height)
        msg.info.origin = Pose()
        msg.info.origin.position.x, msg.info.origin.position.y = float(raster.origin_x), float(raster.origin_y)
        msg.info.origin.orientation.w = 1.0
        msg.data = [int(value) for value in raster.data.ravel()]
        self._grid_pub.publish(msg)
        self._publish_markers(None, None)

    def _publish_markers(self, result, goal) -> None:
        from geometry_msgs.msg import Point
        from std_msgs.msg import ColorRGBA
        from visualization_msgs.msg import Marker, MarkerArray

        stamp = self.get_clock().now().to_msg()
        markers = MarkerArray()
        clear = Marker(action=Marker.DELETEALL)
        clear.header.frame_id = self.frame_id
        markers.markers.append(clear)

        def strip(namespace, identifier, points, color, width=0.03):
            marker = Marker(type=Marker.LINE_STRIP, action=Marker.ADD, ns=namespace, id=identifier)
            marker.header.frame_id, marker.header.stamp = self.frame_id, stamp
            marker.pose.orientation.w = 1.0
            marker.scale.x = width
            marker.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=1.0)
            marker.points = [Point(x=float(x), y=float(y), z=0.05) for x, y in points]
            markers.markers.append(marker)

        target = None if result is None else result.target_space_id
        for index, space in enumerate(self.planner.yard_map.parking_spaces):
            color = (1.0, 0.6, 0.0) if space.space_id == target else (
                (0.6, 0.1, 0.1) if space.occupied or space.space_id in self.planner.settings.occupied_space_ids
                else (0.2, 0.4, 1.0))
            strip("parking_spaces", index, (*space.polygon, space.polygon[0]), color)
        if result is not None:
            for index, segment in enumerate(result.segments):
                color = (0.1, 0.8, 0.1) if segment[0].velocity_mps > 0 else (0.9, 0.1, 0.1)
                strip("v5_trailer_path", index, [(s.trailer_x, s.trailer_y) for s in segment], color, 0.05)
                strip("v5_truck_path", index, [(s.truck_x, s.truck_y) for s in segment], (0.6, 0.6, 0.6), 0.02)
            if goal is not None:
                from planner_core.common import articulated_footprint_corners

                state = self.planner.goal_state(goal, result.arrival_direction)
                corners = articulated_footprint_corners(state, self.planner.real_geometry)
                strip("goal_footprint", 0, (*corners.trailer, corners.trailer[0]), (1.0, 1.0, 0.0))
                strip("goal_footprint", 1, (*corners.truck, corners.truck[0]), (1.0, 1.0, 0.0))
        self._marker_pub.publish(markers)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = V5PlannerNode()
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
