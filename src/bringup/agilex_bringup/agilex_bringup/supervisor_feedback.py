"""Feedback readiness, goal replay, motion watchdogs and status publication."""
from copy import deepcopy
import json
import math
import time

from .session import CONTROLLERS, PLANNERS, MapMaker, controller_options, planner_options
from .supervisor_state import (
    CAN_START_TIMEOUT_S, ENGAGE_GRACE_S, FEEDBACK_RECOVERY_S, FILES_PERIOD_S, STALE_AFTER_S,
    STATUS_PERIOD_S,
)


class SessionFeedback:
    def __init__(self, node):
        self.node = node

    def lidar(self, msg):
        """Record scan timing without adding raw clouds to experiment bags."""
        node = self.node
        from std_msgs.msg import String

        received = time.monotonic()
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        previous = node._last_lidar_timing
        arrival_gap = None if previous is None else received - previous[0]
        stamp_gap = None if previous is None else (stamp_ns - previous[1]) * 1e-9
        age = None if stamp_ns <= 0 else (node.get_clock().now().nanoseconds - stamp_ns) * 1e-9
        points = msg.width * msg.height
        node._last_lidar_timing = (received, stamp_ns)
        node._seen("LiDAR", points > 0)
        timing = dict(stamp_ns=stamp_ns, arrival_gap_s=arrival_gap, stamp_gap_s=stamp_gap,
                      age_s=age, points=points)
        node.lidar_timing_pub.publish(String(data=json.dumps(timing, allow_nan=False)))
        if arrival_gap is not None and (arrival_gap > 0.3 or stamp_gap > 0.3 or stamp_gap <= 0):
            node.get_logger().warning(
                f"LiDAR timing interruption: receive gap {arrival_gap:.3f} s, "
                f"scan stamp gap {stamp_gap:.3f} s, age {age}, points {points}")

    def seen(self, name, valid):
        node = self.node
        if valid:
            node.seen[name] = time.monotonic()
        else:
            node.seen.pop(name, None)

    def odometry(self, msg):
        node = self.node
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        velocity, yaw_rate = msg.twist.twist.linear.x, msg.twist.twist.angular.z
        values = (p.x, p.y, q.z, q.w, velocity, yaw_rate)
        valid = msg.header.frame_id == "map" and all(map(math.isfinite, values))
        node._seen("Pose", valid)
        node._motion_feedback = (time.monotonic(), velocity, yaw_rate) if valid else None

    def observing(self):
        node = self.node
        return bool(node.session.processes) and not node.session.sensor_recording and not node.busy

    def goal(self, msg):
        node = self.node
        if msg == node._last_replayed_goal:
            # Our replay can be delivered after a Clear map request. It must
            # never recreate a goal that the operator has just cleared.
            node._last_replayed_goal = None
            return
        node._saved_goal = deepcopy(msg)
        node._goal_pending = not node.session.motion or node.busy
        if not node._observing():
            return
        where = f"({msg.pose.position.x:.1f}, {msg.pose.position.y:.1f})"
        node.message = f"Goal {where} received: planning…" if node.session.motion else \
            f"Goal {where} saved. Engage to plan from the current pose."

    def clear_goal(self, request, response):
        node = self.node
        node._saved_goal = None
        node._goal_pending = False
        response.success, response.message = True, "Saved goal cleared."
        return response

    def engage(self):
        node = self.node
        node._differential_plan_status = node._differential_control_status = ""
        # Restarting the passive CAN driver invalidates its old feedback. Wait
        # for the replacement's publishers before starting anything that can
        # produce motion, rather than racing DDS discovery against the watchdog.
        if node.session.config.mode == "robot":
            node.session.run(wait_for_feedback=node._wait_for_can_feedback)
        else:
            node.session.run()
        node._goal_pending = node._saved_goal is not None

    def wait_for_can_feedback(self):
        node = self.node
        started = time.monotonic()
        names = node.runtime(node.session.config).engage_feedback
        while True:
            node.stop_command()
            failures = node.session.failures()
            if failures:
                raise RuntimeError("Component exited while engaging: " + ", ".join(failures))
            missing = [name for name in names
                       if node.seen.get(name, -math.inf) <= started or not node.fresh(name)]
            missing += [name for name in node._missing() if name not in missing]
            if not missing:
                return
            if time.monotonic() - started >= CAN_START_TIMEOUT_S:
                raise RuntimeError("Engage failed: waiting for fresh feedback (" + ", ".join(missing) + ")")
            node.message = "Engaging: waiting for fresh feedback (" + ", ".join(missing) + ")"
            time.sleep(0.05)

    def resume_goal(self):
        node = self.node
        if not (node._goal_pending and node._saved_goal is not None
                and node.session.motion and not node.busy and node.ready()):
            return
        # Launch returning does not mean DDS has discovered the new planner.
        endpoints = node.get_subscriptions_info_by_topic('/planning/mission_planning/goal')
        if not any(info.node_name in ('planner', 'truck_hybrid_astar') for info in endpoints):
            return
        goal = deepcopy(node._saved_goal)
        goal.header.stamp = node.get_clock().now().to_msg()
        node._goal_pending = False
        node._last_replayed_goal = deepcopy(goal)
        node.goal_pub.publish(goal)
        node.message = 'Saved goal sent: replanning from the current pose…'

    def initial_pose(self, msg):
        node = self.node
        if node._observing():
            runtime = node.session.runtime_for(node.session.config)
            matching = any(node.component == "lidar" for node in runtime.nodes)
            node.message = ("Initial pose set." if node.session.config.mode != "robot" else
                            "Initial pose set: localization is matching the LiDAR to the map…" if matching else
                            "Initial pose set for dead reckoning.")

    def planner_status(self, msg):
        node = self.node
        if (node._observing() and node.session.motion and msg.data
                and node._feedback_pause_since is None):
            node.message = "Planner: " + msg.data
            if node.session.config.kinematics == "differential":
                node._differential_plan_status = msg.data
                node._show_differential_status()

    def controller_status(self, msg):
        node = self.node
        if (node._observing() and node.session.motion and msg.data
                and node._feedback_pause_since is None
                and node.session.config.kinematics == "differential"):
            node._differential_control_status = msg.data
            node._show_differential_status()

    def show_differential_status(self):
        node = self.node
        node.message = "\n".join(f"{label}: {text}" for label, text in (
            ("Planner", node._differential_plan_status),
            ("Controller", node._differential_control_status)) if text)

    def fresh(self, name):
        node = self.node
        return time.monotonic() - node.seen.get(name, -math.inf) < STALE_AFTER_S

    def required_feedback(self, config):
        node = self.node
        return list(node.runtime(config).feedback)

    def feedback_detail(self, name):
        node = self.node
        received, detail = node._diagnostics.get(name, (-math.inf, ""))
        return f"{name}: {detail}" if detail and 0 <= time.monotonic() - received < STALE_AFTER_S else None

    def runtime(self, config):
        node = self.node
        if node.session.processes and config is node.session.config:
            return node.session.runtime_for(config)
        return config.runtime

    def ready(self):
        node = self.node
        config = node.session.config if node.session.processes else node.config
        runtime = node.runtime(config)
        return not runtime.problem and bool(runtime.feedback) and all(node.fresh(name) for name in runtime.feedback)

    def stop_command(self):
        node = self.node
        msg = node.Control()
        msg.stamp = msg.lateral.stamp = msg.longitudinal.stamp = node.get_clock().now().to_msg()
        node.control_pub.publish(msg)
        node.rpm_stop_pub.publish(node._WheelRpm())
        twist = node._TwistStamped()
        twist.header.stamp, twist.header.frame_id = node.get_clock().now().to_msg(), "base_link"
        node.twist_stop_pub.publish(twist)

    def wait_for_standstill(self):
        node = self.node
        started = time.monotonic()
        deadline = started + 10.
        while True:
            node.stop_command()
            now = time.monotonic()
            feedback = node._motion_feedback
            if (feedback is not None and feedback[0] >= started and 0 <= now - feedback[0] < STALE_AFTER_S
                    and abs(feedback[1]) <= .025 and abs(feedback[2]) <= .05):
                return
            if now > deadline:
                raise RuntimeError("Max speed update stopped: waiting for fresh stationary odometry. Engage again when ready.")
            node.message = "Updating max speed: waiting for the robot to stop…"
            time.sleep(.05)

    def missing(self):
        node = self.node
        return [name for name in node.required_feedback(node.session.config) if not node.fresh(name)]

    def tick(self):
        node = self.node
        session = node.session
        active = bool(session.processes)
        failures = session.failures() if active and not node.busy else []
        manual_allowed = (active and session.config.mode == "robot" and session.config.operation in ("manual", "mapping")
                          and not node.busy and not failures and node.ready())
        node.manual_inhibit_pub.publish(node._Bool(data=not manual_allowed))
        if active and session.config.mode == "robot":
            # Enforce the stop at command arbitration: publishing zeros alone
            # races with the controller's own commands during a sensor pause.
            inhibit = node.busy or not session.motion or not node.ready() or bool(failures)
            node.inhibit_pub.publish(node._Bool(data=inhibit))
        else:
            node.inhibit_pub.publish(node._Bool(data=True))
        if not session.motion or node.busy:
            node._feedback_pause_since = None
        if node.stopping or failures:
            node.stop_command()
        if failures:
            node.message = "Component exited: " + ", ".join(failures) + ". Stop the session and inspect the logs."
            if session.motion:
                node._work(session.stop, node.message, stopping=True)
        elif (active and session.motion and not node.busy and not node.ready()
                and time.monotonic() - session.motion_since > ENGAGE_GRACE_S):
            node.stop_command()
            missing = node._missing()
            recoverable = session.config.mode == "robot" and set(missing) <= {"LiDAR", "Hitch angle"}
            now = time.monotonic()
            if node._feedback_pause_since is None:
                node._feedback_pause_since = now
                node.get_logger().warning("Feedback interruption: " + ", ".join(missing))
            if recoverable and now - node._feedback_pause_since < FEEDBACK_RECOVERY_S:
                node.message = "Motion paused: waiting for feedback (" + ", ".join(missing) + ")"
            else:
                stale = "Motion stopped: stale feedback (" + ", ".join(missing) + ")"
                node.get_logger().warning(stale)
                node._work(session.stop_motion, stale, stopping=True)
        elif node._feedback_pause_since is not None and node.ready():
            node._feedback_pause_since = None
            node.message = "Feedback recovered; continuing the current plan."
        if session.recorder is not None and not node.busy and not node._saving():
            if session.recorder.poll() is not None:
                if session.sensor_recording:
                    # Nothing left to record for: stop the sensors too.
                    node._work(session.stop, f"Recording stopped: {session.recording_problem()}", stopping=True)
                else:
                    session.recorder = None
                    node.message = f"Recording stopped unexpectedly; see {session.log_dir / 'record.log'}"
            elif session.poll_recording():
                node.message = (f"Recording to {node._short(session.recording_path)}. "
                                + ("Release both bumpers, hold the manual enable bumper to drive, then press Stop."
                                   if session.config.kinematics == "differential" else
                                   "Drive with the RC remote, then press Stop."))
        if isinstance(node.task, MapMaker) and node._task_running() and node.task.progress:
            node.message = f"Making the map from {node.task.bag.name}: {node.task.progress}"
        if time.monotonic() - node._files_s > FILES_PERIOD_S and not node.busy:
            node._refresh_files()
        if active and session.config.operation in ("manual", "mapping") and not node.busy and not failures:
            missing = node._missing()
            if missing:
                node.message = " ".join(node.feedback_detail(name) or f"Waiting for {name}." for name in missing)
            elif node._manual_feedback_waiting:
                node.message = "Manual driving: release both bumpers, then hold the manual enable bumper."
            node._manual_feedback_waiting = bool(missing)
        node._resume_goal()
        node.publish_status()

    def state(self):
        node = self.node
        S = node.Status
        if node.busy:
            return S.STOPPING if node.stopping else S.STARTING
        if node._task_running():
            return S.CHECKING if node.task is node.check else S.MAPPING
        if node.session.processes:
            if node.session.sensor_recording:
                return S.RECORDING
            return S.ENGAGED if node.session.motion else S.OBSERVING
        return S.IDLE

    def sensor_states(self):
        """Live while the robot's sensors run, otherwise the last check."""
        node = self.node
        S = node.Status
        codes = {"": S.SENSOR_UNKNOWN, "waiting": S.SENSOR_WAITING, "ok": S.SENSOR_OK, "failed": S.SENSOR_FAILED}
        config = node.session.config if node.session.processes else node.config
        names = [label for _, label in node.runtime(config).sensors]
        if node.session.processes and node.session.config.mode == "robot":
            return [S.SENSOR_OK if node.fresh(name) else S.SENSOR_FAILED if name in node.seen else S.SENSOR_WAITING
                    for name in names]
        results = node.check.results if node.check is not None else {}
        return [codes[results.get(name, "")] for name in names]

    def publish_status(self, force=False):
        node = self.node
        config = node.session.config if node.session.processes else node.config
        msg = node.Status()
        msg.state, msg.message = node.state(), node.message
        msg.mode, msg.trailer, msg.map = config.mode, config.trailer, config.map_name
        msg.planner, msg.controller = config.planner, config.controller
        msg.can_interface, msg.imu_port = config.can_interface, config.imu_port
        msg.steer_delay_s = config.steer_delay_s
        msg.max_speed_mps = config.max_speed_mps
        msg.vehicle_profile = config.vehicle_profile
        msg.profile_changed, msg.profile_change_message = (
            node.session.profile_changes.status() if node.session.processes else (False, ""))
        runtime = node.runtime(config)
        msg.operation = config.operation
        msg.operations = list(runtime.operations)
        msg.runtime_problem = runtime.problem
        msg.mapping_problem = runtime.mapping_problem
        msg.maps = node.maps
        msg.planners = planner_options(config.mode, config.trailer, config.kinematics) if config.operation == "autonomy" else []
        msg.planner_labels = [PLANNERS[name][0] for name in msg.planners]
        msg.controllers = controller_options(config.trailer, config.kinematics) if config.operation == "autonomy" else []
        msg.controller_labels = [CONTROLLERS[name][0] for name in msg.controllers]
        msg.feedback = node.required_feedback(config)
        msg.feedback_fresh = [node.fresh(name) for name in msg.feedback]
        msg.ready = not runtime.problem and bool(msg.feedback) and all(msg.feedback_fresh)
        msg.recording = node.session.recording
        msg.recording_path = str(node.session.recording_path or "")
        msg.log_dir = str(node.session.log_dir or "")
        msg.sensors = [label for _, label in runtime.sensors]
        msg.sensor_states = node.sensor_states()
        msg.bags = node.bags
        now = time.monotonic()
        if force or msg != node._last_status or now - node._last_status_s >= STATUS_PERIOD_S:
            node._last_status, node._last_status_s = msg, now
            stamped = deepcopy(msg)
            stamped.stamp = node.get_clock().now().to_msg()
            node.status_pub.publish(stamped)
