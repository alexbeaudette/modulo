"""ROS reference conversion and measured stop/gear supervision.

The optimization/feedback formulation lives in the local core subpackage.
ROS poses have spatial samples rather than CarSim timestamps; this adapter
retains planned articulation, derives steering from signed truck distance and
builds explicit time previews without mixing gears.
"""

import numpy as np
from agilex_safety.speed_profile import approach_speed
from truck_lqr.core import wrap
from truck_lqr.reference import split_path


def path_reference(segment):
    from .core.mpc import PathReference

    row = segment.rows
    theta = np.unwrap(row[:, 5])
    kappa = np.gradient(theta, segment.station) * segment.direction
    return PathReference(
        row[:, 3],
        row[:, 4],
        theta,
        segment.station,
        kappa,
        np.full(len(row), segment.direction),
        np.ones(len(row)),
        gamma=wrap(row[:, 2] - row[:, 5]),
    )


def moving_speed(segment, station, backend, stop_distance=0.0):
    """Same departure/interior preview and braking cap as the saved-path suite."""
    row = segment.sample(station)
    ahead = segment.sample(min(station + 0.35, 0.5 * (station + segment.station[-1])))
    remaining = max(0.0, segment.station[-1] - station)
    magnitude = min(
        backend.config.max_speed,
        max(abs(row[6]), abs(ahead[6])),
        approach_speed(remaining, stop_distance, backend.config.max_acceleration, backend.config.dt),
    )
    if remaining < 0.02:
        magnitude = 0.0
    return segment.direction * magnitude


def stage_reference(segment, station, backend, previous, speed_limit_mps=None, stop_distance=0.0):
    config = backend.mpc_config
    states, controls, cursor = [], [], float(station)
    old_speed = float(previous[1])
    for k in range(config.N + 1):
        row = segment.sample(cursor)
        states.append([row[3], row[4], row[5], wrap(row[2] - row[5])])
        speed = moving_speed(segment, cursor, backend, stop_distance)
        if speed_limit_mps is not None:
            speed = float(np.clip(speed, -speed_limit_mps, speed_limit_mps))
        increment = config.V1_rate_max_mps2 * config.Ts
        speed = float(np.clip(speed, old_speed - increment, old_speed + increment))
        if speed_limit_mps is not None:
            speed = float(np.clip(speed, -speed_limit_mps, speed_limit_mps))
        controls.append([float(np.clip(row[7], config.umin, config.umax)), speed])
        old_speed = speed
        cursor = min(
            segment.station[-1], cursor + backend.station_speed(row, speed) * config.Ts
        )
    return {
        "positions": np.asarray(states),
        "controls": np.asarray(controls[:-1]),
        "direction": int(segment.direction),
        # The core already allows sub-floor speeds for reference ramps and
        # fixes zero-speed stages at zero. Declaring every interior stage a
        # transition also permits indefinite zero-speed procrastination.
        "speed_transition": np.full(config.N, backend.minimum_moving_speed_mps is None, dtype=bool),
    }


class ThesisFollower:
    """Common robot supervisor around three unchanged shared formulations."""

    # The tolerance delays the sustained overspeed timer only. Corrective
    # braking starts at the selected limit in either gear.
    robot_speed_limit_mps = 0.50
    overspeed_tolerance_mps = 0.02
    overspeed_timeout_s = 0.20

    def __init__(
        self,
        backend,
        *,
        stop_distance=0.05,
        stopped_speed=0.03,
        stop_hold_s=1.0,
        presteer_tolerance=0.02,
        presteer_timeout_s=5.0,
    ):
        self.backend, self.config = backend, backend.config
        self.stop_distance, self.stopped_speed = stop_distance, stopped_speed
        self.stop_hold_s, self.presteer_tolerance = stop_hold_s, presteer_tolerance
        if not np.isfinite(presteer_timeout_s) or presteer_timeout_s <= 0:
            raise ValueError("presteer timeout must be finite and positive")
        self.presteer_timeout_s = float(presteer_timeout_s)
        # An unreachable actuator target must not be retried by every planner
        # replan (or cleared by a feedback/solver reset). Restart to clear it.
        self._presteer_fault = None
        self.overspeed_stop_mps = min(
            self.robot_speed_limit_mps,
            self.config.max_speed + min(0.04, 0.15 * self.config.max_speed),
        )
        # A new reference or a transport reset cannot release a moving vehicle.
        self._overspeed_hold = False
        self._overspeed_since = None
        self.path, self.segments, self.index, self.finished = None, [], 0, False
        self.prediction = None
        self.reset()

    def reset(self):
        self.station = self.reference_station = None
        self.previous = self.previous_point = None
        self._stopped_since = None
        self._time = 0.0
        self._presteer = True
        self._presteer_started_s = None
        self.last_debug = dict(self._presteer_fault or {})
        self.status = "presteer_timeout" if self._presteer_fault else (
            "ready" if self.segments else "waiting_reference"
        )
        self.backend.reset()

    def set_path(self, rows):
        rows = np.asarray(rows, dtype=float)
        if self.path is not None and np.array_equal(rows, self.path):
            return
        segments = split_path(rows, self.backend)
        self.path, self.segments, self.index, self.finished = (
            rows.copy(),
            segments,
            0,
            False,
        )
        self.reset()

    def _speed_ceiling(self, measured):
        """Return a command magnitude, with zero requesting a measured stop."""
        speed = abs(measured)
        cap = self.config.max_speed
        if self._overspeed_hold and speed <= self.stopped_speed:
            self._overspeed_hold = False
            self._overspeed_since = None
            # Reacquire progress after coasting, retaining the local projection
            # window and active gear. Start from the published zero command.
            self.reference_station = None
            self._presteer = True
            self._presteer_started_s = None
        if not self._overspeed_hold and speed <= min(cap, self.robot_speed_limit_mps) + 1e-6:
            self._overspeed_since = None
            return cap

        if not self._overspeed_hold and speed <= cap + self.overspeed_tolerance_mps + 1e-6:
            self._overspeed_since = None
        elif self._overspeed_since is None:
            self._overspeed_since = self._time
        elapsed = 0.0 if self._overspeed_since is None else self._time - self._overspeed_since
        if (
            speed > self.overspeed_stop_mps + 1e-6
            or elapsed < 0
            or elapsed >= self.overspeed_timeout_s - 1e-6
            or self.previous is None
            or self.previous[1] == 0
        ):
            self._overspeed_hold = True
        # Back off by the measured excess. Never increase the command while
        # above the limit, and never substitute clipped feedback for odometry.
        ceiling = 0.0 if self._overspeed_hold else min(
            abs(self.previous[1]), cap - (speed - cap)
        )
        self.last_debug.update(
            overspeed_elapsed_s=elapsed, overspeed_ceiling_mps=ceiling,
            overspeed_stop_mps=self.overspeed_stop_mps,
        )
        return ceiling

    def step(self, state, measured_steering, *, now_s=None, speed_limit_mps=None, stop_requested=False):
        if self._presteer_fault is not None:
            self.status = "presteer_timeout"
            self.last_debug = dict(self._presteer_fault)
            raise RuntimeError(self._presteer_fault["reason"])
        # Failed calculations must never expose the previous solve's debug as
        # if it described the failed cycle.
        self.last_debug = {}
        state = np.asarray(state, dtype=float)
        c = self.config
        if (
            state.shape != (5,)
            or not np.isfinite(np.r_[state, measured_steering]).all()
        ):
            raise ValueError("Invalid measured state or steering")
        if abs(wrap(state[2] - state[3])) > self.backend.max_articulation_rad:
            raise ValueError("Measured articulation exceeds physical limit")
        if abs(measured_steering) > c.max_steering + 1e-6:
            raise ValueError("Measured steering exceeds robot limit")
        previous_time = self._time
        self._time = self._time + c.dt if now_s is None else float(now_s)
        if speed_limit_mps is not None and (not np.isfinite(speed_limit_mps) or speed_limit_mps < 0):
            raise ValueError('invalid pedestrian speed limit')
        ceiling = self._speed_ceiling(state[4])
        if ceiling == 0 or stop_requested or speed_limit_mps == 0:
            if ceiling == 0:
                self._stopped_since = None
            elif self._stopped_since is not None:
                self._stopped_since += self._time-previous_time
            if self._presteer_started_s is not None:
                self._presteer_started_s += self._time-previous_time
            self.prediction = None
            self.backend.reset()
            self.status = 'overspeed_stop' if ceiling == 0 else 'pedestrian_hold'
            self.previous = np.array([measured_steering, 0.0], dtype=float)
            return 0.0, float(measured_steering)
        if self.previous is None:
            self.previous = np.array([measured_steering, state[4]], dtype=float)
        if self.finished or not self.segments:
            self.status = "complete" if self.finished else "waiting_reference"
            self.previous = np.array([measured_steering, 0.0])
            return 0.0, float(measured_steering)
        segment = self.segments[self.index]
        point = self.backend.tracking_point(state)
        measured_distance = (
            0.0
            if self.previous_point is None
            else float(np.linalg.norm(point - self.previous_point))
        )
        projected = segment.project(point, self.station)
        self.station = (
            projected
            if self.station is None
            else min(projected, self.station + 2 * measured_distance)
        )
        self.previous_point = point.copy()
        remaining = segment.station[-1] - self.station
        end_error = float(np.linalg.norm(point - segment.positions[-1]))
        # A slow approach coasts only a few mm. With a small lateral offset,
        # stopping at 5 cm along the path can leave the axle outside the 5 cm
        # position tolerance. Allow up to 2 cm more travel at approach speed
        # only while moving toward a reachable endpoint. Never restart a stop.
        closing = (
            max(0.02, self.stop_distance - 0.02) < remaining <= self.stop_distance
            and self.stop_distance < end_error <= np.hypot(remaining, self.stop_distance)
            and self.stopped_speed < state[4] * segment.direction <= 0.06
            and self.status == "tracking"
        )
        if remaining <= self.stop_distance and not closing:
            stop_delta = float(self.previous[0])
            self.status = "stopping_at_endpoint"
            self.previous[1] = 0.0
            if abs(state[4]) <= self.stopped_speed:
                if end_error > self.stop_distance:
                    self.status = "endpoint_deviation"
                elif self._stopped_since is None:
                    self._stopped_since = self._time
                elif self._time - self._stopped_since >= self.stop_hold_s:
                    self.index += 1
                    self.finished = self.index == len(self.segments)
                    self.reset()
                    # The cusp resets progress and optimizer history, not the
                    # last published steering command. Measured wheel lag must
                    # not reset command-rate continuity at the gear change.
                    self.previous = np.array([stop_delta, 0.0])
                    self.status = "complete" if self.finished else "segment_stop"
            else:
                self._stopped_since = None
            return 0.0, stop_delta
        if state[4] * segment.direction < -self.stopped_speed:
            self.status = "waiting_stop"
            self.previous[1] = 0.0
            return 0.0, float(self.previous[0])
        if self.reference_station is None:
            self.reference_station = self.station
        ref_station = (
            self.reference_station
            if self.backend.name == "thesis_lqr"
            else self.station
        )
        row = segment.sample(ref_station)
        # The virtual LQR pose clock can reach its endpoint before measured
        # progress. Keep the common measured-progress motion target until the
        # measured stop gate above latches; endpoint reference speed must not
        # strand the real vehicle short of that gate.
        row[6] = segment.direction * min(
            ceiling, abs(moving_speed(segment, self.station, self.backend, self.stop_distance))
        )
        if speed_limit_mps is not None:
            row[6] = float(np.clip(row[6], -speed_limit_mps, speed_limit_mps))
        if abs(row[6]) < 1e-12:
            # A virtual cursor at the end cannot create a moving zero-speed gain.
            self.status = "reference_end_waiting_stop"
            self.previous[1] = 0.0
            return 0.0, float(self.previous[0])
        kwargs = {}
        # The MPC must optimize the speed the follower can publish. A sudden
        # reduction in the path ceiling still permits the existing bounded
        # deceleration from the previous command; pedestrian caps retain their
        # independent immediate clamp in both the optimizer and publisher.
        solver_speed_limit = abs(row[6])
        if self.backend.name != "thesis_lqr":
            solver_speed_limit = max(
                solver_speed_limit,
                abs(self.previous[1]) - c.max_acceleration * c.dt,
            )
        if self.backend.name == "thesis_baseline_mpc":
            kwargs["path"] = path_reference(segment)
        elif self.backend.name == "thesis_new_mpc":
            kwargs["preview"] = stage_reference(
                segment, self.station, self.backend, self.previous,
                min(solver_speed_limit, speed_limit_mps)
                if speed_limit_mps is not None else solver_speed_limit,
                stop_distance=self.stop_distance,
            )
        self.last_debug.update({
            "station_m": self.station,
            "reference_station_m": self.reference_station,
            "segment": self.index,
            "direction": segment.direction,
            "measured_state": state.copy(),
            "measured_steering": float(measured_steering),
            "previous_command": self.previous.copy(),
            "reference_row": row.copy(),
            "speed_limit_mps": speed_limit_mps,
            **kwargs,
        })
        result = self.backend.evaluate(
            state, row, self.previous, speed_limit=solver_speed_limit,
            pedestrian_speed_limit=speed_limit_mps, **kwargs
        )
        if not np.isfinite([result.delta, result.speed]).all():
            raise ValueError("Nonfinite numerical controller command")
        if result.speed * segment.direction < -1e-5:
            raise ValueError("Shared core commanded motion against the active gear")
        target_speed = segment.direction * np.clip(
            result.speed * segment.direction, 0.0, abs(row[6])
        )
        target_delta = float(np.clip(result.delta, -c.max_steering, c.max_steering))
        step = min(c.max_steering_rate, float(np.deg2rad(20))) * c.dt
        delta = float(
            np.clip(target_delta, self.previous[0] - step, self.previous[0] + step)
        )
        self.last_debug.update({
            "raw_delta": result.raw_delta,
            "raw_speed": result.raw_speed,
            "shared_core": result.debug,
        })
        if self._presteer:
            self.status = "presteer"
            if (
                abs(state[4]) > self.stopped_speed
                or abs(measured_steering - target_delta) > self.presteer_tolerance
            ):
                if self._presteer_started_s is None:
                    self._presteer_started_s = self._time
                elapsed = self._time - self._presteer_started_s
                self.last_debug.update(
                    presteer_elapsed_s=elapsed,
                    presteer_target_rad=target_delta,
                    presteer_error_rad=target_delta - measured_steering,
                )
                if elapsed >= self.presteer_timeout_s:
                    reason = (
                        "presteer timeout: steering target not reached or vehicle not stopped; "
                        f"target={target_delta:.4f} rad, measured={measured_steering:.4f} rad, "
                        f"speed={state[4]:.4f} m/s; restart controller after checking steering"
                    )
                    self._presteer_fault = {**self.last_debug, "reason": reason}
                    self.status = "presteer_timeout"
                    raise RuntimeError(reason)
                self.previous = np.array([delta, 0.0])
                return 0.0, delta
            self._presteer = False
            self._presteer_started_s = None
        speed = float(
            np.clip(
                target_speed,
                self.previous[1] - c.max_acceleration * c.dt,
                self.previous[1] + c.max_acceleration * c.dt,
            )
        )
        speed = segment.direction * min(c.max_speed, max(0.0, speed * segment.direction))
        if speed_limit_mps is not None:
            speed = float(np.clip(speed, -speed_limit_mps, speed_limit_mps))
        self.previous = np.array([delta, speed])
        # Independent virtual clock retains longitudinal feedback. Advancement
        # also needs measured motion; a stationary vehicle cannot consume a path.
        if self.backend.name == "thesis_lqr":
            from .core.lqr import advance_reference_station

            self.reference_station = advance_reference_station(
                self.reference_station,
                segment.station[-1],
                self.backend.last_lqr_reference,
                self.backend.controller.geometry,
                c.dt,
                measured_distance,
            )
        else:
            self.reference_station = min(
                segment.station[-1],
                self.reference_station
                + min(
                    self.backend.station_speed(row, row[6]) * c.dt,
                    2 * measured_distance,
                ),
            )
        self.status = "tracking"
        return speed, delta
