"""ROS-free bounded reference execution shared by the two LQR packages."""

import numpy as np
from agilex_safety.speed_profile import OverspeedGuard, approach_speed

from .reference import split_path


class PathFollower:
    def __init__(
        self, backend, stop_distance=0.05, stopped_speed=0.03, presteer_tolerance=0.02
    ):
        self.backend, self.config = backend, backend.config
        self.stop_distance, self.stopped_speed = stop_distance, stopped_speed
        self.presteer_tolerance = presteer_tolerance
        if (
            not np.isfinite([stop_distance, stopped_speed, presteer_tolerance]).all()
            or min(stop_distance, stopped_speed, presteer_tolerance) <= 0
        ):
            raise ValueError("execution tolerances must be finite and positive")
        self.path, self.segments, self.index, self.finished = None, [], 0, False
        self.overspeed = OverspeedGuard(self.config.max_speed, stopped_speed, self.config.dt)
        self.prediction = None  # no optimizer rollout is represented as a prediction
        self.reset()

    def reset(self):
        self.station, self.reference_station = None, None
        self.previous = None
        self._presteer = True
        self.status = "ready" if self.segments else "waiting_reference"

    def set_path(self, rows):
        rows = np.asarray(rows, dtype=float)
        if self.path is not None and np.array_equal(rows, self.path):
            return
        self.path, self.segments, self.index, self.finished = None, [], 0, False
        self.reset()
        self.segments = split_path(rows, self.backend)
        self.path = rows.copy()

    def _steering(self, target, measured):
        c = self.config
        return float(
            np.clip(
                np.clip(
                    target,
                    measured - c.max_steering_rate * c.dt,
                    measured + c.max_steering_rate * c.dt,
                ),
                -c.max_steering,
                c.max_steering,
            )
        )

    def step(self, state, measured_steering, *, now_s=None, speed_limit_mps=None, stop_requested=False):
        state = np.asarray(state, dtype=float)
        c = self.config
        if (
            state.shape != (5,)
            or not np.isfinite(state).all()
            or not np.isfinite(measured_steering)
        ):
            raise ValueError("invalid measured state or steering")
        if abs(measured_steering) > c.max_steering + 1e-6:
            raise ValueError("measured steering exceeds limits")
        if speed_limit_mps is not None and (not np.isfinite(speed_limit_mps) or speed_limit_mps < 0):
            raise ValueError('invalid pedestrian speed limit')
        previous_speed = self.previous[1] if self.previous is not None else 0.0
        speed_target = self.overspeed.ceiling(state[4], previous_speed, now_s)
        if self.overspeed.holding or stop_requested or speed_limit_mps == 0:
            if self.overspeed.holding:
                self.reference_station = None
                self._presteer = True
            self.status = 'overspeed_stop' if self.overspeed.holding else 'pedestrian_hold'
            self.previous = np.array([measured_steering, 0.0])
            return 0.0, float(measured_steering)
        if self.finished or not self.segments:
            self.status = "complete" if self.finished else "waiting_reference"
            return 0.0, float(measured_steering)
        segment = self.segments[self.index]
        position = self.backend.tracking_point(state)
        self.station = segment.project(position, self.station)
        remaining = segment.station[-1] - self.station
        near_end = (
            remaining <= self.stop_distance
            and np.linalg.norm(position - segment.positions[-1]) <= self.stop_distance
        )
        if near_end:
            self.status = "stopping_at_endpoint"
            self.previous = np.array([measured_steering, 0.0])
            if abs(state[4]) <= self.stopped_speed:
                self.index += 1
                self.finished = self.index == len(self.segments)
                self.reset()
                self.status = "complete" if self.finished else "segment_stop"
            return 0.0, float(measured_steering)
        if remaining <= 1e-9:
            # Progress reaching the endpoint is not proof of pose convergence.
            # Further motion in the fixed gear cannot recover an overshoot.
            self.status = "endpoint_deviation"
            return 0.0, float(measured_steering)
        if state[4] * segment.direction < -self.stopped_speed:
            self.reset()
            self.status = "waiting_stop"
            return 0.0, float(measured_steering)
        if self.reference_station is None:
            self.reference_station = self.station
        row = segment.sample(self.reference_station)
        if self._presteer:
            self.status = "presteer"
            if abs(state[4]) > self.stopped_speed:
                return 0.0, float(measured_steering)
            # Include feedback at the initial pose, not just nominal feedforward.
            _, target, _ = self.backend.feedback(
                state, row, segment.direction * max(segment.speeds[0], c.gain_floor)
            )
            target = float(np.clip(target, -c.max_steering, c.max_steering))
            if abs(measured_steering - target) > self.presteer_tolerance:
                return 0.0, self._steering(target, measured_steering)
            self._presteer = False
        # A virtual reference may reach the endpoint before the vehicle. Use
        # actual progress for the terminal speed cap so that a trailing vehicle
        # can still close its longitudinal error rather than freezing short.
        speed_station = min(self.reference_station, self.station)
        speed_cap = float(np.interp(speed_station, segment.station, segment.speeds))
        if len(segment.rows) == 2:
            speed_cap = segment.speeds[0]
        station_speed = getattr(self.backend, "station_speed", lambda row, v: abs(v))
        distance_factor = max(float(station_speed(row, segment.direction)), 1e-6)
        speed_cap = min(
            speed_cap, speed_target,
            approach_speed(remaining / distance_factor, self.stop_distance / distance_factor,
                           c.max_acceleration, c.dt)
        )
        if speed_limit_mps is not None:
            speed_cap = min(speed_cap, speed_limit_mps)
        nominal = segment.direction * speed_cap
        self.status = "tracking"
        raw_speed, steering, cost = self.backend.feedback(state, row, nominal)
        ceiling = speed_cap / (1 + max(float(cost), 0.0))
        speed = segment.direction * np.clip(raw_speed * segment.direction, 0.0, ceiling)
        # Ramp the published setpoint. Using lagging feedback as the origin
        # every cycle makes the ramp depend on the actuator response time.
        speed = float(
            np.clip(
                speed,
                previous_speed - c.max_acceleration * c.dt,
                previous_speed + c.max_acceleration * c.dt,
            )
        )
        speed = segment.direction * max(0.0, speed * segment.direction)
        speed = float(np.clip(speed, -c.max_speed, c.max_speed))
        if speed_limit_mps is not None:
            speed = float(np.clip(speed, -speed_limit_mps, speed_limit_mps))
        # Advance an independent virtual reference; projection alone erases es.
        lag = max(0.0, self.reference_station - self.station)
        advance = (
            station_speed(row, segment.direction * ceiling) / (1 + lag * lag) * c.dt
        )
        self.reference_station = min(
            segment.station[-1], self.reference_station + advance
        )
        steer = self._steering(steering, measured_steering)
        self.previous = np.array([steer, speed])
        return speed, steer
