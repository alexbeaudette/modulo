"""ROS-independent path follower around the supplied, unmodified truck MPC."""
from dataclasses import replace

import numpy as np
from agilex_safety.speed_profile import OverspeedGuard

from .controller import TruckMPC
from .reference import split_path, timed_reference


class PathFollower:
    def __init__(self, config, stop_distance=0.05, stopped_speed=0.03,
                 speed_time_constant=0.1, presteer_tolerance=0.02):
        self.presteer_tolerance = presteer_tolerance
        self._presteer = True
        self.config = config
        self.controller = TruckMPC(config)
        self.overspeed = OverspeedGuard(config.max_speed, stopped_speed, config.dt)
        self.previous_speed = 0.0
        self.stop_distance = stop_distance
        self.stopped_speed = stopped_speed
        if not np.isfinite(speed_time_constant) or speed_time_constant < 0:
            raise ValueError("speed time constant must be finite and nonnegative")
        self.speed_time_constant = speed_time_constant
        self.speed_response = (-np.expm1(-config.dt / speed_time_constant)
                               if speed_time_constant > 0 else 1.0)
        self.path = None
        self.segments = []
        self.index = 0
        self.station = None
        self.finished = False
        # Predicted [x, y, yaw, v] of the last MPC solve; None while not tracking.
        self.prediction = None

    def reset(self):
        """Reset solver/projection after lost inputs or a localization discontinuity."""
        self.controller.reset()
        self.previous_speed = 0.0
        self.station = None
        self._presteer = True

    def set_path(self, points):
        points = np.asarray(points, dtype=float)
        if self.path is not None and np.array_equal(points, self.path):
            return
        # Invalidate the old mission before validation, including invalid replacements.
        self.path = None
        self.segments = []
        self.finished = False
        self.index = 0
        self.reset()
        braking = min(-self.config.min_acceleration, self.config.max_acceleration)
        reference = points.copy()
        if points.ndim == 2 and points.shape[1] == 6:
            # Planner float roundoff can put a full-lock angle just above the
            # limit. Match the feedback tolerance, then bound presteer exactly.
            if np.any(np.abs(points[:, 4]) > self.config.max_steering + 1e-6):
                raise ValueError("reference steering exceeds configured limits")
            reference[:, 4] = np.clip(points[:, 4], -self.config.max_steering, self.config.max_steering)
        self.segments = split_path(reference, self.config.max_speed, braking)
        self.path = points.copy()

    def step(self, state, measured_steering, measured_acceleration=0.0, *,
             now_s=None, speed_limit_mps=None, stop_requested=False):
        state = np.asarray(state, dtype=float)
        if state.shape != (4,) or not np.isfinite(state).all():
            raise ValueError("invalid measured state")
        if not np.isfinite([measured_steering, measured_acceleration]).all():
            raise ValueError("invalid actuator feedback")
        if abs(measured_steering) > self.config.max_steering + 1e-6:
            raise ValueError("measured steering exceeds configured limits")
        self.prediction = None
        if speed_limit_mps is not None and (isinstance(speed_limit_mps, bool) or
                not np.isfinite(speed_limit_mps) or speed_limit_mps < 0):
            raise ValueError("speed limit must be finite and nonnegative")
        target_limit = self.overspeed.ceiling(state[3], self.previous_speed, now_s)
        self.previous_speed = 0.0  # all early returns command a stop
        if self.overspeed.holding:
            self._presteer = True
            self.controller.reset()
            return 0.0, measured_steering
        if stop_requested or speed_limit_mps == 0:
            # A safety hold does not advance projection, change gear, presteer,
            # or forget route progress. Actuator feedback remains authoritative.
            self.controller.reset()
            return 0.0, measured_steering
        if self.finished or not self.segments:
            return 0.0, measured_steering
        segment = self.segments[self.index]
        self.station = segment.project(state[:2], self.station)
        near_end = (segment.station[-1] - self.station <= self.stop_distance and
                    np.linalg.norm(state[:2] - segment.points[-1, :2]) <= self.stop_distance)
        if near_end:
            self.controller.reset()
            if abs(state[3]) <= self.stopped_speed:
                self._presteer = True
                self.index += 1
                self.station = None
                self.finished = self.index == len(self.segments)
            return 0.0, measured_steering
        if state[3] * segment.direction < -self.stopped_speed:
            self.reset()
            return 0.0, measured_steering
        if self._presteer and segment.start_steering is not None:
            target = segment.start_steering
            self.controller.reset()
            if abs(state[3]) > self.stopped_speed:
                return 0.0, measured_steering
            if abs(measured_steering - target) > self.presteer_tolerance:
                return 0.0, target
            self._presteer = False
        if speed_limit_mps is not None:
            target_limit = min(target_limit, speed_limit_mps)
        reference = timed_reference(segment, self.station, state[3], self.config, target_limit,
                                    self.stop_distance, self.speed_time_constant)
        previous = [np.clip(measured_steering, -self.config.max_steering, self.config.max_steering),
                    np.clip(measured_acceleration, self.config.min_acceleration, self.config.max_acceleration)]
        # A newly reduced cap must include the measured initial speed: reducing
        # that equality would make the QP infeasible before braking can occur.
        # Once below the cap, all optimized stages obey it. The reference rolls
        # toward the cap with the existing acceleration/deceleration limits.
        self.controller.config = replace(
            self.config,
            min_speed=min(state[3], max(self.config.min_speed, -target_limit)),
            max_speed=max(state[3], min(self.config.max_speed, target_limit)),
        )
        try:
            result = self.controller.step(state, reference, previous)
        finally:
            self.controller.config = self.config
        if not result.success:
            self.reset()
            raise RuntimeError(f"MPC solve failed: {result.status}")
        self.prediction = result.predicted_states
        # The chassis accepts speed, not an independent acceleration request.
        # Invert one step of the stack's first-order speed loop. Sending the
        # next predicted speed directly realizes only a fraction of the MPC's
        # acceleration, which otherwise causes endpoint overshoot.
        target = state[3] + (result.speed - state[3]) / self.speed_response
        speed = segment.direction * max(0.0, target * segment.direction)
        speed = float(np.clip(speed, self.config.min_speed, self.config.max_speed))
        speed = float(np.clip(speed, -target_limit, target_limit))
        self.previous_speed = speed
        return speed, result.steering
