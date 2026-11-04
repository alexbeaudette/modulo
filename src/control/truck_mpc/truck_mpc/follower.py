"""ROS-independent path follower around the supplied, unmodified truck MPC."""
import numpy as np

from .controller import TruckMPC
from .reference import split_path, timed_reference


class PathFollower:
    def __init__(self, config, stop_distance=0.05, stopped_speed=0.03,
                 speed_time_constant=0.1, presteer_tolerance=0.02):
        self.presteer_tolerance = presteer_tolerance
        self._presteer = True
        self.config = config
        self.controller = TruckMPC(config)
        self.stop_distance = stop_distance
        self.stopped_speed = stopped_speed
        if not np.isfinite(speed_time_constant) or speed_time_constant < 0:
            raise ValueError("speed time constant must be finite and nonnegative")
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
        if points.ndim == 2 and points.shape[1] == 6 and np.any(
                np.abs(points[:, 4]) > self.config.max_steering):
            raise ValueError("reference steering exceeds configured limits")
        self.segments = split_path(points, self.config.max_speed, braking, self.config.min_speed)
        self.path = points.copy()

    def step(self, state, measured_steering, measured_acceleration=0.0):
        state = np.asarray(state, dtype=float)
        if state.shape != (4,) or not np.isfinite(state).all():
            raise ValueError("invalid measured state")
        if not np.isfinite([measured_steering, measured_acceleration]).all():
            raise ValueError("invalid actuator feedback")
        if not self.config.min_speed <= state[3] <= self.config.max_speed:
            raise ValueError("measured speed exceeds configured limits")
        if abs(measured_steering) > self.config.max_steering + 1e-6:
            raise ValueError("measured steering exceeds configured limits")
        self.prediction = None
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
        reference = timed_reference(segment, self.station, state[3], self.config)
        previous = [np.clip(measured_steering, -self.config.max_steering, self.config.max_steering),
                    np.clip(measured_acceleration, self.config.min_acceleration, self.config.max_acceleration)]
        result = self.controller.step(state, reference, previous)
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
        return speed, result.steering
