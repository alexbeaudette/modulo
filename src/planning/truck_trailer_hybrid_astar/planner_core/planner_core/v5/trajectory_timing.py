"""Acceleration-aware reference timing for a fixed geometric mission.

Timing never changes the geometry; it assigns speeds to the validated
intervals (a reference law, not kinodynamic search). Speed caps per interval:

- gear limit (forward / reverse maximum speed);
- steering rate: the interval's steering change must take at least
  ``|d delta| / rate`` seconds, so ``v <= rate * ds / |d delta|``;
- lateral acceleration ``v^2 * f <= a_lat`` (optional), where ``f`` is the
  larger of the truck curvature ``tan(delta) / L1`` and the trailer's
  ``(cos g - L1c k sin g)(sin g + L1c k cos g) / L2`` (trailer speed ratio
  times trailer yaw rate per truck metre, articulation ``g``), as in the
  imported ``lane_steering.time_ramps``: a bent trailer still turns while the
  truck drives straight.

Speed is zero at the start, at the end, at every gear change and at every
stationary (steer-in-place) interval. A forward pass limited by acceleration
and a backward pass limited by braking give the profile; within an interval
the acceleration is constant. Ordinary moving steering changes only slow the
vehicle down; they never force a stop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from planner_core.full_mission_repair.types import MissionTrajectory


@dataclass(frozen=True)
class TimedReference:
    """Per-sample (N+1) and per-interval (N) reference quantities.

    ``velocity`` is signed (negative in reverse). ``acceleration`` is the
    constant signed acceleration over each interval (d signed-velocity / dt).
    ``steering_rate`` is the steering change rate over each interval.
    """

    time: tuple[float, ...]
    station: tuple[float, ...]
    velocity: tuple[float, ...]
    steering: tuple[float, ...]
    direction: tuple[int, ...]
    interval_duration: tuple[float, ...]
    acceleration: tuple[float, ...]
    steering_rate: tuple[float, ...]
    interval_labels: tuple[str, ...]
    stop_samples: tuple[int, ...]

    @property
    def duration(self) -> float:
        return self.time[-1] if self.time else 0.0

    def summary(self) -> dict:
        return {
            "duration_s": self.duration,
            "maximum_speed_mps": max((abs(value) for value in self.velocity), default=0.0),
            "maximum_acceleration_mps2": max((value for value in self._speed_change(True)), default=0.0),
            "maximum_deceleration_mps2": max((value for value in self._speed_change(False)), default=0.0),
            "maximum_abs_steering_rate_degps": math.degrees(max((abs(v) for v in self.steering_rate), default=0.0)),
            "stops": len(self.stop_samples),
        }

    def _speed_change(self, speeding_up: bool):
        for index, duration in enumerate(self.interval_duration):
            if duration <= 0.0:
                continue
            change = (abs(self.velocity[index + 1]) - abs(self.velocity[index])) / duration
            if speeding_up and change > 0.0:
                yield change
            if not speeding_up and change < 0.0:
                yield -change

    def rows(self):
        """CSV-friendly per-sample rows (interval values attach to the end sample)."""

        for index in range(len(self.time)):
            yield {
                "time_s": self.time[index],
                "station_m": self.station[index],
                "velocity_mps": self.velocity[index],
                "acceleration_mps2": self.acceleration[index - 1] if index else 0.0,
                "steering_rad": self.steering[index],
                "steering_rate_radps": self.steering_rate[index - 1] if index else 0.0,
                "direction": self.direction[index],
                "stage": self.interval_labels[index - 1] if index else (self.interval_labels[0] if self.interval_labels else ""),
            }


def _lateral_factor(state, steering: float, geometry) -> float:
    """Lateral acceleration per squared truck speed, truck or trailer axle."""

    curvature = math.tan(steering) / geometry.truck_wheelbase
    gamma = state.gamma
    hitch = geometry.hitch_offset
    speed_ratio = math.cos(gamma) - hitch * curvature * math.sin(gamma)
    yaw_rate = (math.sin(gamma) + hitch * curvature * math.cos(gamma)) / geometry.trailer_wheelbase
    return max(abs(curvature), abs(speed_ratio * yaw_rate))


def time_parameterize(trajectory: MissionTrajectory, geometry, timing, *, start_direction: int,
                      interval_labels=None) -> TimedReference:
    count = len(trajectory.steering)
    labels = tuple(interval_labels) if interval_labels is not None else ("",) * count
    increments = trajectory.travel_increments
    directions = trajectory.directions
    steering = (trajectory.initial_steering, *trajectory.steering)
    stops = {0, count}
    previous_direction = int(start_direction)
    for index in range(count):
        if increments[index] == 0.0:
            stops.update((index, index + 1))
        if directions[index] != previous_direction:
            stops.add(index)
        previous_direction = directions[index]
    caps = []
    for index in range(count):
        distance = increments[index]
        gear_cap = timing.maximum_forward_speed_mps if directions[index] > 0 else timing.maximum_reverse_speed_mps
        cap = gear_cap
        change = abs(steering[index + 1] - steering[index])
        if distance > 0.0 and change > 1e-12:
            cap = min(cap, timing.maximum_steering_rate_radps * distance / change)
        if timing.maximum_lateral_acceleration_mps2 is not None and distance > 0.0:
            factor = max(
                _lateral_factor(trajectory.states[index], steering[index + 1], geometry),
                _lateral_factor(trajectory.states[index + 1], steering[index + 1], geometry),
                abs(math.tan(steering[index])) / geometry.truck_wheelbase,
            )
            if factor > 1e-9:
                cap = min(cap, math.sqrt(timing.maximum_lateral_acceleration_mps2 / factor))
        caps.append(cap)
    speed = [math.inf] * (count + 1)
    for index in range(count + 1):
        left = caps[index - 1] if index > 0 else math.inf
        right = caps[index] if index < count else math.inf
        speed[index] = 0.0 if index in stops else min(left, right)
    acceleration = timing.maximum_acceleration_mps2
    braking = timing.maximum_deceleration_mps2
    for index in range(count):
        reachable = math.sqrt(speed[index] ** 2 + 2.0 * acceleration * increments[index])
        speed[index + 1] = min(speed[index + 1], reachable)
    for index in range(count - 1, -1, -1):
        reachable = math.sqrt(speed[index + 1] ** 2 + 2.0 * braking * increments[index])
        speed[index] = min(speed[index], reachable)
    durations, accelerations, rates = [], [], []
    for index in range(count):
        distance = increments[index]
        change = steering[index + 1] - steering[index]
        if distance == 0.0:
            duration = trajectory.stationary_steering_durations[index]
            if duration <= 0.0:
                duration = abs(change) / timing.maximum_steering_rate_radps
            signed = 0.0
        else:
            total = speed[index] + speed[index + 1]
            if total <= 1e-12:
                # Rest-to-rest within one interval: accelerate then brake.
                duration = math.sqrt(2.0 * distance * (1.0 / acceleration + 1.0 / braking))
                signed = 0.0
            else:
                duration = 2.0 * distance / total
                signed = directions[index] * (speed[index + 1] ** 2 - speed[index] ** 2) / (2.0 * distance)
            duration = max(duration, abs(change) / timing.maximum_steering_rate_radps)
        durations.append(duration)
        accelerations.append(signed)
        rates.append(change / duration if duration > 0.0 else 0.0)
    times = [0.0]
    stations = [0.0]
    for index in range(count):
        times.append(times[-1] + durations[index])
        stations.append(stations[-1] + increments[index])
    sample_directions = [int(start_direction)] + [int(value) for value in directions]
    velocity = [sample_directions[index] * speed[index] for index in range(count + 1)]
    return TimedReference(
        tuple(times), tuple(stations), tuple(velocity), tuple(steering), tuple(sample_directions),
        tuple(durations), tuple(accelerations), tuple(rates), labels, tuple(sorted(stops)),
    )


def timing_violations(reference: TimedReference, timing, *, tolerance: float = 1.0e-6) -> tuple[str, ...]:
    """Independent audit of a timed reference against the timing limits."""

    violations = []
    if any(right < left for left, right in zip(reference.time, reference.time[1:])):
        violations.append("time_not_monotone")
    for index, value in enumerate(reference.velocity):
        limit = timing.maximum_forward_speed_mps if reference.direction[index] > 0 else timing.maximum_reverse_speed_mps
        if abs(value) > limit + tolerance:
            violations.append(f"speed_limit_exceeded@{index}")
            break
    for index in reference.stop_samples:
        if abs(reference.velocity[index]) > tolerance:
            violations.append(f"nonzero_speed_at_stop@{index}")
            break
    for index, duration in enumerate(reference.interval_duration):
        if duration <= 0.0:
            continue
        change = (abs(reference.velocity[index + 1]) - abs(reference.velocity[index])) / duration
        if change > timing.maximum_acceleration_mps2 + tolerance:
            violations.append(f"acceleration_limit_exceeded@{index}")
            break
        if -change > timing.maximum_deceleration_mps2 + tolerance:
            violations.append(f"deceleration_limit_exceeded@{index}")
            break
    for index, rate in enumerate(reference.steering_rate):
        if abs(rate) > timing.maximum_steering_rate_radps * (1.0 + 1e-9) + tolerance:
            violations.append(f"steering_rate_limit_exceeded@{index}")
            break
    previous = reference.direction[0]
    for index in range(1, len(reference.direction)):
        if reference.direction[index] != previous and abs(reference.velocity[index - 1]) > tolerance:
            violations.append(f"gear_change_without_stop@{index - 1}")
            break
        previous = reference.direction[index]
    return tuple(violations)


__all__ = ["TimedReference", "time_parameterize", "timing_violations"]
