"""Conservative stop-and-steer reference generation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from planner_core.common import PlannerState

from .cascade import dense_applied_steering_profile, rk4_step


@dataclass(frozen=True)
class TimedReferencePoint:
    time_s: float
    state: PlannerState
    velocity_mps: float
    steering_rad: float


def _applied_motion_reference(
    start, controls, geometry, config, *, initial_steering
):
    """Time dense applied controls without stopping between like-direction steps."""

    intervals = dense_applied_steering_profile(
        controls,
        config.maximum_spatial_step_m,
        initial_steering=float(initial_steering),
    )
    rows = [TimedReferencePoint(0.0, start, 0.0, float(initial_steering))]
    current = start
    elapsed = 0.0
    previous_steering = float(initial_steering)
    begin = 0
    while begin < len(intervals):
        direction = -1 if intervals[begin][0] < 0.0 else 1
        end = begin + 1
        while end < len(intervals):
            next_direction = -1 if intervals[end][0] < 0.0 else 1
            if next_direction != direction:
                break
            end += 1

        block = intervals[begin:end]
        caps = []
        steering_before = previous_steering
        for distance, steering in block:
            change = abs(steering-steering_before)
            steering_cap = (
                math.inf
                if change <= 1.0e-14
                else config.steering_rate_radps*abs(distance)/change
            )
            caps.append(min(config.speed_cap_mps, steering_cap))
            steering_before = steering

        speeds = [0.0] * (len(block)+1)
        for index, ((distance, _), cap) in enumerate(zip(block, caps)):
            reachable = math.sqrt(
                speeds[index]**2
                + 2.0*config.acceleration_mps2*abs(distance)
            )
            speeds[index+1] = min(cap, reachable)
        speeds[-1] = 0.0
        for index in range(len(block)-1, -1, -1):
            distance = abs(block[index][0])
            reachable = math.sqrt(
                speeds[index+1]**2 + 2.0*config.acceleration_mps2*distance
            )
            speeds[index] = min(speeds[index], caps[index], reachable)

        for index, (distance, steering) in enumerate(block):
            length = abs(distance)
            denominator = speeds[index] + speeds[index+1]
            if denominator <= 1.0e-12:
                traversal_time = 2.0*math.sqrt(
                    length/config.acceleration_mps2
                )
            else:
                traversal_time = 2.0*length/denominator
            steering_time = (
                abs(steering-previous_steering)/config.steering_rate_radps
            )
            elapsed += max(traversal_time, steering_time)
            current = rk4_step(current, steering, distance, geometry)
            rows.append(TimedReferencePoint(
                elapsed,
                current,
                direction*speeds[index+1],
                steering,
            ))
            previous_steering = steering
        begin = end
    return tuple(rows)


def time_parameterize(
    start,
    controls,
    geometry,
    config,
    *,
    initial_steering=0.0,
    controls_are_applied=False,
):
    if controls_are_applied:
        return _applied_motion_reference(
            start,
            controls,
            geometry,
            config,
            initial_steering=initial_steering,
        )

    rows = [TimedReferencePoint(0.0, start, 0.0, float(initial_steering))]
    current, elapsed, previous_steering = start, 0.0, float(initial_steering)
    for distance, steering in controls:
        length = abs(distance)
        if length <= 1.0e-8:
            continue
        dwell = abs(steering-previous_steering) / config.steering_rate_radps
        if dwell > 0.0:
            elapsed += dwell
            rows.append(TimedReferencePoint(elapsed, current, 0.0, steering))
        count = max(2, math.ceil(length/config.maximum_spatial_step_m))
        step = distance/count
        previous_speed = 0.0
        for index in range(1, count+1):
            station = length * index/count
            ramp_distance = max(0.0, min(station, length-station))
            speed = min(
                config.speed_cap_mps,
                math.sqrt(2.0*config.acceleration_mps2*ramp_distance),
            )
            denominator = speed + previous_speed
            if denominator <= 1.0e-12:
                # Only possible for a degenerate two-point zero-length profile.
                denominator = math.sqrt(2.0*config.acceleration_mps2*abs(step))
            elapsed += 2.0*abs(step)/denominator
            current = rk4_step(current, steering, step, geometry)
            rows.append(
                TimedReferencePoint(
                    elapsed, current, (-speed if distance < 0.0 else speed), steering
                )
            )
            previous_speed = speed
        previous_steering = steering
    if rows:
        last = rows[-1]
        rows[-1] = TimedReferencePoint(last.time_s, last.state, 0.0, last.steering_rad)
    return tuple(rows)


__all__ = ["TimedReferencePoint", "time_parameterize"]
