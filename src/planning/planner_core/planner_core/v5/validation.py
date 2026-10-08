"""Authoritative final replay of the complete stitched V5 mission.

This is the only acceptance gate. It replays every control from the original
start with ``validate_control_mission`` (shared propagation, truck and trailer
footprints, articulation and steering limits, spatial steering rate, steering
in place, minimum switch distance) and compares each replayed state with the
stitched states, so any stage discontinuity shows up as a replay
disagreement. It then evaluates the parking contract at the replayed terminal
state, checks every stage boundary, audits the timed reference and applies the
optional minimum-clearance contract.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from planner_core.full_mission_repair.validation import validate_control_mission

from .trajectory_timing import timing_violations


@dataclass(frozen=True)
class FinalReplay:
    valid: bool
    reason: str
    validation: object
    terminal: object
    boundaries_continuous: bool
    timing_violations: tuple[str, ...]
    direction_switches: int
    minimum_clearance: float | None
    maximum_articulation: float
    maximum_steering: float
    replay_disagreement: float
    # Lane intervals replayed against the transit map (parking spaces
    # blocked); ``None`` when no restricted lane stage is present.
    transit_restriction_ok: bool | None = None
    # Whole mission replayed against the parking map (spaces beyond the
    # target neighbourhood blocked); ``None`` when not restricted.
    parking_restriction_ok: bool | None = None

    def to_dict(self) -> dict:
        terminal = self.terminal
        return {
            "valid": self.valid,
            "reason": self.reason,
            "replay_valid": bool(self.validation.valid) if self.validation is not None else False,
            "replay_conflict": None if self.validation is None or self.validation.conflict is None else {
                "interval_index": self.validation.conflict.interval_index,
                "mission_station_m": self.validation.conflict.mission_station,
                "reason": self.validation.conflict.reason,
                "category": self.validation.conflict.category,
            },
            "terminal_parking_region_reached": bool(terminal.parking_region_reached) if terminal else False,
            "terminal_rejection_reasons": list(terminal.rejection_reasons) if terminal else [],
            "boundaries_continuous": self.boundaries_continuous,
            "timing_violations": list(self.timing_violations),
            "direction_switches": self.direction_switches,
            "minimum_clearance_m": self.minimum_clearance,
            "maximum_articulation_deg": math.degrees(self.maximum_articulation),
            "maximum_steering_deg": math.degrees(self.maximum_steering),
            "replay_disagreement": self.replay_disagreement,
            "transit_restriction_ok": self.transit_restriction_ok,
            "parking_restriction_ok": self.parking_restriction_ok,
        }


def replay_control_segment(start, trajectory, geometry, checker, limits, *, initial_distance_since_switch=None,
                           compare_states=True):
    """Shared dense replay of one control sequence (used by every stage)."""

    return validate_control_mission(
        start, trajectory.steering, trajectory.travel_increments, trajectory.directions, geometry, checker,
        initial_steering=trajectory.initial_steering,
        stationary_steering_durations=trajectory.stationary_steering_durations,
        stationary_steering_rate=limits.stationary_steering_rate,
        maximum_steering=limits.maximum_steering,
        steering_limit_comparison_tolerance=limits.steering_limit_comparison_tolerance,
        maximum_steering_change_per_metre=limits.maximum_steering_change_per_metre,
        maximum_articulation=limits.maximum_articulation,
        minimum_direction_switch_distance=limits.minimum_direction_switch_distance,
        expected_states=trajectory.states if compare_states else None,
        replay_tolerance=limits.replay_tolerance,
        propagation_resolution=limits.dense_replay_resolution,
    ) if _history_ok(trajectory, start, initial_distance_since_switch, limits) else None


def _history_ok(trajectory, start, initial_distance, limits) -> bool:
    return switch_history_valid(trajectory, start, initial_distance, limits.minimum_direction_switch_distance)


def switch_history_valid(trajectory, start, initial_distance, minimum_distance) -> bool:
    """Audit the pre-mission travel history as well as every internal cusp."""

    distance_since_switch = minimum_distance if initial_distance is None else initial_distance
    previous = -1 if start.reverse else 1
    for distance, direction in zip(trajectory.travel_increments, trajectory.directions):
        if direction != previous:
            if distance_since_switch + 1e-12 < minimum_distance:
                return False
            distance_since_switch = 0.0
        distance_since_switch += distance
        previous = direction
    return True


def _lane_prefix(stitched, label: str):
    """Leading intervals carrying ``label`` as a standalone trajectory."""

    from planner_core.full_mission_repair.types import MissionTrajectory

    count = 0
    for value in stitched.interval_labels:
        if value != label:
            break
        count += 1
    if count == 0:
        return None
    trajectory = stitched.trajectory
    return MissionTrajectory(
        trajectory.states[: count + 1], trajectory.steering[:count], trajectory.travel_increments[:count],
        trajectory.directions[:count], trajectory.initial_steering, trajectory.stationary_steering_durations[:count],
    )


def _restricted_suffix(stitched, count: int, initial_distance_since_switch, limits):
    """(suffix with ``trajectory``/``interval_labels``, its start state, its switch history)."""

    from types import SimpleNamespace

    from planner_core.full_mission_repair.types import MissionTrajectory

    from .mission import distance_since_switch

    t = stitched.trajectory
    prefix = MissionTrajectory(t.states[: count + 1], t.steering[:count], t.travel_increments[:count],
                               t.directions[:count], t.initial_steering, t.stationary_steering_durations[:count])
    suffix = MissionTrajectory(t.states[count:], t.steering[count:], t.travel_increments[count:],
                               t.directions[count:], t.steering[count - 1], t.stationary_steering_durations[count:])
    distance = distance_since_switch(prefix, stitched.start_direction, initial_distance_since_switch,
                                     limits.minimum_direction_switch_distance)
    return SimpleNamespace(trajectory=suffix, interval_labels=stitched.interval_labels[count:]), t.states[count], distance


def final_mission_replay(start, stitched, goal, geometry, checker, limits, *, initial_distance_since_switch=None,
                         timed_reference=None, timing=None, minimum_clearance_contract: float = 0.0,
                         transit_checker=None, lane_label: str = "lane", parking_checker=None,
                         restricted_from_interval: int = 0) -> FinalReplay:
    """``parking_checker`` blocks spaces outside the target neighbourhood. It
    blocks a subset of the transit map, so replaying the whole mission against
    it checks exactly that no parking stage crossed an unrelated space.

    ``restricted_from_interval`` starts the transit and parking restriction
    replays at that interval (after a start-recovery prefix, which may
    use empty spaces). The whole mission is always replayed against ``checker``."""
    trajectory = stitched.trajectory
    if trajectory.states[0] != start:
        return FinalReplay(False, "mission_does_not_start_at_requested_start", None, None, False, (), 0, None,
                           0.0, 0.0, math.inf)
    validation = replay_control_segment(
        start, trajectory, geometry, checker, limits, initial_distance_since_switch=initial_distance_since_switch,
    )
    if validation is None:
        return FinalReplay(False, "minimum_switch_distance_not_met", None, None, stitched.continuous, (), 0,
                           None, 0.0, 0.0, math.inf)
    terminal = None
    reason = ""
    if not validation.valid:
        reason = validation.conflict.reason if validation.conflict else "dense_replay_failed"
    else:
        steering = trajectory.steering[-1] if trajectory.steering else trajectory.initial_steering
        arrival = trajectory.directions[-1] if trajectory.directions else (-1 if start.reverse else 1)
        terminal = goal.evaluate(validation.states[-1], steering=steering, arrival_direction=arrival,
                                 stopped=True, collision_checker=checker)
        if not terminal.parking_region_reached:
            reason = "parking_region_terminal_contract_failed:" + ",".join(terminal.rejection_reasons)
    if not reason and not stitched.continuous:
        reason = "stage_boundary_discontinuity"
    violations = ()
    if timed_reference is not None and timing is not None:
        violations = timing_violations(timed_reference, timing)
        if not reason and violations:
            reason = "timed_reference_violation:" + violations[0]
        if not reason and len(timed_reference.time) != len(trajectory.states):
            reason = "timed_reference_sample_mismatch"
    clearance = validation.minimum_clearance
    if not reason and minimum_clearance_contract > 0.0 and (clearance is None or clearance < minimum_clearance_contract):
        reason = "minimum_clearance_contract_failed"
    restricted, restricted_start, restricted_distance = stitched, start, initial_distance_since_switch
    if restricted_from_interval > 0:
        restricted, restricted_start, restricted_distance = _restricted_suffix(
            stitched, restricted_from_interval, initial_distance_since_switch, limits)
    transit_ok = None
    lane = _lane_prefix(restricted, lane_label) if transit_checker is not None else None
    if lane is not None:
        lane_replay = replay_control_segment(restricted_start, lane, geometry, transit_checker, limits,
                                             initial_distance_since_switch=restricted_distance)
        transit_ok = lane_replay is not None and lane_replay.valid
        if not reason and not transit_ok:
            reason = "lane_entered_restricted_space"
    parking_ok = None
    if parking_checker is not None:
        parking_replay = replay_control_segment(restricted_start, restricted.trajectory, geometry, parking_checker,
                                                limits, initial_distance_since_switch=restricted_distance)
        parking_ok = parking_replay is not None and parking_replay.valid
        if not reason and not parking_ok:
            reason = "parking_stage_entered_restricted_space"
    return FinalReplay(
        not reason, reason, validation, terminal, stitched.continuous, violations, validation.direction_switches,
        clearance, validation.maximum_articulation, validation.maximum_steering, validation.replay_disagreement,
        transit_ok, parking_ok,
    )


__all__ = ["FinalReplay", "final_mission_replay", "replay_control_segment", "switch_history_valid"]
