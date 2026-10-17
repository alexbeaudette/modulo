"""Repository result and replay adapter for the native backend."""
from __future__ import annotations
import math
import time
from dataclasses import dataclass, replace
from types import SimpleNamespace
from planner_core.common import PlannerGeometry, PlannerState, propagate_steering, wrap_to_pi
from planner_core.full_mission_repair.types import MissionConflict, MissionTrajectory, MissionValidationResult
from .capabilities import CPP_HYBRID_ASTAR_V1_CAPABILITIES, PlannerCapabilityProfile
from .config import CppHybridAStarV1Config
from .native import NativePlan, NativePlanner

@dataclass(frozen=True)
class CppSearchEvidence:
    states: tuple[PlannerState, ...]
    steering_profile: tuple[float, ...]
    travel_increments: tuple[float, ...]
    directions: tuple[int, ...]
    counters: dict[str, int]
    runtime_seconds: float
    failure_reason: str
    retained_branch_label: str

@dataclass(frozen=True)
class CppHybridAStarV1PlanResult:
    search: CppSearchEvidence
    trajectory: MissionTrajectory | None
    validation: MissionValidationResult | None
    terminal: object | None
    success: bool
    failure_reason: str
    runtime_seconds: float
    first_attempt_success: bool = False
    success_after_restart: bool = False
    selected_retained_branch: str = ""
    capabilities: PlannerCapabilityProfile = CPP_HYBRID_ASTAR_V1_CAPABILITIES

def _disagreement(a, b):
    return max(math.hypot(a.x1-b.x1, a.y1-b.y1), abs(wrap_to_pi(a.psi1-b.psi1)), abs(wrap_to_pi(a.psi2-b.psi2)))

class CppHybridAStarV1MissionPlanner:
    """Call native search and publish only an independently replayed mission."""
    def __init__(self, geometry, collision_checker, *, configuration=None, library_path=None):
        if not isinstance(geometry, PlannerGeometry):
            raise TypeError("geometry must be PlannerGeometry")
        self.geometry = geometry
        self.collision_checker = collision_checker
        self.configuration = configuration or CppHybridAStarV1Config()
        if not isinstance(self.configuration, CppHybridAStarV1Config):
            raise TypeError("configuration must be CppHybridAStarV1Config")
        checker_config = collision_checker.config
        if not math.isclose(
            checker_config.max_abs_gamma,
            self.configuration.maximum_articulation_rad,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("collision checker articulation limit differs from backend configuration")
        if not math.isclose(
            checker_config.body_sample_resolution,
            self.configuration.collision.body_sample_resolution_m,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("collision checker sample resolution differs from backend configuration")
        if checker_config.obstacle_threshold != self.configuration.collision.obstacle_threshold:
            raise ValueError("collision checker obstacle threshold differs from backend configuration")
        self.native = NativePlanner(library_path)

    def plan(self, start, goal, *, initial_steering=0.0, initial_distance_since_switch=None, profiling_enabled=False, cancel_requested=None, progress_callback=None):
        del initial_distance_since_switch, profiling_enabled
        if not math.isfinite(initial_steering) or abs(initial_steering) > self.configuration.maximum_steering_rad + 1e-12:
            raise ValueError("initial steering exceeds configured steering limit")
        begun = time.perf_counter()
        if cancel_requested is not None and cancel_requested():
            return self._failure("cancelled_before_native_call", 0.0)
        request = SimpleNamespace(start=start, geometry=self.geometry, collision_checker=self.collision_checker)
        native = self.native.plan(request, goal, self.configuration, float(initial_steering))
        first_attempt_success = native.success
        native = self._maybe_restart(native, start, goal, float(initial_steering))
        states = tuple(PlannerState(x, y, yaw, trailer_yaw, reverse) for x, y, yaw, trailer_yaw, reverse in native.states)
        signed = tuple(row[0] for row in native.controls)
        steering = tuple(row[1] for row in native.controls)
        travel = tuple(abs(value) for value in signed)
        directions = tuple(-1 if value < 0.0 else 1 for value in signed)
        evidence = CppSearchEvidence(states, steering, travel, directions, native.counters, native.elapsed_seconds, "" if native.success else native.message, native.retained_branch_label)
        if progress_callback is not None:
            progress_callback(native.counters.get("processed_expansions", 0), self.configuration.budgets.maximum_expansions)
        if not native.success:
            return CppHybridAStarV1PlanResult(evidence, None, None, None, False, native.message or "native_search_failed", time.perf_counter()-begun)
        if not native.final_replay_valid:
            return CppHybridAStarV1PlanResult(evidence, None, None, None, False, "native_final_replay_failed", time.perf_counter()-begun)
        if native.steering_rate_evaluated or native.minimum_switch_distance_evaluated:
            return CppHybridAStarV1PlanResult(evidence, None, None, None, False, "native_capability_profile_mismatch", time.perf_counter()-begun)
        validation = self._replay(start, states, steering, signed)
        if not validation.valid:
            reason = validation.conflict.reason if validation.conflict else "independent_replay_failed"
            return CppHybridAStarV1PlanResult(evidence, None, validation, None, False, reason, time.perf_counter()-begun)
        terminal_steering = steering[-1] if steering else float(initial_steering)
        arrival = directions[-1] if directions else (-1 if start.reverse else 1)
        terminal = goal.evaluate(validation.states[-1], steering=terminal_steering, arrival_direction=arrival, stopped=True, collision_checker=self.collision_checker)
        if not terminal.parking_region_reached:
            return CppHybridAStarV1PlanResult(evidence, None, validation, terminal, False, "parking_region_terminal_contract_failed", time.perf_counter()-begun)
        trajectory = MissionTrajectory(validation.states, steering, travel, directions, float(initial_steering))
        return CppHybridAStarV1PlanResult(
            evidence, trajectory, validation, terminal, True, "",
            time.perf_counter()-begun,
            first_attempt_success=first_attempt_success,
            success_after_restart=bool(not first_attempt_success and self.configuration.restart.enabled),
            selected_retained_branch=(native.retained_branch_label if not first_attempt_success else ""),
        )

    def _maybe_restart(self, first, original_start, goal, initial_steering):
        if first.success or not self.configuration.restart.enabled:
            return first
        if not first.retained_branch_label or not first.controls or len(first.states) != len(first.controls) + 1:
            return first
        prefix_states = tuple(PlannerState(x, y, yaw, trailer_yaw, reverse) for x, y, yaw, trailer_yaw, reverse in first.states)
        prefix_signed = tuple(row[0] for row in first.controls)
        prefix_steering = tuple(row[1] for row in first.controls)
        prefix_validation = self._replay(original_start, prefix_states, prefix_steering, prefix_signed)
        if not prefix_validation.valid or prefix_validation.total_travel <= 1.0e-9:
            return first
        restart_start = prefix_validation.states[-1]
        restart_steering = prefix_steering[-1] if prefix_steering else initial_steering
        used_expansions = first.counters.get("processed_expansions", 0)
        remaining_expansions = self.configuration.budgets.maximum_expansions - used_expansions
        remaining_seconds = self.configuration.budgets.wall_time_seconds - first.elapsed_seconds
        if remaining_expansions <= 0 or remaining_seconds <= 0.0:
            return first
        second_config = replace(
            self.configuration,
            budgets=replace(
                self.configuration.budgets,
                maximum_expansions=remaining_expansions,
                wall_time_seconds=remaining_seconds,
            ),
        )
        request = SimpleNamespace(start=restart_start, geometry=self.geometry, collision_checker=self.collision_checker)
        second = self.native.plan(request, goal, second_config, restart_steering)
        counters = {name: first.counters.get(name, 0) + second.counters.get(name, 0) for name in set(first.counters) | set(second.counters)}
        combined_states = first.states + second.states[1:] if second.states else first.states
        combined_controls = first.controls + second.controls
        return NativePlan(second.success, second.message, combined_states, combined_controls, first.elapsed_seconds + second.elapsed_seconds, counters, second.final_replay_valid, second.steering_rate_evaluated, second.minimum_switch_distance_evaluated, first.retained_branch_label)

    def _replay(self, start, expected, steering, signed):
        if len(expected) != len(steering)+1 or len(signed) != len(steering):
            return self._invalid(start, "control_state_alignment_failed")
        if _disagreement(start, expected[0]) > 1e-8:
            return self._invalid(start, "native_start_state_disagreement")
        current, states, total = start, [start], 0.0
        max_steer, max_gamma = abs(steering[0]) if steering else 0.0, abs(start.gamma)
        clearance = self.collision_checker.state_occupancy_clearance(start, self.geometry)
        switches, previous_direction, max_mismatch = 0, (-1 if start.reverse else 1), 0.0
        for index, (target, distance) in enumerate(zip(steering, signed)):
            direction = -1 if distance < 0 else 1
            if not math.isfinite(distance) or abs(distance) <= 1e-12:
                return self._invalid(current, "invalid_signed_control_distance", index, total, target, states)
            switches += int(direction != previous_direction)
            if not math.isfinite(target) or abs(target) > self.configuration.maximum_steering_rad+1e-9:
                return self._invalid(current, "steering_limit_exceeded", index, total, target, states)
            count = max(1, math.ceil(abs(distance)/self.configuration.propagation.resolution_m))
            for _ in range(count):
                step = distance/count
                current = propagate_steering(current, target, step, self.geometry)
                total += abs(step)
                max_gamma = max(max_gamma, abs(current.gamma))
                if max_gamma > self.configuration.maximum_articulation_rad+1e-9:
                    return self._invalid(current, "articulation_limit_exceeded", index, total, target, states)
                reason = self.collision_checker.state_map_collision_reason(current, self.geometry)
                if reason:
                    return self._invalid(current, reason, index, total, target, states)
                current_clearance = self.collision_checker.state_occupancy_clearance(current, self.geometry)
                if current_clearance is not None:
                    clearance = current_clearance if clearance is None else min(clearance, current_clearance)
            mismatch = _disagreement(current, expected[index+1])
            max_mismatch = max(max_mismatch, mismatch)
            if mismatch > 1e-6 or current.reverse != expected[index+1].reverse:
                return self._invalid(current, "native_endpoint_replay_disagreement", index, total, target, states, mismatch)
            states.append(current)
            max_steer = max(max_steer, abs(target))
            previous_direction = direction
        return MissionValidationResult(True, tuple(states), None, total, max_steer, max_gamma, clearance, max_mismatch, switches)

    def _invalid(self, state, reason, index=-1, station=0.0, steering=None, states=None, disagreement=0.0):
        conflict = MissionConflict(index, station, reason, "cpp_backend_replay", state, steering)
        return MissionValidationResult(False, tuple(states or (state,)), conflict, station, abs(steering or 0.0), abs(state.gamma), None, disagreement, 0)

    def _failure(self, reason, runtime):
        evidence = CppSearchEvidence((), (), (), (), {}, runtime, reason, "")
        return CppHybridAStarV1PlanResult(evidence, None, None, None, False, reason, runtime)

__all__ = ["CppHybridAStarV1MissionPlanner", "CppHybridAStarV1PlanResult", "CppSearchEvidence"]
