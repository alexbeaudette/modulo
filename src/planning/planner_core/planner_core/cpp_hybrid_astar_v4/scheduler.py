"""Entry-pose gated manoeuvre scheduling for the native V3 candidate callback."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from planner_core.common import PlannerState, wrap_to_pi
from planner_core.cpp_hybrid_astar_v2.cascade import (
    ManeuverSeed,
    maneuver_seeds,
)
from planner_core.cpp_hybrid_astar_v2.local_connectors import (
    _FAMILY_IDS,
    _VARIANT_IDS,
)
from planner_core.cpp_hybrid_astar_v2.native import NativeCandidate, NativeSuffix

from .escape import escape_targets, latch_matches, plan_escapes, solve_latch
from .exit_library import ExitLibrary, GuidancePose, build_exit_library, guidance_poses
from .fast_solver import optimize_maneuver_fast, v4_maneuver_bounds
from .rs_seeds import rs_prefix_options
from .variants import V4_MANEUVER_VARIANTS


@dataclass(frozen=True)
class EntryPoseConnectorAttempt:
    """V3 attempt record extended with the entry-pose gate decision."""

    candidate_id: int
    processed_expansions: int
    gate_status: int
    gate_distance_m: float | None
    family: str
    variant_id: str
    initial_steering_rad: float
    initial_direction: int
    elapsed_seconds: float
    residual_evaluations: int
    timed_out: bool
    accepted_by_suffix_replay: bool
    seed_id: str | None
    seed_vector: tuple[float, ...] | None
    seed_diagnostics: tuple[dict, ...]
    candidate_state: tuple[float, float, float, float]
    exit_ids: tuple[int, ...]
    exit_offsets: tuple[tuple[float, float, float, float], ...]
    exit_polarity: int = 1


def _gate_offsets(state, array):
    """Candidate offsets (along, lateral, truck yaw, articulation) per exit."""
    dx = state.x1 - array[:, 0]
    dy = state.y1 - array[:, 1]
    cosine, sine = np.cos(array[:, 2]), np.sin(array[:, 2])
    along = cosine * dx + sine * dy
    lateral = -sine * dx + cosine * dy
    yaw = np.arctan2(np.sin(state.psi1 - array[:, 2]), np.cos(state.psi1 - array[:, 2]))
    gamma = state.gamma - array[:, 3]
    return along, lateral, yaw, gamma


class EntryPoseConnectorScheduler:
    """Attempt a manoeuvre only from states near one of its goal-side exits.

    Variants are tried in priority order (cheapest first). A variant qualifies
    when the candidate lies inside that variant's pose window relative to at
    least one valid exit endpoint; the best-ranked exits then seed the final
    reverse leg of the solver.
    """

    def __init__(self, goal, geometry, collision_checker, config, *, traversal_cost=None, native=None):
        self.goal = goal
        self.geometry = geometry
        self.collision_checker = collision_checker
        self.config = config
        self.gate = config.entry_gate
        self.library: ExitLibrary = build_exit_library(
            goal, geometry, collision_checker, config,
            polarities=(1, -1) if self.gate.flexible_goal else (1,),
        )
        self.guidance = (
            guidance_poses(
                self.library, geometry, collision_checker, self.gate,
                goal=goal, traversal_cost=traversal_cost,
            )
            if self.gate.guidance_enabled
            else ()
        )
        self.latches = ()
        self.escape_records = ()
        self.escape_seconds = 0.0
        if self.gate.escape_enabled and native is not None and self.guidance:
            begun = time.perf_counter()
            flexible = getattr(goal, "native_goal_direction", None) == 0
            first_motion = 0 if flexible else -int(goal.requested_arrival_direction)
            latches, records = plan_escapes(
                native, goal, geometry, collision_checker, config, self.library,
                escape_targets(self.guidance, self.library, self.gate),
                first_motion=first_motion, traversal_cost=traversal_cost,
            )
            self.latches, self.escape_records = tuple(latches), tuple(records)
            self.escape_seconds = time.perf_counter() - begun
            if self.latches:
                # Validated routes into the bay: guide the search onto them.
                self.guidance = self._latch_guidance(geometry, collision_checker)
        self._latch_attempts: dict[int, int] = {}
        self._spent_seconds = 0.0
        self._spent_multi_leg_seconds = 0.0
        self._regions: set[tuple] = set()
        self._exit_attempts: dict[tuple[str, int], int] = {}
        self._variant_attempts: dict[str, int] = {}
        self.attempts: list[EntryPoseConnectorAttempt] = []
        self.stats: dict[str, int] = {
            "v4_callbacks": 0,
            "v4_budget_exhausted": 0,
            "v4_no_variant_window": 0,
            "v4_duplicate_opportunity": 0,
            "v4_exit_attempts_exhausted": 0,
            "v4_variant_attempts_exhausted": 0,
            "v4_attempts": 0,
            "v4_attempts_accepted": 0,
        }
        for variant_id in self.gate.variant_priority:
            self.stats[f"v4_window_hits_{variant_id}"] = 0

    @property
    def spent_seconds(self) -> float:
        return self._spent_seconds

    def _variant_matches(self, variant_id, state):
        """Return exit indices inside the variant window, best-ranked first."""
        variant = V4_MANEUVER_VARIANTS[variant_id]
        count = variant.sections_per_leg[-1]
        array = self.library.arrays.get(count)
        if array is None or not len(array):
            return ()
        window = self.gate.gates[variant_id]
        unit = window.scale(self.geometry.trailer_wheelbase)
        along, lateral, yaw, relative_gamma = _gate_offsets(state, array)
        distance = np.hypot(along, lateral)
        has_prefix = len(variant.gear_order) > 1
        gamma = np.full_like(along, state.gamma) if has_prefix else relative_gamma
        mask = (
            (along >= unit * window.minimum_along)
            & (along <= unit * window.maximum_along)
            & (
                np.abs(lateral)
                <= unit * window.lateral + window.lateral_per_along * np.abs(along)
            )
            & (np.abs(yaw) <= window.truck_yaw_rad)
            & (np.abs(gamma) <= window.articulation_rad)
            & (distance <= unit * window.maximum_distance)
        )
        indices = np.flatnonzero(mask)
        if not len(indices):
            return ()
        score = (
            (lateral[indices] / self.gate.rank_position_scale_m) ** 2
            + (yaw[indices] / self.gate.rank_yaw_scale_rad) ** 2
            + (relative_gamma[indices] / self.gate.rank_yaw_scale_rad) ** 2
        )
        if not has_prefix:
            score = score + (along[indices] / self.gate.rank_position_scale_m) ** 2
        ordered = indices[np.argsort(score, kind="stable")]
        offsets = {
            int(index): (
                float(along[index]), float(lateral[index]),
                float(yaw[index]), float(relative_gamma[index]),
            )
            for index in ordered
        }
        return tuple((int(index), offsets[int(index)]) for index in ordered)

    def _latch_guidance(self, geometry, collision_checker):
        poses = []
        for latch in self.latches:
            state = latch.state
            poses.append(GuidancePose(state.x1, state.y1, state.psi1, latch.tail_length_m, "latch", -1))
            for back in self.gate.guidance_approach_wheelbases:
                distance = back * geometry.trailer_wheelbase
                shifted = PlannerState(
                    state.x1 - distance * math.cos(state.psi1),
                    state.y1 - distance * math.sin(state.psi1),
                    state.psi1, state.psi2, False,
                )
                if collision_checker.state_map_collision_reason(shifted, geometry):
                    continue
                poses.append(GuidancePose(
                    shifted.x1, shifted.y1, shifted.psi1, latch.tail_length_m + distance, "pre_latch", -1,
                ))
        return tuple(poses[: self.gate.guidance_max_poses])

    def _try_latch(self, candidate, state, allowance):
        """Join the candidate to a latch point it is behind; None if no try."""
        if not self.latches or self._region_key(state, "latch") in self._regions:
            return None
        fresh = [
            latch for latch in latch_matches(state, self.latches, self.geometry, self.gate)
            if self._latch_attempts.get(latch.latch_id, 0) < self.gate.latch_attempts_per_point
        ][: self.gate.latch_points_per_attempt]
        if not fresh:
            return None
        self.stats["v4_window_hits_latch"] = self.stats.get("v4_window_hits_latch", 0) + 1
        self._regions.add(self._region_key(state, "latch"))
        begun = time.perf_counter()
        deadline = begun + allowance
        result, diagnostics, evaluations = None, [], 0
        for latch in fresh:
            self._latch_attempts[latch.latch_id] = self._latch_attempts.get(latch.latch_id, 0) + 1
            suffix, notes, count = solve_latch(
                state, latch, self.goal, self.geometry, self.collision_checker, self.config,
                deadline, initial_steering=candidate.incoming_steering,
            )
            diagnostics.extend(notes)
            evaluations += count
            if suffix is not None:
                result = (latch, suffix)
                break
            if time.perf_counter() >= deadline:
                break
        elapsed = time.perf_counter() - begun
        self._spent_seconds += elapsed
        self.stats["v4_attempts"] += 1
        self.stats["v4_latch_attempts"] = self.stats.get("v4_latch_attempts", 0) + 1
        accepted = result is not None
        self.stats["v4_attempts_accepted"] += int(accepted)
        self.attempts.append(
            EntryPoseConnectorAttempt(
                candidate.candidate_id, candidate.processed_expansions, candidate.gate_status,
                candidate.gate_distance_m, "LATCH", "latch", candidate.incoming_steering,
                candidate.incoming_direction, elapsed, evaluations, "deadline_exceeded" in diagnostics,
                accepted, None, None,
                tuple({"rejection_reason": "" if note == "ok" else note} for note in diagnostics),
                (state.x1, state.y1, state.psi1, state.psi2),
                tuple(latch.latch_id for latch in fresh), (),
                fresh[0].polarity,
            )
        )
        if not accepted:
            return False
        return NativeSuffix(tuple(result[1]), 0, 0, len(self.attempts))

    def _available(self, variant_id, state, *, count_stats=True):
        if self._variant_attempts.get(variant_id, 0) >= self.gate.maximum_attempts_per_variant:
            if count_stats:
                self.stats["v4_variant_attempts_exhausted"] += 1
            return False
        if self._region_key(state, variant_id) in self._regions:
            if count_stats:
                self.stats["v4_duplicate_opportunity"] += 1
            return False
        return True

    def _window_select(self, variant_ids, state):
        """First variant (in order) whose window matches fresh exits."""
        any_window = False
        for variant_id in variant_ids:
            matches = self._variant_matches(variant_id, state)
            if not matches:
                continue
            any_window = True
            self.stats[f"v4_window_hits_{variant_id}"] += 1
            if not self._available(variant_id, state):
                continue
            fresh = [
                (index, offsets)
                for index, offsets in matches
                if self._exit_attempts.get((variant_id, index), 0)
                < self.gate.maximum_attempts_per_exit
            ][: self.gate.seeds_per_attempt]
            if fresh:
                # One facing per attempt: the solver drives out of that
                # facing's parked pose.
                exits = self.library.exits[V4_MANEUVER_VARIANTS[variant_id].sections_per_leg[-1]]
                polarity = exits[fresh[0][0]].polarity
                fresh = [match for match in fresh if exits[match[0]].polarity == polarity]
                return (variant_id, tuple(fresh), polarity), True
            self.stats["v4_exit_attempts_exhausted"] += 1
        return None, any_window

    def _rs_select(self, state, variant_ids):
        """Pick a multi-leg variant and seeds from Reeds-Shepp prefixes.

        Exits inside any multi-leg window are candidates; the truck's
        Reeds-Shepp path to each exit start pose fixes the prefix gear pattern
        (hence the variant) and seeds the prefix sections. The cheapest option
        (Reeds-Shepp length plus exit leg length) wins.
        """
        allowed = {}
        candidates: dict[int, tuple] = {}
        for variant_id in variant_ids:
            matches = self._variant_matches(variant_id, state)
            if not matches:
                continue
            self.stats[f"v4_window_hits_{variant_id}"] += 1
            if not self._available(variant_id, state, count_stats=False):
                continue
            allowed[variant_id] = V4_MANEUVER_VARIANTS[variant_id]
            for index, offsets in matches[: self.gate.rs_exits_per_variant]:
                candidates.setdefault(index, offsets)
        if not allowed or not candidates:
            return None
        exits = self.library.exits[3]
        wheelbase = self.geometry.trailer_wheelbase
        options = []
        for index, offsets in candidates.items():
            item = exits[index]
            for variant_id, lengths, steering, rs_length in rs_prefix_options(
                state, item.end_state, allowed, self.geometry,
                steering_rad=math.radians(self.gate.rs_steering_deg),
                minimum_section_m=self.config.shooting.minimum_segment_length_m,
            ):
                if rs_length > self.gate.rs_maximum_length_wheelbases * wheelbase:
                    continue
                if self._exit_attempts.get((variant_id, index), 0) >= self.gate.maximum_attempts_per_exit:
                    continue
                options.append((rs_length + sum(item.lengths), variant_id, index, offsets, lengths, steering))
        if not options:
            return None
        options.sort(key=lambda option: option[0])
        variant_id = options[0][1]
        polarity = exits[options[0][2]].polarity
        chosen = [
            option for option in options
            if option[1] == variant_id and exits[option[2]].polarity == polarity
        ][: self.gate.seeds_per_attempt]
        variant = V4_MANEUVER_VARIANTS[variant_id]
        lower, upper = v4_maneuver_bounds(variant, self.collision_checker, self.geometry, self.config)
        seeds = []
        for _, _, index, _, lengths, steering in chosen:
            item = exits[index]
            vector = np.array(
                list(lengths) + list(item.lengths) + list(steering) + list(item.steering),
                dtype=float,
            )
            seeds.append(
                ManeuverSeed(
                    variant_id, f"exit_{item.exit_id}_rs", 0,
                    np.clip(vector, lower + 1.0e-6, upper - 1.0e-6),
                )
            )
        self.stats[f"v4_rs_selected_{variant_id}"] = self.stats.get(f"v4_rs_selected_{variant_id}", 0) + 1
        matches = tuple((option[2], option[3]) for option in chosen)
        return variant_id, matches, polarity, tuple(seeds)

    def _region_key(self, state, variant_id):
        return (
            variant_id,
            round(state.x1 / self.gate.region_cell_m),
            round(state.y1 / self.gate.region_cell_m),
            round(wrap_to_pi(state.psi1) / self.gate.region_yaw_rad),
        )

    def _seeds(self, variant_id, state, matches, polarity=1):
        """Splice matched exit legs into prefix seeds for this variant."""
        variant = V4_MANEUVER_VARIANTS[variant_id]
        count = variant.section_count
        prefix_count = variant.prefix_section_count
        final_count = variant.sections_per_leg[-1]
        lower, upper = v4_maneuver_bounds(
            variant, self.collision_checker, self.geometry, self.config
        )
        exits = self.library.exits[final_count]
        seeds = []
        if prefix_count:
            prefixes = [
                (seed.seed_id, seed.turn_side, seed.vector)
                for seed in maneuver_seeds(
                    state, self.library.parked[polarity], self.geometry,
                    self.collision_checker, self.config, variant,
                )
                if seed.deterministic
            ]
        for index, (along, _lateral, _yaw, _gamma) in matches:
            item = exits[index]
            if not prefix_count:
                # Single reverse leg (arc or S-curve): stretch the outermost
                # goal-out section to absorb the along-track offset.
                lengths = list(item.lengths)
                lengths[-1] += along
                vector = np.array(lengths + list(item.steering), dtype=float)
                seeds.append(
                    ManeuverSeed(variant_id, f"exit_{item.exit_id}", 0,
                                 np.clip(vector, lower + 1.0e-6, upper - 1.0e-6))
                )
                continue
            end = item.end_state
            if variant_id == "fr_3x3":
                # Forward prefix onto the cusp: equal sections, uniform turn.
                distance = max(math.hypot(end.x1 - state.x1, end.y1 - state.y1), 0.3)
                turn = wrap_to_pi(end.psi1 - state.psi1)
                steer = math.atan(turn * self.geometry.truck_wheelbase / distance)
                geometric = np.array(
                    [distance / 3.0] * 3 + [0.0] * final_count
                    + [steer] * 3 + [0.0] * final_count,
                    dtype=float,
                )
                candidates = [("geometric", 0, geometric)] + prefixes[:1]
            else:
                candidates = prefixes[:1]
            for prefix_id, side, base in candidates:
                vector = np.array(base, dtype=float)
                vector[prefix_count:count] = item.lengths
                vector[count + prefix_count:] = item.steering
                seeds.append(
                    ManeuverSeed(
                        variant_id, f"exit_{item.exit_id}_{prefix_id}", side,
                        np.clip(vector, lower + 1.0e-6, upper - 1.0e-6),
                    )
                )
        return tuple(seeds)

    def __call__(self, candidate: NativeCandidate) -> NativeSuffix | None:
        self.stats["v4_callbacks"] += 1
        allowance = min(
            self.config.local_connectors.per_attempt_seconds,
            self.gate.solver_cumulative_seconds - self._spent_seconds,
            candidate.remaining_seconds,
        )
        if allowance <= 0.0:
            self.stats["v4_budget_exhausted"] += 1
            return None
        state = PlannerState(*candidate.state)
        latched = self._try_latch(candidate, state, allowance)
        if latched is not None:
            return latched or None
        priority = self.gate.variant_priority
        single_leg = [v for v in priority if len(V4_MANEUVER_VARIANTS[v].gear_order) == 1]
        multi_leg = [v for v in priority if len(V4_MANEUVER_VARIANTS[v].gear_order) > 1]
        seeds = None
        selected, any_window = self._window_select(single_leg, state)
        multi_leg_allowance = (
            self.gate.multi_leg_budget_fraction * self.gate.solver_cumulative_seconds
            - self._spent_multi_leg_seconds
        )
        if selected is None and multi_leg_allowance <= 0.0:
            self.stats["v4_multi_leg_budget_exhausted"] = (
                self.stats.get("v4_multi_leg_budget_exhausted", 0) + 1
            )
            multi_leg = []
        if selected is None and self.gate.rs_seeds and multi_leg:
            chosen = self._rs_select(state, multi_leg)
            if chosen is not None:
                variant_id, matches, polarity, seeds = chosen
                selected, any_window = (variant_id, matches, polarity), True
        if selected is None and multi_leg:
            selected, more = self._window_select(multi_leg, state)
            any_window = any_window or more
        if selected is None:
            if not any_window:
                self.stats["v4_no_variant_window"] += 1
            return None

        variant_id, matches, polarity = selected
        is_multi_leg = len(V4_MANEUVER_VARIANTS[variant_id].gear_order) > 1
        if is_multi_leg:
            allowance = min(allowance, multi_leg_allowance)
        self._regions.add(self._region_key(state, variant_id))
        self._variant_attempts[variant_id] = self._variant_attempts.get(variant_id, 0) + 1
        for index, _ in matches:
            key = (variant_id, index)
            self._exit_attempts[key] = self._exit_attempts.get(key, 0) + 1
        if seeds is None:
            seeds = self._seeds(variant_id, state, matches, polarity)
        begun = time.perf_counter()
        attempt = optimize_maneuver_fast(
            state,
            self.goal,
            self.geometry,
            self.collision_checker,
            self.config,
            begun + allowance,
            initial_steering=candidate.incoming_steering,
            variant_id=variant_id,
            seeds=seeds,
            coarse_step_m=self.gate.residual_integration_step_m,
            seam_tolerance=self.gate.seam_tolerance,
            prescreen_seeds=self.gate.prescreen_seeds,
            require_terminal_goal=self.gate.require_terminal_goal,
            parked=self.library.parked[polarity],
        )
        elapsed = time.perf_counter() - begun
        self._spent_seconds += elapsed
        if is_multi_leg:
            self._spent_multi_leg_seconds += elapsed
        self.stats["v4_attempts"] += 1
        accepted = attempt.controls is not None
        self.stats["v4_attempts_accepted"] += int(accepted)
        exits = self.library.exits[V4_MANEUVER_VARIANTS[variant_id].sections_per_leg[-1]]
        self.attempts.append(
            EntryPoseConnectorAttempt(
                candidate.candidate_id,
                candidate.processed_expansions,
                candidate.gate_status,
                candidate.gate_distance_m,
                attempt.family or "",
                attempt.variant_id or variant_id,
                candidate.incoming_steering,
                candidate.incoming_direction,
                elapsed,
                attempt.evaluations,
                attempt.timed_out,
                accepted,
                attempt.seed_id,
                attempt.seed_vector,
                tuple(asdict(item) for item in attempt.diagnostics),
                (state.x1, state.y1, state.psi1, state.psi2),
                tuple(exits[index].exit_id for index, _ in matches),
                tuple(offsets for _, offsets in matches),
                polarity,
            )
        )
        if not accepted:
            return None
        return NativeSuffix(
            tuple(attempt.controls),
            _FAMILY_IDS.get(attempt.family or "", 0),
            _VARIANT_IDS.get(attempt.variant_id or variant_id, 0),
            len(self.attempts),
        )


__all__ = ["EntryPoseConnectorAttempt", "EntryPoseConnectorScheduler"]
