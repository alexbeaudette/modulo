"""Budgeted intermediate-state manoeuvre scheduling for the native V3 callback."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

from planner_core.common import PlannerState

from .cascade_solver import optimize_maneuver
from .native import NativeCandidate, NativeSuffix


_FAMILY_IDS = {"R-straight": 1, "FR": 2, "RFR": 3, "FRFR": 4}
_VARIANT_IDS = {
    "r_straight_1": 1,
    "fr_3x3": 2,
    "rfr_2x2x3": 3,
    "frfr_2x2x2x3": 4,
}


@dataclass(frozen=True)
class LocalConnectorAttempt:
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


class LocalConnectorScheduler:
    """Allocate sparse family attempts without owning or restarting search state."""

    def __init__(self, goal, geometry, collision_checker, config):
        self.goal = goal
        self.geometry = geometry
        self.collision_checker = collision_checker
        self.config = config
        self.local = config.local_connectors
        self._spent_seconds = 0.0
        self._family_cursor = 0
        self._opportunities: set[tuple] = set()
        self.attempts: list[LocalConnectorAttempt] = []

    @property
    def spent_seconds(self) -> float:
        return self._spent_seconds

    def _opportunity_key(self, candidate: NativeCandidate, variant_id: str) -> tuple:
        x, y, yaw, trailer_yaw, _ = candidate.state
        return (
            round(x / 0.25),
            round(y / 0.25),
            round(yaw / math.radians(2.0)),
            round(trailer_yaw / math.radians(2.0)),
            round(candidate.incoming_steering / math.radians(2.0)),
            candidate.incoming_direction,
            variant_id,
            self.config.shooting.seed_policy,
            self.config.shooting.random_seed,
            self.config.shooting.gaussian_samples_per_seed,
        )

    def __call__(self, candidate: NativeCandidate) -> NativeSuffix | None:
        remaining_connector = self.local.cumulative_seconds - self._spent_seconds
        # Native V3 has already subtracted the ordinary-search reserve and
        # applied the per-attempt/mission deadlines before issuing a callback.
        remaining_mission = candidate.remaining_seconds
        allowance = min(
            self.local.per_attempt_seconds,
            remaining_connector,
            remaining_mission,
        )
        if allowance <= 0.0:
            return None

        variants = self.local.round_robin_variant_ids
        selected = None
        for offset in range(len(variants)):
            index = (self._family_cursor + offset) % len(variants)
            variant_id = variants[index]
            key = self._opportunity_key(candidate, variant_id)
            if key not in self._opportunities:
                self._opportunities.add(key)
                self._family_cursor = (index + 1) % len(variants)
                selected = variant_id
                break
        if selected is None:
            return None

        state = PlannerState(*candidate.state)
        begun = time.perf_counter()
        attempt = optimize_maneuver(
            state,
            self.goal,
            self.geometry,
            self.collision_checker,
            self.config,
            begun + allowance,
            initial_steering=candidate.incoming_steering,
            variant_id=selected,
        )
        elapsed = time.perf_counter() - begun
        self._spent_seconds += elapsed
        seed_diagnostics = tuple(asdict(item) for item in attempt.diagnostics)
        self.attempts.append(
            LocalConnectorAttempt(
                candidate.candidate_id,
                candidate.processed_expansions,
                candidate.gate_status,
                candidate.gate_distance_m,
                attempt.family or "",
                attempt.variant_id or selected,
                candidate.incoming_steering,
                candidate.incoming_direction,
                elapsed,
                attempt.evaluations,
                attempt.timed_out,
                attempt.controls is not None,
                attempt.seed_id,
                attempt.seed_vector,
                seed_diagnostics,
            )
        )
        if attempt.controls is None:
            return None
        return NativeSuffix(
            tuple(attempt.controls),
            _FAMILY_IDS.get(attempt.family or "", 0),
            _VARIANT_IDS.get(attempt.variant_id or selected, 0),
            len(self.attempts),
        )


__all__ = ["LocalConnectorAttempt", "LocalConnectorScheduler"]
