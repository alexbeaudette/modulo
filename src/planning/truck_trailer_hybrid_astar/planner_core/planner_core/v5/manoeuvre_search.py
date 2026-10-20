"""Budgeted R / FR / RFR / FRFR direct-manoeuvre search.

Families share one wall-clock deadline and one residual-evaluation budget;
no family owns an independent budget. Seeds are processed in phases, with
families interleaved round-robin inside each phase:

A. deterministic (exit + geometry) and cached seeds, best prescreened first;
B. Gaussian perturbations of the best near-miss solutions / seeds;
C. uniform random seeds.

Every solution whose optimizer seam closes is rebuilt authoritatively and
passed to the caller's ``validate`` callback, which performs the full replay
and parking-contract checks. Once one candidate is valid, only the remaining
phase-A seeds are tried (up to ``max_valid_candidates``) to pick a better one.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from planner_core.common import PlannerState, wrap_to_pi

from .config import FAMILY_GEARS
from .goal_out_shooting import (
    DirectConnectorInterrupted,
    EvaluationBudget,
    ReconstructedManoeuvre,
    build_problem,
    make_family,
    prescreen_costs,
    reconstruct,
    solve,
)
from .goals import parking_targets
from .seeds import cache_seeds, exit_seeds, gaussian_seeds, random_seeds, reference_seeds


@dataclass(frozen=True)
class DirectVerdict:
    valid: bool
    reason: str
    validation: object = None
    terminal: object = None
    minimum_clearance: float | None = None


@dataclass(frozen=True)
class DirectAttempt:
    family: str
    source: str
    seed_id: str
    evaluations: int
    seconds: float
    cost: float
    seam_position_error: float
    seam_yaw_error: float
    accepted: bool
    rejection: str


@dataclass(frozen=True)
class DirectCandidate:
    family: str
    source: str
    seed_id: str
    manoeuvre: ReconstructedManoeuvre
    verdict: DirectVerdict

    @property
    def path_length(self) -> float:
        return self.manoeuvre.path_length

    @property
    def direction_changes(self) -> int:
        return max(0, len(self.manoeuvre.gear_sequence) - 1)

    @property
    def steering_effort(self) -> float:
        return self.manoeuvre.steering_effort


@dataclass(frozen=True)
class DirectSearchResult:
    attempted: bool
    skipped_reason: str
    families: tuple[str, ...]
    accepted: DirectCandidate | None
    candidates: tuple[DirectCandidate, ...]
    attempts: tuple[DirectAttempt, ...]
    evaluations: int
    runtime_seconds: float
    stop_reason: str
    prescreened: dict = field(default_factory=dict)

    def summary(self) -> dict:
        per_family = Counter(attempt.family for attempt in self.attempts)
        sources = Counter(attempt.source for attempt in self.attempts)
        rejections = Counter(attempt.rejection for attempt in self.attempts if not attempt.accepted)
        accepted = self.accepted
        return {
            "attempted": self.attempted,
            "skipped_reason": self.skipped_reason,
            "families_attempted": list(self.families),
            "candidates_per_family": {family: per_family.get(family, 0) for family in self.families},
            "seed_sources_used": dict(sources),
            "rejections": dict(rejections),
            "valid_candidates": len(self.candidates),
            "accepted_family": accepted.family if accepted else None,
            "accepted_seed_source": accepted.source if accepted else None,
            "accepted_seed_id": accepted.seed_id if accepted else None,
            "accepted_path_length_m": accepted.path_length if accepted else None,
            "accepted_direction_changes": accepted.direction_changes if accepted else None,
            "evaluations": self.evaluations,
            "runtime_seconds": self.runtime_seconds,
            "stop_reason": self.stop_reason,
        }


def select_best(candidates, distance_tolerance: float) -> DirectCandidate | None:
    """Shortest, then fewer gear changes among near-shortest, then steering."""

    if not candidates:
        return None
    shortest = min(candidate.path_length for candidate in candidates)
    close = [candidate for candidate in candidates if candidate.path_length <= shortest + distance_tolerance]
    return min(close, key=lambda c: (c.direction_changes, c.steering_effort, c.path_length, c.seed_id))


def _round_robin(queues: dict[str, list]) -> list:
    ordered = []
    index = 0
    while any(index < len(queue) for queue in queues.values()):
        for family in queues:
            if index < len(queues[family]):
                ordered.append(queues[family][index])
        index += 1
    return ordered


def search_direct_manoeuvres(
    start: PlannerState,
    start_steering: float,
    start_direction: int,
    goal,
    geometry,
    checker,
    config,
    limits,
    *,
    exits=(),
    seed_cache=None,
    deadline: float,
    validate: Callable[[ReconstructedManoeuvre], DirectVerdict],
    cancel_requested: Callable[[], bool] | None = None,
    learning_recorder=None,
    opportunity_id: str = "direct:0",
    seed_orderer=None,
) -> DirectSearchResult:
    begun = time.perf_counter()

    def emit(event, **payload):
        if learning_recorder is not None:
            learning_recorder.emit(event, opportunity_id=opportunity_id, **payload)

    targets = parking_targets(goal)
    # Several facings/gears (flexible bays, any-gear goals) share one budget.
    flexible = len(targets) > 1
    if flexible:
        # Prefer reachable body headings without dropping either polarity or gear.
        targets = tuple(sorted(targets, key=lambda target: (
            math.hypot(start.x1 - target.state.x1, start.y1 - target.state.y1)
            + geometry.trailer_wheelbase * abs(wrap_to_pi(start.psi2 - target.state.psi2)),
            target.arrival_direction != goal.requested_arrival_direction,
        )))
    names = tuple(config.families)
    if flexible:
        names = tuple(dict.fromkeys((*names, *(name.translate(str.maketrans("FR", "RF")) for name in names))))
    families = tuple(name for name in names if any(
        FAMILY_GEARS[name[-1]] == target.arrival_direction for target in targets
    ))
    if not families:
        emit("direct_skipped", reason="no_family_matches_arrival_direction", stage="direct")
        return DirectSearchResult(False, "no_family_matches_arrival_direction", (), None, (), (), 0, 0.0, "skipped")
    budget = EvaluationBudget(config.maximum_total_evaluations)
    generator = np.random.default_rng(config.random_seed)
    problems = {
        (target.target_id, name): build_problem(
            make_family(name, config.sections_per_phase), start, start_steering,
            start_direction, target.state, geometry, checker, config, limits,
        )
        for target in targets for name in families
        if FAMILY_GEARS[name[-1]] == target.arrival_direction
    }
    attempts: list[DirectAttempt] = []
    candidates: list[DirectCandidate] = []
    near_misses = {key: [] for key in problems}
    prescreened: dict[str, list] = {}
    stop_reason = ""
    captured_ids = {}
    attempted_ids = {}
    ranking_costs = {}

    def register(key, seeds, phase):
        if learning_recorder is None:
            return
        problem_id = ":".join(key)
        for index, seed in enumerate(seeds):
            candidate_id = f"{problem_id}:{phase}:{index}"
            captured_ids[(key, id(seed))] = candidate_id
            emit("seed_generated", candidate_id=candidate_id, problem_id=problem_id,
                 seed_id=seed.seed_id, family=seed.family, source=seed.source, phase=phase,
                 vector=tuple(float(value) for value in seed.vector), original_order=index)

    def schedule(queues, phase):
        ordered = _round_robin(queues)
        if seed_orderer is not None and phase == "A" and flexible:
            diagnostics = getattr(seed_orderer, "diagnostics", None)
            if isinstance(diagnostics, list):
                diagnostics.append({"status": "fallback", "reason": "flexible_goal_outside_training_contract"})
        elif seed_orderer is not None and phase == "A":
            from .seed_ranking import reorder_window
            ordered = reorder_window(ordered, problems, ranking_costs, seed_orderer)
        if learning_recorder is not None:
            emit("phase_schedule", phase=phase,
                 candidate_ids=[captured_ids[(key, id(seed))] for key, seed in ordered])
        return ordered

    if learning_recorder is not None:
        for key, problem in problems.items():
            emit("problem", problem_id=":".join(key), target_id=key[0], family=key[1],
                 parked=problem.goal_state, lower=tuple(float(v) for v in problem.lower),
                 upper=tuple(float(v) for v in problem.upper))

    def stopped() -> str:
        if cancel_requested is not None and cancel_requested():
            return "cancelled"
        if time.perf_counter() >= deadline:
            return "deadline"
        if budget.exhausted:
            return "evaluation_budget"
        return ""

    queues = {}
    for key, problem in problems.items():
        exit_limit = config.deterministic_seed_count // 3
        target_exits = tuple(item for item in exits if getattr(item, "target_id", "nominal") == key[0])
        deterministic = exit_seeds(problem, target_exits, exit_limit)
        deterministic += reference_seeds(problem, config.deterministic_seed_count - len(deterministic))
        seeds = deterministic[: config.deterministic_seed_count]
        if config.use_seed_cache:
            seeds += cache_seeds(problem, seed_cache)
        register(key, seeds, "A")
        if seeds:
            prescreen_status = "measured"
            try:
                costs = prescreen_costs(problem, np.stack([seed.vector for seed in seeds]),
                                        deadline=deadline, budget=budget)
            except DirectConnectorInterrupted as interrupted:
                stop_reason = interrupted.reason
                costs = np.zeros(len(seeds))
                prescreen_status = "interrupted"
            order = sorted(range(len(seeds)), key=lambda index: (float(costs[index]), index))
            if seed_orderer is not None and prescreen_status == "measured":
                ranking_costs.update({(key, id(seed)): float(costs[index])
                                      for index, seed in enumerate(seeds)})
            if learning_recorder is not None:
                for rank, index in enumerate(order):
                    emit("prescreen", candidate_id=captured_ids[(key, id(seeds[index]))],
                         cost=float(costs[index]) if prescreen_status == "measured" else None,
                         status=prescreen_status, rank=rank)
            seeds = [seeds[index] for index in order]
            label = ":".join(key) if flexible else key[1]
            prescreened[label] = [(seeds[i].seed_id, float(costs[order[i]])) for i in range(len(seeds))]
        queues[key] = [(key, seed) for seed in seeds]

    def process(key, seed) -> bool:
        """Solve one seed; return False when the whole search must stop."""

        nonlocal stop_reason
        reason = stopped()
        if reason:
            stop_reason = reason
            return False
        problem = problems[key]
        candidate_id = captured_ids.get((key, id(seed)))
        if flexible:
            seed = replace(seed, seed_id=f"{key[0]}:{seed.seed_id}")
        if learning_recorder is not None:
            attempted_ids[(seed.family, seed.seed_id)] = candidate_id
            emit("attempt_started", candidate_id=candidate_id, attempt_order=len(attempts),
                 evaluations_used=budget.used, remaining_evaluations=budget.maximum - budget.used,
                 remaining_seconds=max(0.0, deadline - time.perf_counter()))
        started = time.perf_counter()
        outcome = solve(problem, seed.vector, deadline=deadline, budget=budget)
        if outcome.interrupted and outcome.status == -99:
            attempts.append(DirectAttempt(seed.family, seed.source, seed.seed_id, outcome.evaluations,
                                          time.perf_counter() - started, math.inf, math.inf, math.inf,
                                          False, f"interrupted:{outcome.interrupted}"))
            stop_reason = outcome.interrupted
            emit("attempt_finished", candidate_id=candidate_id, outcome=outcome, accepted=False,
                 rejection=f"interrupted:{outcome.interrupted}", quality=None,
                 evaluations_used=budget.used, seconds=attempts[-1].seconds)
            return False
        if outcome.interrupted:
            attempts.append(DirectAttempt(seed.family, seed.source, seed.seed_id, outcome.evaluations,
                                          time.perf_counter() - started, math.inf, math.inf, math.inf,
                                          False, f"numerical_failure:{outcome.interrupted}"))
            emit("attempt_finished", candidate_id=candidate_id, outcome=outcome, accepted=False,
                 rejection=f"numerical_failure:{outcome.interrupted}", quality=None,
                 evaluations_used=budget.used, seconds=attempts[-1].seconds)
            return True
        near_misses[key].append((outcome.cost, seed.seed_id, outcome.parameters))
        accepted = False
        quality = None
        if (outcome.seam_position_error > config.seam_position_tolerance_m
                or outcome.seam_yaw_error > config.seam_yaw_tolerance_rad):
            rejection = "seam_not_closed"
        else:
            manoeuvre = reconstruct(problem, outcome.parameters)
            expected = problem.family.gears
            if manoeuvre.gear_sequence != expected:
                rejection = "gear_sequence_mismatch"
            else:
                verdict = validate(manoeuvre)
                if verdict.valid:
                    accepted = True
                    rejection = ""
                    candidates.append(DirectCandidate(seed.family, seed.source, seed.seed_id, manoeuvre, verdict))
                    if learning_recorder is not None:
                        quality = dict(path_length=manoeuvre.path_length,
                                       direction_changes=max(0, len(manoeuvre.gear_sequence) - 1),
                                       steering_effort=manoeuvre.steering_effort,
                                       minimum_clearance=verdict.minimum_clearance)
                else:
                    rejection = verdict.reason or "validation_failed"
        attempts.append(DirectAttempt(
            seed.family, seed.source, seed.seed_id, outcome.evaluations, time.perf_counter() - started,
            outcome.cost, outcome.seam_position_error, outcome.seam_yaw_error, accepted, rejection,
        ))
        emit("attempt_finished", candidate_id=candidate_id, outcome=outcome, accepted=accepted,
             rejection=rejection, quality=quality, evaluations_used=budget.used, seconds=attempts[-1].seconds)
        return True

    first_valid_at = [None]

    def enough() -> bool:
        if not candidates:
            return False
        if first_valid_at[0] is None:
            first_valid_at[0] = time.perf_counter()
        return (
            len(candidates) >= config.max_valid_candidates
            or time.perf_counter() - first_valid_at[0] >= config.quality_search_seconds
        )

    running = not stop_reason
    if running:
        for key, seed in schedule(queues, "A"):
            if enough() or not process(key, seed) or enough():
                break
    if not candidates and not stop_reason:
        gaussian_queues = {}
        for key, problem in problems.items():
            ranked = sorted(near_misses[key], key=lambda item: (item[0], item[1]))
            bases = [(seed_id, vector) for _, seed_id, vector in ranked[:3]]
            base_kind = "optimized_outcome"
            if not bases:
                bases = [(seed.seed_id, seed.vector) for _, seed in queues[key][:3]]
                base_kind = "initial_fallback"
            rng_before = generator.bit_generator.state if learning_recorder is not None else None
            generated = gaussian_seeds(
                problem, bases, config.gaussian_sample_count, generator, config
            )
            register(key, generated, "B")
            if learning_recorder is not None:
                emit("generation_context", phase="B", problem_id=":".join(key), base_kind=base_kind,
                     bases=[(seed_id, tuple(float(value) for value in vector)) for seed_id, vector in bases],
                     rng_before=rng_before, rng_after=generator.bit_generator.state)
            gaussian_queues[key] = [(key, seed) for seed in generated]
        for key, seed in schedule(gaussian_queues, "B"):
            if not process(key, seed) or candidates:
                break
    if not candidates and not stop_reason:
        random_queues = {}
        for key, problem in problems.items():
            rng_before = generator.bit_generator.state if learning_recorder is not None else None
            generated = random_seeds(problem, config.random_candidate_count, generator)
            register(key, generated, "C")
            if learning_recorder is not None:
                emit("generation_context", phase="C", problem_id=":".join(key),
                     rng_before=rng_before, rng_after=generator.bit_generator.state)
            random_queues[key] = [(key, seed) for seed in generated]
        for key, seed in schedule(random_queues, "C"):
            if not process(key, seed) or candidates:
                break
    if not stop_reason:
        stop_reason = "valid_candidate_found" if candidates else "seeds_exhausted"
    best = select_best(candidates, config.distance_close_tolerance_m)
    if learning_recorder is not None:
        emit("direct_outcome", selected_candidate_id=(attempted_ids[(best.family, best.seed_id)] if best else None),
             stop_reason=stop_reason, evaluations=budget.used, valid_candidates=len(candidates),
             attempted_candidates=len(attempts), runtime_seconds=time.perf_counter() - begun)
    return DirectSearchResult(
        True, "", families, best, tuple(candidates), tuple(attempts), budget.used,
        time.perf_counter() - begun, stop_reason, prescreened,
    )


__all__ = [
    "DirectAttempt", "DirectCandidate", "DirectSearchResult", "DirectVerdict", "search_direct_manoeuvres",
    "select_best",
]
