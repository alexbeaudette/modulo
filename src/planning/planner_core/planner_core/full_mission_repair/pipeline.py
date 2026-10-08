"""Initial-planning-only Frenet plus articulated state-space repair."""

from __future__ import annotations

import bisect
import math
import time
from collections import Counter
from dataclasses import replace

from ..articulated_state_space import (
    ArticulatedRejoinGoal,
    ArticulatedSearchRoot,
    ArticulatedStateSpaceParameters,
    ArticulatedStateSpacePlanner,
)
from ..common import trailer_rear_axle_position
from ..common.parking_goal import ParkingGoalRegion
from .recovery_scheduler import FrenetRecoveryScheduler
from .types import (
    FRENET_RECOVERY_FAILURE_CATEGORIES,
    build_mission_trajectory,
    FrenetRecoveryFailureSummary,
    FullMissionRepairParameters,
    FullMissionRepairPreparation,
    FullMissionRepairResult,
    MissionTrajectory,
    RepairCandidateAttempt,
    FrenetRecoveryStatistics,
    RepairGoalCandidate,
    RepairSection,
    RepairStartCandidate,
)
from .validation import final_goal_errors, validate_control_mission


def prepare_full_mission_repair(
    nominal_result,
    scenario,
    *,
    parameters: FullMissionRepairParameters | None = None,
    final_goal: ArticulatedRejoinGoal | ParkingGoalRegion | None = None,
    suffix_evaluator=None,
    frenet_parameters=None,
    bidirectional_selector=None,
    recovery_route=None,
) -> FullMissionRepairPreparation:
    """Detect Frenet loss of future feasibility and fix exactly one A and B.

    This function never constructs or invokes the articulated OPEN-list
    planner.  ``suffix_evaluator`` is an injectable cheap Frenet-only probe;
    absent one, the already-produced Frenet suffix is densely replayed and
    checked against the complete final contract.
    """

    started = time.perf_counter()
    config = parameters or FullMissionRepairParameters()
    nominal = _nominal_trajectory(nominal_result)
    goal = final_goal or _default_goal(scenario)
    nominal_validation = _validate(nominal, scenario, config, expected=True)
    nominal_errors, terminal_failures = _terminal_gate(
        nominal_validation,
        nominal.steering,
        nominal.directions,
        goal,
        scenario,
        travel_increments=nominal.travel_increments,
    )
    nominal_accepted = nominal_validation.valid and not terminal_failures
    if nominal_accepted:
        return FullMissionRepairPreparation(
            nominal=nominal,
            nominal_validation=nominal_validation,
            nominal_goal_errors=nominal_errors,
            nominal_accepted=True,
            nominal_rejection_reason="",
            loss_index=None,
            loss_station=None,
            loss_reason="",
            selected_a=None,
            checked_b=(),
            selected_b=None,
            final_goal=goal,
            fallback_to_final_goal=False,
            runtime_seconds=time.perf_counter() - started,
            complete_frenet_success=True,
            complete_frenet_reason="dense replay and complete terminal contract valid",
            prefix_length=nominal_validation.total_travel,
        )

    use_injected_directional_selector = bidirectional_selector is not None and frenet_parameters is not None
    use_legacy_bidirectional_selector = (
        bidirectional_selector is None
        and nominal_validation.valid
        and goal.requested_direction == -1
        and nominal.directions
        and set(nominal.directions) == {1}
        and frenet_parameters is not None
    )
    if use_injected_directional_selector or use_legacy_bidirectional_selector:
        if not nominal.directions or len(set(nominal.directions)) != 1:
            raise RuntimeError("directional preflight requires one fixed-direction Frenet prefix")
        if bidirectional_selector is None:
            from .bidirectional import select_bidirectional_frenet_boundaries

            bidirectional_selector = select_bidirectional_frenet_boundaries
        a, checked, selected_b, gap_start, gap_end = bidirectional_selector(
            nominal_result, nominal, scenario, goal, config, frenet_parameters
        )
        fallback = selected_b is None
        if fallback:
            selected_b = RepairGoalCandidate(
                len(checked) + 1,
                "final_goal",
                None,
                None,
                goal,
                True,
                "state-space may recover lazily or finish at the final goal",
                None,
                _empty_suffix(goal.state),
            )
        prefix_direction = int(nominal.directions[-1])
        suffix_direction = int(goal.requested_direction)
        selected_prefix = _nominal_prefix(nominal, a.nominal_index)
        selected_prefix_validation = _validate(selected_prefix, scenario, config, expected=True)
        if not selected_prefix_validation.valid:
            reason = (
                selected_prefix_validation.conflict.reason
                if selected_prefix_validation.conflict is not None
                else "selected Frenet prefix replay failed"
            )
            raise RuntimeError(f"margin-expanded A invalidates prefix: {reason}")
        from .bidirectional import generate_upstream_a_candidates

        try:
            a_candidates = generate_upstream_a_candidates(
                nominal_result,
                nominal,
                scenario,
                gap_start,
                replace(
                    config,
                    a_minimum_manoeuvring_reserve=config.repair_upstream_margin,
                ),
                requested_direction=prefix_direction,
            )
        except RuntimeError:
            # Synthetic/injected selectors are allowed to provide an A that is
            # not backed by the nominal result's selected-node diagnostics.
            a_candidates = (a,)
        if not any(candidate.state == a.state for candidate in a_candidates):
            ordered = sorted(
                a_candidates + (a,),
                key=lambda candidate: (
                    candidate.nominal_station,
                    candidate.nominal_index,
                ),
            )
            a_candidates = tuple(replace(candidate, candidate_id=index) for index, candidate in enumerate(ordered, 1))
        validated_prefixes = tuple(
            _validated_candidate_prefix(nominal, candidate, scenario, config) for candidate in a_candidates
        )
        _, prefix_frontier_reason = _diagnostic_loss(
            nominal_result,
            gap_start,
            str(getattr(nominal_result, "failure_reason", "")).strip()
            or (
                "future continuation cannot satisfy the complete terminal "
                f"{'F' if suffix_direction > 0 else 'R'} direction contract"
            ),
        )
        frontier_index = len(nominal.states) - 1
        frontier_steering = nominal.initial_steering if frontier_index == 0 else nominal.steering[frontier_index - 1]
        start_frontier = RepairStartCandidate(
            0,
            0.0,
            frontier_index,
            float(gap_start),
            nominal.states[frontier_index],
            frontier_steering,
            prefix_direction,
            nominal_validation.minimum_clearance,
        )
        goal_frontier = min(
            (candidate for candidate in checked if candidate.suffix_valid),
            key=lambda candidate: float(candidate.nominal_station),
            default=None,
        )
        raw_gap = _state_gap_length(
            start_frontier.state,
            (goal_frontier.goal.state if goal_frontier is not None else goal.state),
            scenario,
        )
        expanded_gap = _state_gap_length(a.state, selected_b.goal.state, scenario)
        upstream_margin = max(0.0, float(gap_start) - a.nominal_station)
        downstream_margin = max(
            0.0,
            0.0
            if (goal_frontier is None or selected_b.nominal_station is None)
            else float(selected_b.nominal_station) - float(goal_frontier.nominal_station),
        )
        return FullMissionRepairPreparation(
            nominal=nominal,
            nominal_validation=nominal_validation,
            nominal_goal_errors=nominal_errors,
            nominal_accepted=False,
            nominal_rejection_reason=(
                f"directional terminal contract requires {'F' if suffix_direction > 0 else 'R'} suffix"
            ),
            loss_index=a.nominal_index,
            loss_station=gap_start,
            loss_reason=prefix_frontier_reason,
            selected_a=a,
            checked_b=checked,
            selected_b=selected_b,
            final_goal=goal,
            fallback_to_final_goal=fallback,
            runtime_seconds=time.perf_counter() - started,
            turn_entry_station=gap_start,
            turn_exit_station=gap_end,
            complete_frenet_success=False,
            complete_frenet_reason=(
                f"directional terminal contract requires {'F' if suffix_direction > 0 else 'R'} suffix"
            ),
            start_feasibility_frontier=start_frontier,
            goal_feasibility_frontier=goal_frontier,
            raw_gap_length=raw_gap,
            selected_a_upstream_margin=upstream_margin,
            selected_b_downstream_margin=downstream_margin,
            expanded_gap_length=expanded_gap,
            prefix_length=selected_prefix_validation.total_travel,
            suffix_length=(0.0 if selected_b.suffix is None else sum(selected_b.suffix.travel_increments)),
            recovery_route=tuple(recovery_route or ()),
            a_candidates=a_candidates,
            validated_prefixes=validated_prefixes,
        )

    if not nominal_validation.valid:
        conflict = nominal_validation.conflict
        loss_station = conflict.mission_station if conflict is not None else nominal_validation.total_travel
        rejection = conflict.reason if conflict is not None else "nominal_physical_replay_failed"
    else:
        rejection = ",".join(terminal_failures)
        loss_station = nominal_validation.total_travel
        # A completed, physically valid Frenet result can still contain a
        # zero-retention diagnostic layer from a discarded continuation.  When
        # only the caller's terminal contract rejects that completed result,
        # preserve the actual terminal reason.  Lattice-loss diagnostics remain
        # authoritative for genuinely incomplete nominal results.
        if suffix_evaluator is not None or str(getattr(nominal_result, "failure_reason", "")).strip():
            loss_station, rejection = _diagnostic_loss(nominal_result, loss_station, rejection)

    stations = _stations(nominal.travel_increments)
    loss_index = max(0, bisect.bisect_right(stations, loss_station + 1.0e-12) - 1)
    a = _one_start_candidate(nominal, stations, loss_station, config)
    checked = []
    selected_b = None
    evaluator = suffix_evaluator or (
        lambda candidate, suffix: _evaluate_stored_suffix(candidate, suffix, scenario, config, goal)
    )
    for candidate in _goal_candidates(nominal, stations, loss_station, config, goal)[:-1]:
        suffix = _nominal_suffix(nominal, candidate.nominal_index)
        assessed = evaluator(candidate, suffix)
        if not isinstance(assessed, RepairGoalCandidate):
            raise TypeError("suffix_evaluator must return RepairGoalCandidate")
        checked.append(assessed)
        if assessed.suffix_valid:
            selected_b = assessed
            break
    fallback = selected_b is None
    if fallback:
        selected_b = RepairGoalCandidate(
            len(checked) + 1,
            "final_goal",
            None,
            None,
            goal,
            True,
            "no downstream Frenet suffix satisfies the complete goal contract",
            None,
            _empty_suffix(goal.state),
        )
    return FullMissionRepairPreparation(
        nominal,
        nominal_validation,
        nominal_errors,
        False,
        rejection,
        loss_index,
        loss_station,
        rejection,
        a,
        tuple(checked),
        selected_b,
        goal,
        fallback,
        time.perf_counter() - started,
        recovery_route=tuple(recovery_route or ()),
        a_candidates=(a,),
        validated_prefixes=(_validated_candidate_prefix(nominal, a, scenario, config),),
    )


def execute_prepared_repair(
    preparation,
    scenario,
    route_reference,
    *,
    parameters=None,
    local_planner=None,
    state_space_parameters=None,
    frenet_parameters=None,
    reverse_suffix_reseeder=None,
    directional_suffix_reseeder=None,
    cancel_requested=None,
    progress_callback=None,
    recovery_gate=None,
    recovery_solver=None,
    recovery_viability_screen=None,
    profiling_enabled=False,
    enable_lazy_recovery=True,
) -> FullMissionRepairResult:
    """Run exactly one local A-to-B search and dense-replay the full splice."""
    started = time.perf_counter()
    config = parameters or FullMissionRepairParameters()
    nominal = preparation.nominal
    if preparation.nominal_accepted:
        return _result_from_preparation(preparation, runtime=time.perf_counter() - started)
    selected_a, b = preparation.selected_a, preparation.selected_b
    assert selected_a is not None and b is not None
    _assert_pre_search_contract(preparation, config)
    planner = local_planner or ArticulatedStateSpacePlanner(
        scenario.geometry,
        state_space_parameters or ArticulatedStateSpaceParameters(),
    )
    search_kwargs = {
        "collision_checker": scenario.collision_checker,
        "route_reference": route_reference,
    }
    if profiling_enabled:
        search_kwargs["profiling_enabled"] = True
    # Keep injected/legacy planners compatible when the optional hooks are not
    # requested. The native planner accepts both hooks as keyword-only inputs.
    if cancel_requested is not None:
        search_kwargs["cancel_requested"] = cancel_requested
    if progress_callback is not None:
        search_kwargs["progress_callback"] = progress_callback
    recovery_counts = {
        "candidates_considered": 0,
        "gate_rejected": 0,
        "solves": 0,
        "successes": 0,
        "cache_hits": 0,
        "runtime_seconds": 0.0,
        "gate_runtime_seconds": 0.0,
        "solve_runtime_seconds": 0.0,
        "scheduler_candidates_received": 0,
        "scheduler_suppressions": 0,
        "candidate_quality_improvements": 0,
        "viability_checks": 0,
        "viability_rejects": 0,
        "viability_bypasses": 0,
        "viability_runtime_seconds": 0.0,
    }
    recovery_scheduler = None
    recovery_failure_reasons = Counter()
    recovery_failure_aggregates = {
        category: {
            "count": 0,
            "runtime_seconds": 0.0,
            "total_distance_reached": 0.0,
            "maximum_distance_reached": 0.0,
            "total_stages_reached": 0,
            "maximum_stages_reached": 0,
            "early_failure_count": 0,
        }
        for category in FRENET_RECOVERY_FAILURE_CATEGORIES
    }
    recovery_viability_failure_reasons = Counter()
    recovery_viability_failure_aggregates = {
        category: {
            "count": 0,
            "runtime_seconds": 0.0,
            "total_distance_reached": 0.0,
            "maximum_distance_reached": 0.0,
            "total_stages_reached": 0,
            "maximum_stages_reached": 0,
            "early_failure_count": 0,
        }
        for category in FRENET_RECOVERY_FAILURE_CATEGORIES
    }

    def record_recovery_failure(aggregates, reasons, diagnostic, elapsed):
        category = getattr(diagnostic, "failure_category", "other")
        if category not in aggregates:
            category = "other"
        failure_reason = str(getattr(diagnostic, "failure_reason", "") or "unreported_failure")
        stages_reached = max(0, int(getattr(diagnostic, "stages_reached", 0)))
        distance_reached = max(0.0, float(getattr(diagnostic, "distance_reached", 0.0)))
        aggregate = aggregates[category]
        aggregate["count"] += 1
        aggregate["runtime_seconds"] += elapsed
        aggregate["total_distance_reached"] += distance_reached
        aggregate["maximum_distance_reached"] = max(aggregate["maximum_distance_reached"], distance_reached)
        aggregate["total_stages_reached"] += stages_reached
        aggregate["maximum_stages_reached"] = max(aggregate["maximum_stages_reached"], stages_reached)
        aggregate["early_failure_count"] += int(stages_reached <= 2)
        reasons[failure_reason] += 1

    if enable_lazy_recovery and preparation.recovery_route and frenet_parameters is not None:
        if (
            recovery_gate is None
            or recovery_solver is None
            or (config.recovery_viability_distance is not None and recovery_viability_screen is None)
        ):
            from .directional import (
                gate_actual_frenet_recovery,
                screen_actual_state_frenet_recovery,
                solve_actual_state_frenet_recovery,
            )

            recovery_gate = recovery_gate or gate_actual_frenet_recovery
            recovery_solver = recovery_solver or solve_actual_state_frenet_recovery
            if config.recovery_viability_distance is not None:
                recovery_viability_screen = recovery_viability_screen or screen_actual_state_frenet_recovery
        scheduler_state_parameters = (
            state_space_parameters or getattr(planner, "parameters", None) or ArticulatedStateSpaceParameters()
        )
        recovery_scheduler = FrenetRecoveryScheduler(scenario.geometry, config, scheduler_state_parameters)

        def evaluate_recovery(state, steering, direction):
            callback_started = time.perf_counter()
            try:
                recovery_counts["candidates_considered"] += 1
                gate_started = time.perf_counter()
                try:
                    projection, _reason = recovery_gate(
                        state,
                        steering,
                        direction,
                        preparation.recovery_route,
                        scenario,
                        config,
                        preparation.final_goal,
                    )
                finally:
                    recovery_counts["gate_runtime_seconds"] += time.perf_counter() - gate_started
                if projection is None:
                    recovery_counts["gate_rejected"] += 1
                    return None
                recovery_counts["scheduler_candidates_received"] += 1
                decision = recovery_scheduler.consider(state, steering, direction, projection)
                if decision.quality_improved:
                    recovery_counts["candidate_quality_improvements"] += 1
                if decision.cache_hit:
                    recovery_counts["cache_hits"] += 1
                    return None
                if not decision.should_solve:
                    recovery_counts["scheduler_suppressions"] += 1
                    return None
                if recovery_viability_screen is not None:
                    recovery_counts["viability_checks"] += 1
                    viability_started = time.perf_counter()
                    try:
                        viability = recovery_viability_screen(
                            state,
                            steering,
                            projection,
                            scenario,
                            preparation.final_goal,
                            config,
                            frenet_parameters,
                        )
                    finally:
                        viability_elapsed = time.perf_counter() - viability_started
                        recovery_counts["viability_runtime_seconds"] += viability_elapsed
                    if bool(getattr(viability, "bypassed", False)):
                        recovery_counts["viability_bypasses"] += 1
                    elif not bool(getattr(viability, "viable", True)):
                        recovery_counts["viability_rejects"] += 1
                        record_recovery_failure(
                            recovery_viability_failure_aggregates,
                            recovery_viability_failure_reasons,
                            getattr(viability, "diagnostic", None),
                            viability_elapsed,
                        )
                        recovery_scheduler.record_failed_solve(decision)
                        return None
                recovery_counts["solves"] += 1
                solve_started = time.perf_counter()
                try:
                    candidate = recovery_solver(
                        state,
                        steering,
                        projection,
                        scenario,
                        preparation.final_goal,
                        config,
                        frenet_parameters,
                        candidate_id=recovery_counts["solves"],
                    )
                finally:
                    solve_elapsed = time.perf_counter() - solve_started
                    recovery_counts["solve_runtime_seconds"] += solve_elapsed
                if candidate.suffix_valid and candidate.suffix is not None:
                    recovery_counts["successes"] += 1
                    return candidate
                diagnostic = getattr(candidate, "recovery_solve_diagnostic", None)
                if diagnostic is None:
                    from .types import FrenetRecoverySolveDiagnostic

                    diagnostic = FrenetRecoverySolveDiagnostic(
                        "other",
                        str(getattr(candidate, "suffix_reason", "")) or "unreported_failure",
                        0,
                        0.0,
                    )
                record_recovery_failure(
                    recovery_failure_aggregates,
                    recovery_failure_reasons,
                    diagnostic,
                    solve_elapsed,
                )
                recovery_scheduler.record_failed_solve(decision)
                return None
            finally:
                recovery_counts["runtime_seconds"] += time.perf_counter() - callback_started

        search_kwargs["expanded_state_callback"] = evaluate_recovery
    supports_multi = callable(getattr(planner, "plan_multi", None))
    candidates = tuple(preparation.a_candidates) or (selected_a,)
    prefixes = tuple(preparation.validated_prefixes)
    if len(prefixes) != len(candidates):
        prefixes = tuple(_validated_candidate_prefix(nominal, candidate, scenario, config) for candidate in candidates)
    if supports_multi:
        roots = tuple(
            ArticulatedSearchRoot(
                state=candidate.state,
                initial_steering=candidate.steering,
                initial_cost=planner.trajectory_cost(
                    prefix.states,
                    prefix.steering,
                    prefix.travel_increments,
                    prefix.directions,
                    initial_steering=prefix.initial_steering,
                    initial_direction=(prefix.directions[0] if prefix.directions else candidate.direction),
                ),
                route_station=candidate.nominal_station,
                root_id=candidate.candidate_id,
                provenance=prefix,
            )
            for candidate, prefix in zip(candidates, prefixes)
        )
        search = planner.plan_multi(roots, b.goal, **search_kwargs)
        winning_id = getattr(search, "winning_root_id", None)
        if winning_id is None:
            winning_id = getattr(search.diagnostics, "winning_root_id", None)
        a = next(
            (candidate for candidate in candidates if candidate.candidate_id == winning_id),
            selected_a,
        )
        winning_prefix = getattr(search, "winning_root_provenance", None)
        if not isinstance(winning_prefix, MissionTrajectory):
            winning_prefix = prefixes[candidates.index(a)]
        root_initial_cost = next(
            (root.initial_cost for root in roots if root.root_id == a.candidate_id),
            0.0,
        )
    else:
        # Preserve compatibility with lightweight injected planners that only
        # implement the historical single-root API.
        winning_prefix = next(
            (prefix for candidate, prefix in zip(candidates, prefixes) if candidate.state == selected_a.state),
            _nominal_prefix(nominal, selected_a.nominal_index),
        )
        candidates = (selected_a,)
        a = selected_a
        root_initial_cost = 0.0
        search = planner.plan(
            a.state,
            b.goal,
            initial_steering=a.steering,
            **search_kwargs,
        )
    mission_validation = errors = None
    accepted = False
    rejection = search.diagnostics.failure_reason
    active_suffix = None if b.kind == "final_goal" else b.suffix
    termination_kind = getattr(search, "termination_kind", "direct_goal")
    search_succeeded = search.diagnostics.goal_reached or termination_kind == "frenet_recovery"
    if search_succeeded:
        if termination_kind == "frenet_recovery":
            recovered = search.termination_payload
            if not isinstance(recovered, RepairGoalCandidate):
                raise TypeError("recovery callback must return RepairGoalCandidate")
            b = recovered
            active_suffix = recovered.suffix
        suffix_rejoin_kinds = (
            "reverse_suffix_rejoin",
            "directional_suffix_rejoin",
        )
        if b.kind in suffix_rejoin_kinds and termination_kind != "frenet_recovery":
            if b.kind == "reverse_suffix_rejoin":
                if reverse_suffix_reseeder is None:
                    from .bidirectional import reseed_reverse_frenet_suffix

                    reverse_suffix_reseeder = reseed_reverse_frenet_suffix
                suffix_reseeder = reverse_suffix_reseeder
            else:
                if directional_suffix_reseeder is None:
                    from .directional import reseed_directional_frenet_suffix

                    directional_suffix_reseeder = reseed_directional_frenet_suffix
                suffix_reseeder = directional_suffix_reseeder
            if frenet_parameters is None:
                rejection = (
                    "actual_terminal_reverse_suffix_reseed_parameters_missing"
                    if b.kind == "reverse_suffix_rejoin"
                    else "actual_terminal_directional_suffix_reseed_parameters_missing"
                )
                active_suffix = None
            else:
                terminal_steering = search.steering_profile[-1] if search.steering_profile else a.steering
                try:
                    reseeded = suffix_reseeder(
                        search.states[-1],
                        terminal_steering,
                        scenario,
                        preparation.final_goal,
                        config,
                        frenet_parameters,
                        candidate_id=b.candidate_id,
                        route_station=b.nominal_station,
                    )
                except (TypeError, ValueError, RuntimeError) as exc:
                    label = "reverse" if b.kind == "reverse_suffix_rejoin" else "directional"
                    rejection = f"actual_terminal_{label}_suffix_reseed_failed: {exc}"
                    active_suffix = None
                else:
                    active_suffix = reseeded.suffix if reseeded.suffix_valid else None
                    if active_suffix is None:
                        rejection = reseeded.suffix_reason
        if b.kind not in suffix_rejoin_kinds or active_suffix is not None:
            splice_b_index = None if termination_kind == "frenet_recovery" else b.nominal_index
            steering, increments, directions, stationary_durations = _splice_prefix_controls(
                winning_prefix, nominal, search, splice_b_index, active_suffix
            )
            mission_validation = validate_control_mission(
                nominal.states[0],
                steering,
                increments,
                directions,
                scenario.geometry,
                scenario.collision_checker,
                initial_steering=nominal.initial_steering,
                stationary_steering_durations=stationary_durations,
                stationary_steering_rate=getattr(
                    getattr(planner, "parameters", None),
                    "stationary_steering_rate",
                    config.stationary_steering_rate,
                ),
                maximum_steering=config.maximum_steering,
                steering_limit_comparison_tolerance=config.steering_limit_comparison_tolerance,
                maximum_steering_change_per_metre=config.maximum_steering_change_per_metre,
                maximum_articulation=config.maximum_articulation,
                minimum_direction_switch_distance=config.minimum_direction_switch_distance,
                replay_tolerance=config.replay_tolerance,
                propagation_resolution=config.dense_replay_resolution,
            )
            mission_validation = replace(
                mission_validation,
                replay_disagreement=max(mission_validation.replay_disagreement, search.diagnostics.replay_disagreement),
            )
            errors, failures = _terminal_gate(
                mission_validation,
                steering,
                directions,
                preparation.final_goal,
                scenario,
                travel_increments=increments,
            )
            accepted = mission_validation.valid and not failures
            rejection = (
                ""
                if accepted
                else (
                    mission_validation.conflict.reason
                    if not mission_validation.valid and mission_validation.conflict
                    else ",".join(failures)
                )
            )
    attempt = RepairCandidateAttempt(
        a.candidate_id,
        b.candidate_id,
        a.nominal_index,
        a.nominal_station,
        b.kind,
        None if b.nominal_station is None else b.nominal_station - preparation.loss_station,
        b.nominal_index,
        b.nominal_station,
        b.goal.state,
        search,
        mission_validation,
        errors,
        accepted,
        rejection,
        search.states[-1] if search.states else None,
        search.steering_profile[-1] if search.steering_profile else a.steering,
        active_suffix,
        termination_kind,
        root_initial_cost,
        b.nominal_station if termination_kind == "frenet_recovery" else None,
        (
            max(0.0, a.nominal_station - float(b.nominal_station))
            if termination_kind == "frenet_recovery" and b.nominal_station is not None
            else 0.0
        ),
        None if mission_validation is None else mission_validation.total_travel,
        sum(search.travel_increments),
        search.diagnostics.direction_switches,
    )
    repaired = section = None
    if accepted:
        steering, increments, directions, stationary_durations = _splice_prefix_controls(
            winning_prefix,
            nominal,
            search,
            None if termination_kind == "frenet_recovery" else b.nominal_index,
            active_suffix,
        )
        repaired = build_mission_trajectory(
            "complete mission replay construction",
            mission_validation.states,
            steering,
            increments,
            directions,
            nominal.initial_steering,
            stationary_durations,
        )
        local = build_mission_trajectory(
            "state-space A-to-B construction",
            search.states,
            search.steering_profile,
            search.travel_increments,
            search.directions,
            a.steering,
            search.stationary_steering_durations,
        )
        section = RepairSection(a.candidate_id, b.candidate_id, a.nominal_index, b.nominal_index, b.kind, local)
    return FullMissionRepairResult(
        nominal,
        preparation.nominal_validation,
        preparation.nominal_goal_errors,
        False,
        preparation.nominal_rejection_reason,
        preparation.loss_station,
        candidates,
        preparation.checked_b + ((b,) if b.kind == "final_goal" else ()),
        (attempt,),
        0 if accepted else None,
        (() if section is None else (section,)),
        repaired,
        mission_validation,
        errors,
        time.perf_counter() - started,
        "" if accepted else "shared_multi_source_A_to_B_search_failed_validation",
        FrenetRecoveryStatistics(
            **recovery_counts,
            solves_by_station_bucket=(
                recovery_scheduler.solves_by_station_bucket if recovery_scheduler is not None else ()
            ),
            failure_summaries=tuple(
                FrenetRecoveryFailureSummary(category, **recovery_failure_aggregates[category])
                for category in FRENET_RECOVERY_FAILURE_CATEGORIES
            ),
            failure_reasons=tuple(sorted(recovery_failure_reasons.items())),
            viability_failure_summaries=tuple(
                FrenetRecoveryFailureSummary(
                    category,
                    **recovery_viability_failure_aggregates[category],
                )
                for category in FRENET_RECOVERY_FAILURE_CATEGORIES
            ),
            viability_failure_reasons=tuple(sorted(recovery_viability_failure_reasons.items())),
        ),
    )


def repair_full_mission(
    nominal_result,
    scenario,
    route_reference,
    *,
    parameters=None,
    final_goal=None,
    state_space_parameters=None,
    local_planner=None,
    suffix_evaluator=None,
    frenet_parameters=None,
    bidirectional_selector=None,
    reverse_suffix_reseeder=None,
    directional_suffix_reseeder=None,
    recovery_route=None,
    recovery_gate=None,
    recovery_solver=None,
) -> FullMissionRepairResult:
    preparation = prepare_full_mission_repair(
        nominal_result,
        scenario,
        parameters=parameters,
        final_goal=final_goal,
        suffix_evaluator=suffix_evaluator,
        frenet_parameters=frenet_parameters,
        bidirectional_selector=bidirectional_selector,
        recovery_route=recovery_route,
    )
    return execute_prepared_repair(
        preparation,
        scenario,
        route_reference,
        parameters=parameters,
        local_planner=local_planner,
        state_space_parameters=state_space_parameters,
        frenet_parameters=frenet_parameters,
        reverse_suffix_reseeder=reverse_suffix_reseeder,
        directional_suffix_reseeder=directional_suffix_reseeder,
        recovery_gate=recovery_gate,
        recovery_solver=recovery_solver,
    )


def _result_from_preparation(preparation, *, runtime):
    return FullMissionRepairResult(
        preparation.nominal,
        preparation.nominal_validation,
        preparation.nominal_goal_errors,
        True,
        "",
        None,
        (),
        (),
        (),
        None,
        (),
        None,
        None,
        preparation.nominal_goal_errors,
        runtime,
        "",
    )


def _default_goal(scenario) -> ArticulatedRejoinGoal:
    requested = -1 if scenario.goal_state.reverse else 1
    return ArticulatedRejoinGoal(
        scenario.goal_state,
        requested_direction=requested,
        terminal_steering=0.0,
        position_tolerance=scenario.planner_parameters.goal_position_tolerance,
        truck_yaw_tolerance=scenario.planner_parameters.goal_heading_tolerance,
        trailer_yaw_tolerance=scenario.planner_parameters.goal_heading_tolerance,
    )


def _nominal_trajectory(result) -> MissionTrajectory:
    states = tuple(result.states)
    if not states:
        reason = str(getattr(result, "failure_reason", "")).strip()
        if reason:
            raise RuntimeError(f"directional nominal infeasible — {reason}")
        raise RuntimeError("directional nominal construction failed: planner returned no states and no failure reason")
    steering = tuple(float(value) for value in result.steering)
    increments = tuple(float(value) for value in result.travel_increments)
    directions = tuple(-1 if state.reverse else 1 for state in states[1:])
    return build_mission_trajectory(
        "directional nominal construction",
        states,
        steering,
        increments,
        directions,
        0.0,
    )


def _validate(mission, scenario, config, *, expected):
    return validate_control_mission(
        mission.states[0],
        mission.steering,
        mission.travel_increments,
        mission.directions,
        scenario.geometry,
        scenario.collision_checker,
        initial_steering=mission.initial_steering,
        stationary_steering_durations=mission.stationary_steering_durations,
        stationary_steering_rate=config.stationary_steering_rate,
        maximum_steering=config.maximum_steering,
        steering_limit_comparison_tolerance=config.steering_limit_comparison_tolerance,
        maximum_steering_change_per_metre=config.maximum_steering_change_per_metre,
        maximum_articulation=config.maximum_articulation,
        minimum_direction_switch_distance=config.minimum_direction_switch_distance,
        expected_states=mission.states if expected else None,
        replay_tolerance=config.replay_tolerance,
        propagation_resolution=config.dense_replay_resolution,
    )


def _terminal_gate(
    validation,
    steering,
    directions,
    goal,
    scenario,
    *,
    travel_increments=None,
):
    if not validation.states:
        return None, ("complete_terminal_state_missing",)
    moving_directions = (
        tuple(direction for direction, distance in zip(directions, travel_increments) if distance > 0.0)
        if travel_increments is not None
        else tuple(directions)
    )
    actual_direction = moving_directions[-1] if moving_directions else (-1 if validation.states[-1].reverse else 1)
    actual_steering = steering[-1] if steering else 0.0
    if isinstance(goal, ParkingGoalRegion):
        evaluation = goal.evaluate(
            validation.states[-1],
            steering=actual_steering,
            arrival_direction=actual_direction,
            stopped=True,
            collision_checker=scenario.collision_checker,
        )
        return evaluation, evaluation.rejection_reasons
    errors = final_goal_errors(
        validation.states[-1],
        goal.state,
        scenario.geometry,
        actual_direction=actual_direction,
        requested_direction=goal.requested_direction,
        actual_steering=actual_steering,
        requested_steering=goal.terminal_steering,
    )
    failures = []
    if errors.truck_position > goal.position_tolerance + 1.0e-12:
        failures.append("terminal_truck_position")
    if errors.trailer_position > goal.position_tolerance + 1.0e-12:
        failures.append("terminal_trailer_position")
    if errors.truck_yaw > goal.truck_yaw_tolerance + 1.0e-12:
        failures.append("terminal_truck_yaw")
    if errors.trailer_yaw > goal.trailer_yaw_tolerance + 1.0e-12:
        failures.append("terminal_trailer_yaw")
    if errors.articulation > max(goal.truck_yaw_tolerance, goal.trailer_yaw_tolerance) + 1.0e-12:
        failures.append("terminal_articulation")
    if errors.direction != errors.requested_direction:
        failures.append("terminal_direction")
    if (
        goal.require_terminal_steering
        and abs(errors.steering - errors.requested_steering) > goal.steering_tolerance + 1.0e-12
    ):
        failures.append("terminal_steering")
    return errors, tuple(failures)


def _stations(increments):
    result = [0.0]
    for value in increments:
        result.append(result[-1] + value)
    return tuple(result)


def _state_gap_length(left, right, scenario):
    left_x, left_y = trailer_rear_axle_position(left, scenario.geometry)
    right_x, right_y = trailer_rear_axle_position(right, scenario.geometry)
    return math.hypot(right_x - left_x, right_y - left_y)


def _diagnostic_loss(result, default, fallback_reason):
    """Prefer the first all-candidates-dead lattice layer when present."""
    travelled = 0.0
    diagnostics = getattr(result, "diagnostics", None)
    for layer in getattr(diagnostics, "layers", ()):
        travelled += float(layer.travel_distance)
        if int(layer.retained_count) == 0:
            reasons = (
                ",".join(f"{reason}({count})" for reason, count in layer.rejection_reasons) or "no viable successors"
            )
            return (
                min(float(default), travelled),
                f"all useful Frenet candidates lost future feasibility: {reasons}",
            )
    return float(default), fallback_reason


def _one_start_candidate(nominal, stations, loss_station, config):
    target = max(0.0, loss_station - config.a_backoff)
    index = max(0, bisect.bisect_right(stations, target + 1.0e-12) - 1)
    steering = nominal.initial_steering if index == 0 else nominal.steering[index - 1]
    if (
        abs(steering) > config.maximum_steering
        and abs(steering) <= config.maximum_steering + config.steering_limit_comparison_tolerance
    ):
        steering = math.copysign(config.maximum_steering, steering)
    direction = -1 if nominal.states[index].reverse else 1
    return RepairStartCandidate(
        1, loss_station - stations[index], index, stations[index], nominal.states[index], steering, direction
    )


def _nominal_suffix(nominal, index):
    return build_mission_trajectory(
        "nominal suffix slicing",
        nominal.states[index:],
        nominal.steering[index:],
        nominal.travel_increments[index:],
        nominal.directions[index:],
        nominal.initial_steering if index == 0 else nominal.steering[index - 1],
    )


def _nominal_prefix(nominal, index):
    return build_mission_trajectory(
        "nominal prefix slicing",
        nominal.states[: index + 1],
        nominal.steering[:index],
        nominal.travel_increments[:index],
        nominal.directions[:index],
        nominal.initial_steering,
    )


def _validated_candidate_prefix(nominal, candidate, scenario, config):
    prefix = _nominal_prefix(nominal, candidate.nominal_index)
    validation = _validate(prefix, scenario, config, expected=True)
    if not validation.valid:
        reason = (
            validation.conflict.reason if validation.conflict is not None else "candidate Frenet prefix replay failed"
        )
        raise RuntimeError(f"A candidate {candidate.candidate_id} prefix invalid: {reason}")
    if prefix.states[-1] != candidate.state:
        raise RuntimeError(f"A candidate {candidate.candidate_id} prefix provenance mismatch")
    return prefix


def _empty_suffix(state):
    return build_mission_trajectory("empty final-goal suffix construction", (state,), (), (), (), 0.0)


def _evaluate_stored_suffix(candidate, suffix, scenario, config, final_goal):
    validation = _validate(suffix, scenario, config, expected=True)
    errors, failures = _terminal_gate(
        validation,
        suffix.steering,
        suffix.directions,
        final_goal,
        scenario,
        travel_increments=suffix.travel_increments,
    )
    reserve_ok = (
        validation.minimum_clearance is None
        or validation.minimum_clearance + 1.0e-12 >= config.suffix_minimum_clearance_reserve
    )
    valid = validation.valid and not failures and reserve_ok
    if not validation.valid:
        reason = validation.conflict.reason if validation.conflict else "suffix_physical_replay_failed"
    elif failures:
        reason = ",".join(failures)
    elif not reserve_ok:
        reason = "suffix_clearance_reserve"
    else:
        reason = "dense replay and complete terminal contract valid"
    return replace(
        candidate,
        suffix_valid=valid,
        suffix_reason=reason,
        suffix_minimum_clearance=validation.minimum_clearance,
        suffix=suffix if valid else None,
    )


def _assert_pre_search_contract(preparation, config):
    a, b = preparation.selected_a, preparation.selected_b
    assert a is not None and b is not None
    assert preparation.nominal.states[a.nominal_index] == a.state
    expected_steering = (
        preparation.nominal.initial_steering
        if a.nominal_index == 0
        else preparation.nominal.steering[a.nominal_index - 1]
    )
    assert abs(expected_steering - a.steering) <= config.steering_limit_comparison_tolerance + 1.0e-12
    assert a.direction in (-1, 1)
    assert a.direction == (-1 if a.state.reverse else 1)
    assert b.goal.requested_direction in (-1, 1)
    assert b.goal.position_tolerance > 0.0
    assert b.goal.truck_yaw_tolerance > 0.0
    assert b.goal.trailer_yaw_tolerance > 0.0
    if b.kind in (
        "nominal_rejoin",
        "reverse_suffix_rejoin",
        "directional_suffix_rejoin",
    ):
        assert b.suffix_valid and b.suffix is not None
    if b.kind == "reverse_suffix_rejoin":
        assert b.goal.requested_direction == -1
        assert b.goal.state.reverse
        assert b.suffix.states[0] == b.goal.state
    if b.kind == "directional_suffix_rejoin":
        assert b.goal.state.reverse == (b.goal.requested_direction < 0)
        assert b.suffix.states[0] == b.goal.state
        assert all(direction == b.goal.requested_direction for direction in b.suffix.directions)


def _goal_candidates(nominal, stations, problem_station, config, final_goal):
    result = []
    previous = -1
    for offset, index in zip(
        config.b_offsets,
        _candidate_indices(stations, problem_station, config.b_offsets),
    ):
        if index <= previous or stations[index] <= problem_station + 1.0e-12:
            continue
        previous = index
        outgoing = nominal.steering[index] if index < len(nominal.steering) else nominal.steering[-1]
        direction = nominal.directions[index] if index < len(nominal.directions) else nominal.directions[-1]
        distance = (
            nominal.travel_increments[index]
            if index < len(nominal.travel_increments)
            else nominal.travel_increments[-1]
        )
        result.append(
            RepairGoalCandidate(
                len(result) + 1,
                "nominal_rejoin",
                index,
                stations[index],
                ArticulatedRejoinGoal(
                    nominal.states[index],
                    requested_direction=direction,
                    terminal_steering=outgoing,
                    steering_tolerance=(config.maximum_steering_change_per_metre * distance),
                ),
            )
        )
    result.append(
        RepairGoalCandidate(
            len(result) + 1,
            "final_goal",
            None,
            None,
            final_goal,
        )
    )
    return tuple(result)


def _candidate_indices(stations, failure_station, offsets):
    indices = []
    previous = -1
    for offset in offsets:
        target = failure_station + offset
        index = min(len(stations) - 1, bisect.bisect_left(stations, target - 1.0e-12))
        if index <= previous:
            index = min(len(stations) - 1, previous + 1)
        indices.append(index)
        previous = index
    return tuple(indices)


def _splice_controls(nominal, search, a_index, b_index, suffix=None):
    search_stationary_durations = getattr(
        search,
        "stationary_steering_durations",
        (0.0,) * len(search.travel_increments),
    )
    if suffix is not None and b_index is None:
        return (
            nominal.steering[:a_index] + search.steering_profile + suffix.steering,
            nominal.travel_increments[:a_index] + search.travel_increments + suffix.travel_increments,
            nominal.directions[:a_index] + search.directions + suffix.directions,
            nominal.stationary_steering_durations[:a_index]
            + search_stationary_durations
            + suffix.stationary_steering_durations,
        )
    suffix_index = len(nominal.steering) if b_index is None else b_index
    steering = nominal.steering[:a_index] + search.steering_profile + nominal.steering[suffix_index:]
    increments = (
        nominal.travel_increments[:a_index] + search.travel_increments + nominal.travel_increments[suffix_index:]
    )
    directions = nominal.directions[:a_index] + search.directions + nominal.directions[suffix_index:]
    stationary_durations = (
        nominal.stationary_steering_durations[:a_index]
        + search_stationary_durations
        + nominal.stationary_steering_durations[suffix_index:]
    )
    return steering, increments, directions, stationary_durations


def _splice_prefix_controls(prefix, nominal, search, b_index, suffix=None):
    """Splice using the exact validated prefix carried by the winning root."""

    if suffix is not None and b_index is None:
        return (
            prefix.steering + search.steering_profile + suffix.steering,
            prefix.travel_increments + search.travel_increments + suffix.travel_increments,
            prefix.directions + search.directions + suffix.directions,
            prefix.stationary_steering_durations
            + search.stationary_steering_durations
            + suffix.stationary_steering_durations,
        )
    suffix_index = len(nominal.steering) if b_index is None else b_index
    return (
        prefix.steering + search.steering_profile + nominal.steering[suffix_index:],
        prefix.travel_increments + search.travel_increments + nominal.travel_increments[suffix_index:],
        prefix.directions + search.directions + nominal.directions[suffix_index:],
        prefix.stationary_steering_durations
        + search.stationary_steering_durations
        + nominal.stationary_steering_durations[suffix_index:],
    )


__all__ = [
    "execute_prepared_repair",
    "prepare_full_mission_repair",
    "repair_full_mission",
]
