"""V4's continuous search-and-connect policy for V5 parallel bays.

The native search remains coupled to the goal-side connector: promising
expanded states are offered to the connector while search continues.  V5
still owns the physical limits and performs its authoritative final replay.
"""

from __future__ import annotations

from dataclasses import replace

from planner_core.cpp_hybrid_astar_v2.config import CollisionConfig
from planner_core.cpp_hybrid_astar_v4.config import (
    CppHybridAStarV4Config,
    V2_VARIANT_IDS,
    v4_native_callback_config,
)
from planner_core.cpp_hybrid_astar_v4.costs import parking_spot_traversal_cost
from planner_core.cpp_hybrid_astar_v4.planner import CppHybridAStarV4MissionPlanner


def is_parallel_target(circulation) -> bool:
    return circulation is not None and any(
        space.space_id == circulation.target_space_id
        and space.family in {"parallel", "staging_parallel"}
        for space in circulation.spaces
    )


def _configuration(v5, checker, remaining_seconds: float, wall_seconds: float | None = None) -> CppHybridAStarV4Config:
    defaults = CppHybridAStarV4Config()
    total = max(0.1, float(remaining_seconds))
    # Optional earlier stop: budget splits stay those of ``total``; only the wall limit shrinks.
    wall = total if wall_seconds is None else max(0.1, min(total, float(wall_seconds)))
    callback = min(45.0, 0.4 * total)
    reserved = min(6.0, 0.2 * total)
    solver = min(30.0, 0.25 * total)
    per_attempt = min(5.0, 0.25 * total)
    if wall < total:
        # V4 requires connector + reserved search to fit in the (shorter) wall limit.
        callback = min(callback, max(0.1, wall - reserved))
    fallback = replace(
        defaults.fallback,
        propagation=replace(
            defaults.fallback.propagation,
            resolution_m=v5.replay.dense_replay_resolution,
        ),
        collision=CollisionConfig(
            cascade_enabled=defaults.fallback.collision.cascade_enabled,
            body_sample_resolution_m=checker.config.body_sample_resolution,
            obstacle_threshold=checker.config.obstacle_threshold,
        ),
        budgets=replace(
            defaults.fallback.budgets,
            maximum_expansions=v5.stages.parallel_maximum_expansions,
            wall_time_seconds=wall,
        ),
        maximum_steering_rad=v5.replay.maximum_steering,
        maximum_articulation_rad=v5.replay.maximum_articulation,
    )
    return replace(
        defaults,
        budgets=replace(defaults.budgets, total_seconds=wall),
        fallback=fallback,
        local_connectors=v4_native_callback_config(
            callback_seconds=callback,
            per_attempt_seconds=per_attempt,
            reserved_search_seconds=reserved,
        ),
        shooting=replace(
            defaults.shooting,
            maneuver_variant_ids=V2_VARIANT_IDS,
            seed_policy="geometry",
            samples_per_segment=8,
            maximum_function_evaluations=30,
        ),
        entry_gate=replace(
            defaults.entry_gate,
            solver_cumulative_seconds=solver,
            flexible_goal=True,
            # Build validated goal-out routes and expose latch points to the
            # search.  This is decisive for an adjacent occupied parallel bay:
            # the search can join a safe exit without rediscovering the tight
            # final manoeuvre from scratch.
            escape_enabled=True,
        ),
        validation_step_m=min(defaults.validation_step_m, v5.replay.dense_replay_resolution),
    )


def run_parallel_policy(start, goal, geometry, checker, circulation, v5, *,
                        initial_steering=0.0, initial_distance_since_switch=None,
                        remaining_seconds: float, cancel_requested=None,
                        progress_callback=None, wall_seconds: float | None = None):
    """Run V4's coupled search under V5's limits and collision checker.

    ``wall_seconds`` stops the search earlier without changing its budget split.
    """

    config = _configuration(v5, checker, remaining_seconds, wall_seconds)
    planner = CppHybridAStarV4MissionPlanner(
        geometry, checker, configuration=config,
    )
    target = circulation.target_space_id
    polygons = [space.polygon for space in circulation.spaces if space.space_id != target]
    excluded = [space.polygon for space in circulation.spaces if space.space_id == target]
    planner.traversal_cost = parking_spot_traversal_cost(
        checker.grid,
        polygons,
        config.entry_gate.empty_spot_cost_per_metre,
        minimum_lane_width_m=max(geometry.truck_width, geometry.trailer_width),
        exclude_polygons=excluded,
    )
    return planner.plan(
        start,
        goal,
        initial_steering=initial_steering,
        initial_distance_since_switch=initial_distance_since_switch,
        cancel_requested=cancel_requested,
        progress_callback=progress_callback,
    )


__all__ = ["is_parallel_target", "run_parallel_policy"]
