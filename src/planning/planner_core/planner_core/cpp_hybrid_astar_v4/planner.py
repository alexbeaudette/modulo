"""C++ Hybrid A* V4: V3 native search with goal-side entry-pose gating."""

from __future__ import annotations

import math
from dataclasses import replace

from planner_core.cpp_hybrid_astar_v2.planner import CppHybridAStarV2MissionPlanner

from .config import CppHybridAStarV4Config
from .scheduler import EntryPoseConnectorScheduler


class CppHybridAStarV4MissionPlanner(CppHybridAStarV2MissionPlanner):
    """Attempt parking manoeuvres only from states near a goal-side exit."""

    def __init__(self, geometry, collision_checker, *, configuration=None, library_path=None):
        configuration = configuration or CppHybridAStarV4Config()
        if not isinstance(configuration, CppHybridAStarV4Config):
            raise TypeError("configuration must be CppHybridAStarV4Config")
        super().__init__(
            geometry,
            collision_checker,
            configuration=configuration,
            library_path=library_path,
        )
        self.last_scheduler: EntryPoseConnectorScheduler | None = None
        # Optional flat per-cell extra cost per metre (costmap order), e.g.
        # costs.yard_spot_traversal_cost(); None disables it.
        self.traversal_cost = None

    def _create_local_scheduler(self, goal):
        self.last_scheduler = EntryPoseConnectorScheduler(
            goal, self.geometry, self.collision_checker, self.configuration,
            traversal_cost=self.traversal_cost, native=self.native,
        )
        return self.last_scheduler

    def _native_plan_options(self, local_scheduler):
        gate = self.configuration.entry_gate
        options = {}
        if self.traversal_cost is not None and gate.empty_spot_cost_per_metre > 0.0:
            options["traversal_cost"] = self.traversal_cost
        if gate.clearance_gap_m > 0.0 and gate.clearance_gap_weight > 0.0:
            options["clearance_gap_m"] = gate.clearance_gap_m
            options["clearance_gap_weight"] = gate.clearance_gap_weight
        if local_scheduler is None or not local_scheduler.guidance:
            return options
        turn_radius = 0.0
        if gate.guidance_turn_radius_wheelbases > 0.0:
            turn_radius = max(
                gate.guidance_turn_radius_wheelbases * self.geometry.trailer_wheelbase,
                self.geometry.truck_wheelbase
                / math.tan(self.configuration.fallback.maximum_steering_rad),
            )
        return {
            **options,
            "guidance_turn_radius_m": turn_radius,
            "guidance_cell_m": gate.guidance_cell_m,
            "guidance_poses": tuple(
                (pose.x, pose.y, pose.yaw, pose.cost_to_goal_m)
                for pose in local_scheduler.guidance
            ),
            "guidance_yaw_weight_m": self.configuration.entry_gate.guidance_yaw_weight_m,
            "guidance_heuristic_weight": (
                self.configuration.entry_gate.guidance_heuristic_weight
            ),
        }

    def _check_traversal_cost(self):
        # The scheduler reads the cost grid before the native request is
        # built, so check it here with the native binding's rules.
        if self.traversal_cost is None:
            return
        import numpy as np

        grid = self.collision_checker.grid
        cost = np.asarray(self.traversal_cost, dtype=np.float32).ravel()
        if cost.size != grid.width * grid.height:
            raise ValueError("traversal_cost must have one value per grid cell")
        if not np.all(np.isfinite(cost)) or np.any(cost < 0.0):
            raise ValueError("traversal_cost must be finite and nonnegative")

    def plan(self, start, goal, **kwargs):
        self._check_traversal_cost()
        if self.configuration.entry_gate.flexible_goal:
            from .goals import FlexibleParkingGoalRegion

            goal = FlexibleParkingGoalRegion.from_goal(goal)
        self.last_scheduler = None
        result = super().plan(start, goal, **kwargs)
        scheduler = self.last_scheduler
        if scheduler is None:
            return result
        counters = dict(result.search_counters)
        counters.update(scheduler.stats)
        counters["v4_exit_library_valid_1"] = len(scheduler.library.exits.get(1, ()))
        counters["v4_exit_library_valid_3"] = len(scheduler.library.exits.get(3, ()))
        counters["v4_exit_library_build_ms"] = int(
            1000.0 * scheduler.library.build_seconds
        )
        counters["v4_solver_ms"] = int(1000.0 * scheduler.spent_seconds)
        counters["v4_guidance_poses"] = len(scheduler.guidance)
        counters["v4_escapes_planned"] = len(scheduler.escape_records)
        counters["v4_escapes_succeeded"] = sum(record.success for record in scheduler.escape_records)
        counters["v4_latch_points"] = len(scheduler.latches)
        counters["v4_escape_ms"] = int(1000.0 * scheduler.escape_seconds)
        return replace(result, search_counters=counters)


__all__ = ["CppHybridAStarV4MissionPlanner"]
