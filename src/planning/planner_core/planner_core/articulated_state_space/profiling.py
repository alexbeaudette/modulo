"""Low-overhead opt-in profiling for articulated OPEN-list search."""

from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager

from .types import ArticulatedSearchProfile


PROFILE_PHASES = (
    "dense_kinematic_rollout",
    "truck_trailer_collision",
    "reeds_shepp_heuristic",
    "dijkstra_heuristic",
    "state_discretization_closed_lookup",
    "open_heap_operations",
    "node_trajectory_allocation_copying",
    "numerical_articulation_checks",
    "edge_cost",
    "semantic_cost",
    "goal_checks",
    "trace_and_retained_diagnostics",
    "obstacle_heuristic_build",
    "other_rollout_overhead",
)


class ArticulatedSearchProfiler:
    """Mutable collector kept outside all search cost and ordering decisions."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.timings = {name: 0.0 for name in PROFILE_PHASES}
        self.counters = Counter()
        self.rejections = Counter()

    @contextmanager
    def measure(self, phase: str):
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            self.timings[phase] = self.timings.get(phase, 0.0) + (
                time.perf_counter() - started
            )

    def add_time(self, phase: str, seconds: float) -> None:
        if self.enabled:
            self.timings[phase] = self.timings.get(phase, 0.0) + max(
                0.0, float(seconds)
            )

    def increment(self, name: str, amount: int = 1) -> None:
        if self.enabled:
            self.counters[name] += int(amount)

    def reject(self, reason: str, amount: int = 1) -> None:
        if self.enabled:
            self.rejections[str(reason) or "unspecified"] += int(amount)

    def summary(self) -> ArticulatedSearchProfile:
        return ArticulatedSearchProfile(
            enabled=self.enabled,
            timings=tuple((name, self.timings.get(name, 0.0)) for name in PROFILE_PHASES),
            counters=tuple(sorted(self.counters.items())),
            hard_rejections=tuple(sorted(self.rejections.items())),
        )


__all__ = ["ArticulatedSearchProfiler", "PROFILE_PHASES"]
