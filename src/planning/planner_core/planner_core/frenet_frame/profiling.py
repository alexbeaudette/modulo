"""Low-overhead opt-in profiling for the standalone Frenet planner."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from statistics import median


PROFILE_PHASES = (
    "reference",
    "projection",
    "propagation",
    "numerical_and_articulation",
    "collision",
    "edge_cost",
    "diversity_pruning",
    "terminal_selection",
    "path_reconstruction",
    "diagnostics",
)


@dataclass(frozen=True)
class FrenetProfileSummary:
    """Accumulated wall-clock measurements for one planner invocation."""

    enabled: bool
    timings: tuple[tuple[str, float], ...]
    counts: tuple[tuple[str, int], ...]

    def seconds(self, phase: str) -> float:
        return dict(self.timings).get(phase, 0.0)


class FrenetProfiler:
    """Mutable timing collector deliberately kept outside search ordering."""

    def __init__(self, enabled: bool = False):
        self.enabled = bool(enabled)
        self._timings = {name: 0.0 for name in PROFILE_PHASES}
        self._counts = {name: 0 for name in PROFILE_PHASES}

    @contextmanager
    def measure(self, phase: str):
        if phase not in self._timings:
            self._timings[phase] = 0.0
            self._counts[phase] = 0
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            self._timings[phase] += time.perf_counter() - started
            self._counts[phase] += 1

    def summary(self) -> FrenetProfileSummary:
        names = tuple(PROFILE_PHASES) + tuple(
            sorted(set(self._timings).difference(PROFILE_PHASES))
        )
        return FrenetProfileSummary(
            enabled=self.enabled,
            timings=tuple((name, self._timings[name]) for name in names),
            counts=tuple((name, self._counts[name]) for name in names),
        )

    def add_time(self, phase: str, seconds: float) -> None:
        if not self.enabled:
            return
        if phase not in self._timings:
            self._timings[phase] = 0.0
            self._counts[phase] = 0
        self._timings[phase] += max(0.0, float(seconds))
        self._counts[phase] += 1


def median_profile(
    summaries: tuple[FrenetProfileSummary, ...] | list[FrenetProfileSummary],
) -> FrenetProfileSummary:
    """Return phase-wise medians for repeated identical runs."""

    if not summaries:
        raise ValueError("at least one profile summary is required")
    names = sorted({name for item in summaries for name, _ in item.timings})
    return FrenetProfileSummary(
        enabled=any(item.enabled for item in summaries),
        timings=tuple(
            (name, median(item.seconds(name) for item in summaries)) for name in names
        ),
        counts=tuple(
            (
                name,
                int(
                    median(
                        dict(item.counts).get(name, 0)
                        for item in summaries
                    )
                ),
            )
            for name in names
        ),
    )


__all__ = [
    "FrenetProfiler",
    "FrenetProfileSummary",
    "PROFILE_PHASES",
    "median_profile",
]
