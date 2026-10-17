"""Optional non-binding road-corridor costs for Frenet lattice planning."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SoftCorridorSample:
    """Station-varying lateral landmarks relative to the global reference."""

    station: float
    preferred_lateral: float = 0.0
    centreline_lateral: float = 0.0
    left_edge_lateral: float = math.inf
    right_edge_lateral: float = -math.inf
    opposing_lane_side: int = 0

    def __post_init__(self) -> None:
        finite = (self.station, self.preferred_lateral, self.centreline_lateral)
        if not all(math.isfinite(value) for value in finite):
            raise ValueError("soft-corridor station and centre offsets must be finite")
        if self.left_edge_lateral <= self.right_edge_lateral:
            raise ValueError("left corridor edge must be left of the right edge")
        if math.isnan(self.left_edge_lateral) or math.isnan(
            self.right_edge_lateral
        ):
            raise ValueError("soft-corridor edges must not be NaN")
        if self.opposing_lane_side not in (-1, 0, 1):
            raise ValueError("opposing_lane_side must be -1, 0, or 1")


@dataclass(frozen=True)
class SoftCorridorCosts:
    preferred_lane_centre: float = 0.0
    centreline_crossing: float = 0.0
    opposing_lane: float = 0.0
    edge_proximity: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.preferred_lane_centre
            + self.centreline_crossing
            + self.opposing_lane
            + self.edge_proximity
        )


@dataclass(frozen=True)
class SoftRoadCorridor:
    """Piecewise-linear soft corridor; it never changes collision validity."""

    samples: tuple[SoftCorridorSample, ...]
    preferred_lane_centre_weight: float = 0.0
    centreline_crossing_weight: float = 0.0
    opposing_lane_weight: float = 0.0
    edge_proximity_weight: float = 0.0
    edge_influence_distance: float = 1.0

    def __post_init__(self) -> None:
        if len(self.samples) < 2:
            raise ValueError("soft corridor requires at least two samples")
        if any(
            right.station <= left.station
            for left, right in zip(self.samples[:-1], self.samples[1:])
        ):
            raise ValueError("soft-corridor station must strictly increase")
        for name in (
            "preferred_lane_centre_weight",
            "centreline_crossing_weight",
            "opposing_lane_weight",
            "edge_proximity_weight",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            not math.isfinite(self.edge_influence_distance)
            or self.edge_influence_distance <= 0.0
        ):
            raise ValueError("edge_influence_distance must be finite and positive")

    def landmarks(self, station: float) -> SoftCorridorSample:
        requested = min(
            self.samples[-1].station, max(self.samples[0].station, float(station))
        )
        stations = np.asarray([item.station for item in self.samples])
        right = min(
            len(self.samples) - 1,
            max(1, int(np.searchsorted(stations, requested, side="right"))),
        )
        left = right - 1
        span = self.samples[right].station - self.samples[left].station
        fraction = (requested - self.samples[left].station) / span

        def interpolate(attribute: str) -> float:
            a = float(getattr(self.samples[left], attribute))
            b = float(getattr(self.samples[right], attribute))
            if math.isinf(a) and math.isinf(b) and (a > 0) == (b > 0):
                return a
            return a + fraction * (b - a)

        side = (
            self.samples[left].opposing_lane_side
            if fraction < 0.5
            else self.samples[right].opposing_lane_side
        )
        return SoftCorridorSample(
            station=requested,
            preferred_lateral=interpolate("preferred_lateral"),
            centreline_lateral=interpolate("centreline_lateral"),
            left_edge_lateral=interpolate("left_edge_lateral"),
            right_edge_lateral=interpolate("right_edge_lateral"),
            opposing_lane_side=side,
        )

    def integrated_cost(
        self, metrics: tuple[object, ...], increments: tuple[float, ...]
    ) -> SoftCorridorCosts:
        if not increments or len(metrics) != len(increments) + 1:
            return SoftCorridorCosts()
        preferred: list[float] = []
        opposing: list[float] = []
        edge: list[float] = []
        centre_offsets: list[float] = []
        for metric in metrics:
            lateral = float(getattr(metric, "trailer_lateral_error"))
            marks = self.landmarks(float(getattr(metric, "trailer_station")))
            preferred.append(abs(lateral - marks.preferred_lateral))
            centre_offset = lateral - marks.centreline_lateral
            centre_offsets.append(centre_offset)
            opposing.append(
                max(0.0, marks.opposing_lane_side * centre_offset)
                if marks.opposing_lane_side
                else 0.0
            )
            clearance = min(
                marks.left_edge_lateral - lateral,
                lateral - marks.right_edge_lateral,
            )
            edge.append(
                max(0.0, self.edge_influence_distance - clearance)
                / self.edge_influence_distance
            )

        def integrate(values: list[float]) -> float:
            return sum(
                0.5 * (values[index] + values[index + 1]) * increments[index]
                for index in range(len(increments))
            )

        crossing_count = sum(
            1
            for left, right in zip(centre_offsets[:-1], centre_offsets[1:])
            if left * right < 0.0
        )
        return SoftCorridorCosts(
            preferred_lane_centre=self.preferred_lane_centre_weight
            * integrate(preferred),
            centreline_crossing=self.centreline_crossing_weight * crossing_count,
            opposing_lane=self.opposing_lane_weight * integrate(opposing),
            edge_proximity=self.edge_proximity_weight * integrate(edge),
        )


__all__ = ["SoftCorridorCosts", "SoftCorridorSample", "SoftRoadCorridor"]
