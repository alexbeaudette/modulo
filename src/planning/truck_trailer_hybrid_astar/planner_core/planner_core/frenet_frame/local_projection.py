"""Cached local-window projection against a validated Frenet reference."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .coordinate_transform import project_point_to_reference
from .reference import FrenetReference


@dataclass(frozen=True)
class LocalProjectionResult:
    x: float
    y: float
    station: float
    segment_index: int
    fraction: float
    used_full_fallback: bool

    def as_legacy_tuple(self) -> tuple[float, float, float, int, float]:
        return self.x, self.y, self.station, self.segment_index, self.fraction


class FrenetProjectionCache:
    """Precompute segment geometry and track local projection indices."""

    def __init__(self, reference: FrenetReference):
        if not isinstance(reference, FrenetReference):
            raise TypeError("reference must be FrenetReference")
        self.reference = reference
        self.dx = np.diff(reference.x2)
        self.dy = np.diff(reference.y2)
        self.length_squared = self.dx * self.dx + self.dy * self.dy
        if np.any(self.length_squared <= 0.0):
            raise ValueError("reference contains a zero-length segment")
        self.truck_x = reference.x1 if reference.x1 is not None else reference.x2
        self.truck_y = reference.y1 if reference.y1 is not None else reference.y2
        self.truck_dx = np.diff(self.truck_x)
        self.truck_dy = np.diff(self.truck_y)
        self.truck_length_squared = self.truck_dx * self.truck_dx + self.truck_dy * self.truck_dy
        if np.any(self.truck_length_squared <= 0.0):
            raise ValueError("truck reference contains a zero-length segment")

    def project(
        self,
        x: float,
        y: float,
        *,
        hint_segment: int | None = None,
        window_segments: int = 12,
        fallback_to_full: bool = True,
    ) -> LocalProjectionResult:
        """Project locally, falling back whenever a boundary may hide the best edge."""

        if hint_segment is None:
            values = project_point_to_reference(x, y, self.reference)
            return LocalProjectionResult(*values, used_full_fallback=True)
        if (
            isinstance(window_segments, bool)
            or not isinstance(window_segments, int)
            or window_segments < 1
        ):
            raise ValueError("window_segments must be a positive integer")
        count = len(self.dx)
        hint = min(count - 1, max(0, int(hint_segment)))
        left = max(0, hint - window_segments)
        right = min(count, hint + window_segments + 1)
        query_dx = float(x) - self.reference.x2[left:right]
        query_dy = float(y) - self.reference.y2[left:right]
        fractions = np.clip(
            (
                query_dx * self.dx[left:right]
                + query_dy * self.dy[left:right]
            )
            / self.length_squared[left:right],
            0.0,
            1.0,
        )
        projected_x = (
            self.reference.x2[left:right] + fractions * self.dx[left:right]
        )
        projected_y = (
            self.reference.y2[left:right] + fractions * self.dy[left:right]
        )
        distances_squared = (
            (float(x) - projected_x) ** 2 + (float(y) - projected_y) ** 2
        )
        local_index = int(np.argmin(distances_squared))
        segment_index = left + local_index
        touches_truncated_boundary = (
            (segment_index == left and left > 0)
            or (segment_index == right - 1 and right < count)
        )
        if fallback_to_full and touches_truncated_boundary:
            values = project_point_to_reference(x, y, self.reference)
            return LocalProjectionResult(*values, used_full_fallback=True)
        fraction = float(fractions[local_index])
        station = float(
            self.reference.station[segment_index]
            + fraction
            * (
                self.reference.station[segment_index + 1]
                - self.reference.station[segment_index]
            )
        )
        values = (
            float(projected_x[local_index]),
            float(projected_y[local_index]),
            station,
            segment_index,
            fraction,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("local reference projection is nonfinite")
        return LocalProjectionResult(*values, used_full_fallback=False)

    def project_truck(
        self,
        x: float,
        y: float,
        *,
        hint_segment: int | None = None,
        window_segments: int = 12,
        fallback_to_full: bool = True,
    ) -> LocalProjectionResult:
        """Project on the guide truck trace, or the trailer trace when unguided."""

        if self.reference.x1 is None:
            return self.project(
                x,
                y,
                hint_segment=hint_segment,
                window_segments=window_segments,
                fallback_to_full=fallback_to_full,
            )
        if hint_segment is None:
            values = project_point_to_reference(
                x, y, self.reference, use_truck_trace=True
            )
            return LocalProjectionResult(*values, used_full_fallback=True)
        if (
            isinstance(window_segments, bool)
            or not isinstance(window_segments, int)
            or window_segments < 1
        ):
            raise ValueError("window_segments must be a positive integer")
        count = len(self.truck_dx)
        hint = min(count - 1, max(0, int(hint_segment)))
        left = max(0, hint - window_segments)
        right = min(count, hint + window_segments + 1)
        query_dx = float(x) - self.truck_x[left:right]
        query_dy = float(y) - self.truck_y[left:right]
        fractions = np.clip(
            (
                query_dx * self.truck_dx[left:right]
                + query_dy * self.truck_dy[left:right]
            )
            / self.truck_length_squared[left:right],
            0.0,
            1.0,
        )
        projected_x = self.truck_x[left:right] + fractions * self.truck_dx[left:right]
        projected_y = self.truck_y[left:right] + fractions * self.truck_dy[left:right]
        distances_squared = (float(x) - projected_x) ** 2 + (float(y) - projected_y) ** 2
        local_index = int(np.argmin(distances_squared))
        segment_index = left + local_index
        touches_boundary = (
            (segment_index == left and left > 0)
            or (segment_index == right - 1 and right < count)
        )
        if fallback_to_full and touches_boundary:
            values = project_point_to_reference(
                x, y, self.reference, use_truck_trace=True
            )
            return LocalProjectionResult(*values, used_full_fallback=True)
        fraction = float(fractions[local_index])
        station = float(
            self.reference.station[segment_index]
            + fraction
            * (self.reference.station[segment_index + 1] - self.reference.station[segment_index])
        )
        values = (
            float(projected_x[local_index]),
            float(projected_y[local_index]),
            station,
            segment_index,
            fraction,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("local truck reference projection is nonfinite")
        return LocalProjectionResult(*values, used_full_fallback=False)


def project_point_to_reference_local(
    x: float,
    y: float,
    cache: FrenetProjectionCache,
    *,
    hint_segment: int | None = None,
    window_segments: int = 12,
    fallback_to_full: bool = True,
) -> LocalProjectionResult:
    return cache.project(
        x,
        y,
        hint_segment=hint_segment,
        window_segments=window_segments,
        fallback_to_full=fallback_to_full,
    )


__all__ = [
    "FrenetProjectionCache",
    "LocalProjectionResult",
    "project_point_to_reference_local",
]
