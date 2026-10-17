"""Body-aware selected-path diagnostics; no online validity or cost decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..common import PlannerGeometry, PlannerState, trailer_rear_axle_position
from .local_projection import FrenetProjectionCache
from .reference import FrenetReference, sample_reference_at_station


@dataclass(frozen=True)
class BodySweepDiagnostics:
    maximum_left_displacement: float
    maximum_right_displacement: float
    total_swept_width: float
    maximum_tractor_cut_out: float
    maximum_trailer_cut_in: float
    integrated_truck_rear_axle_lateral_error: float
    integrated_trailer_rear_axle_lateral_error: float
    maximum_truck_lateral_error: float
    maximum_trailer_lateral_error: float


def calculate_body_sweep_diagnostics(
    states: tuple[PlannerState, ...] | list[PlannerState],
    travel_increments: tuple[float, ...] | list[float],
    geometry: PlannerGeometry,
    reference: FrenetReference,
    *,
    projection_window_segments: int = 12,
) -> BodySweepDiagnostics:
    """Measure physical body displacement relative to the reference.

    Collision margin is intentionally excluded: these are body dimensions,
    not clearance or collision-validity estimates.
    """

    state_values = tuple(states)
    increments = tuple(float(value) for value in travel_increments)
    if not state_values or len(increments) != len(state_values) - 1:
        raise ValueError("states must contain exactly one more item than increments")
    cache = FrenetProjectionCache(reference)
    all_lateral: list[float] = []
    truck_axle: list[float] = []
    trailer_axle: list[float] = []
    tractor_cut_out: list[float] = []
    trailer_cut_in: list[float] = []
    truck_hint = trailer_hint = None
    for state in state_values:
        x2, y2 = trailer_rear_axle_position(state, geometry)
        truck_projection = cache.project(
            state.x1,
            state.y1,
            hint_segment=truck_hint,
            window_segments=projection_window_segments,
        )
        trailer_projection = cache.project(
            x2,
            y2,
            hint_segment=trailer_hint,
            window_segments=projection_window_segments,
        )
        truck_hint = truck_projection.segment_index
        trailer_hint = trailer_projection.segment_index
        truck_d = _signed_lateral(state.x1, state.y1, truck_projection, reference)
        trailer_d = _signed_lateral(x2, y2, trailer_projection, reference)
        truck_axle.append(truck_d)
        trailer_axle.append(trailer_d)
        truck_body = _rectangle_points(
            state.x1,
            state.y1,
            state.psi1,
            geometry.truck_wheelbase + geometry.truck_front_overhang,
            geometry.truck_rear_overhang,
            geometry.truck_width,
        )
        trailer_body = _rectangle_points(
            x2,
            y2,
            state.psi2,
            geometry.trailer_wheelbase + geometry.trailer_front_overhang,
            geometry.trailer_rear_overhang,
            geometry.trailer_width,
        )
        truck_lateral = _project_points(
            truck_body, cache, reference, truck_hint, projection_window_segments
        )
        trailer_lateral = _project_points(
            trailer_body, cache, reference, trailer_hint, projection_window_segments
        )
        all_lateral.extend(truck_lateral)
        all_lateral.extend(trailer_lateral)
        curvature = sample_reference_at_station(
            trailer_projection.station, reference
        ).curvature
        if abs(curvature) <= 1.0e-9:
            tractor_cut_out.append(0.0)
            trailer_cut_in.append(0.0)
        else:
            turn_sign = 1.0 if curvature > 0.0 else -1.0
            tractor_cut_out.append(
                max(0.0, max(-turn_sign * value for value in truck_lateral))
            )
            trailer_cut_in.append(
                max(0.0, max(turn_sign * value for value in trailer_lateral))
            )

    def integrated(values: list[float]) -> float:
        return sum(
            0.5 * (abs(values[i]) + abs(values[i + 1])) * increments[i]
            for i in range(len(increments))
        )

    maximum_left = max(0.0, max(all_lateral))
    maximum_right = max(0.0, -min(all_lateral))
    return BodySweepDiagnostics(
        maximum_left_displacement=maximum_left,
        maximum_right_displacement=maximum_right,
        total_swept_width=maximum_left + maximum_right,
        maximum_tractor_cut_out=max(tractor_cut_out),
        maximum_trailer_cut_in=max(trailer_cut_in),
        integrated_truck_rear_axle_lateral_error=integrated(truck_axle),
        integrated_trailer_rear_axle_lateral_error=integrated(trailer_axle),
        maximum_truck_lateral_error=max(abs(value) for value in truck_axle),
        maximum_trailer_lateral_error=max(abs(value) for value in trailer_axle),
    )


def _rectangle_points(x, y, yaw, front, rear, width) -> np.ndarray:
    half_width = 0.5 * width
    local = np.asarray(
        (
            (front, half_width),
            (front, -half_width),
            (-rear, -half_width),
            (-rear, half_width),
            (0.0, half_width),
            (0.0, -half_width),
        ),
        dtype=float,
    )
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray(((cosine, -sine), (sine, cosine)))
    return local @ rotation.T + np.asarray((x, y))


def _project_points(points, cache, reference, hint, window):
    values = []
    for x, y in points:
        projection = cache.project(
            float(x), float(y), hint_segment=hint, window_segments=window
        )
        values.append(_signed_lateral(x, y, projection, reference))
    return values


def _signed_lateral(x, y, projection, reference):
    sample = sample_reference_at_station(projection.station, reference)
    return float(
        (x - projection.x) * -math.sin(sample.motion_yaw)
        + (y - projection.y) * math.cos(sample.motion_yaw)
    )


__all__ = ["BodySweepDiagnostics", "calculate_body_sweep_diagnostics"]
