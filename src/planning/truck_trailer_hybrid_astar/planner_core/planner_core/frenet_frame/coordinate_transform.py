"""Cartesian/Frenet conversion against validated global-reference geometry."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .reference import (
    FORWARD,
    FrenetReference,
    build_frenet_reference,
    sample_reference_at_station,
)


def reference_arrays(global_path: Sequence[object]):
    """Compatibility adapter returning x, y, and station arrays."""

    reference = build_frenet_reference(global_path)
    return reference.x2, reference.y2, reference.station


def compute_arc_length(x, y) -> np.ndarray:
    """Return cumulative Cartesian arc length for ordered samples."""

    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.shape != y_values.shape or x_values.ndim != 1 or len(x_values) < 2:
        raise ValueError("reference x and y must be equal-length one-dimensional arrays")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("reference coordinates must be finite")
    increments = np.hypot(np.diff(x_values), np.diff(y_values))
    if np.any(increments <= 0.0):
        raise ValueError("reference path must not contain duplicate points")
    return np.concatenate(([0.0], np.cumsum(increments)))


def _legacy_reference(ref_x, ref_y, ref_s) -> FrenetReference:
    """Build forward geometry for retained array-based compatibility calls."""

    x = np.asarray(ref_x, dtype=float)
    y = np.asarray(ref_y, dtype=float)
    station = np.asarray(ref_s, dtype=float)
    if x.shape != y.shape or x.shape != station.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("reference arrays must have equal one-dimensional shapes")
    if not (
        np.all(np.isfinite(x))
        and np.all(np.isfinite(y))
        and np.all(np.isfinite(station))
    ):
        raise ValueError("reference arrays must be finite")
    if np.any(np.diff(station) <= 0.0):
        raise ValueError("reference station must be strictly increasing")
    if np.any(np.hypot(np.diff(x), np.diff(y)) <= 0.0):
        raise ValueError("reference path must not contain duplicate points")
    edge_order = 2 if len(x) >= 3 else 1
    motion_yaw = np.arctan2(
        np.gradient(y, station, edge_order=edge_order),
        np.gradient(x, station, edge_order=edge_order),
    )
    curvature = np.gradient(
        np.unwrap(motion_yaw), station, edge_order=edge_order
    )
    return FrenetReference(
        x2=x,
        y2=y,
        station=station,
        psi2=motion_yaw.copy(),
        motion_yaw=motion_yaw,
        curvature=curvature,
        direction=FORWARD,
    )


def _coerce_reference(reference, ref_y=None, ref_s=None) -> FrenetReference:
    if isinstance(reference, FrenetReference):
        if ref_y is not None or ref_s is not None:
            raise ValueError("do not pass arrays with a FrenetReference")
        return reference
    if ref_y is None or ref_s is None:
        raise TypeError("a FrenetReference or x, y, station arrays are required")
    return _legacy_reference(reference, ref_y, ref_s)


def project_point_to_reference(
    x, y, reference, ref_y=None, ref_s=None, *, use_truck_trace=False
):
    """Project a Cartesian point onto the closest reference polyline segment."""

    ref = _coerce_reference(reference, ref_y, ref_s)
    reference_x = ref.x1 if use_truck_trace and ref.x1 is not None else ref.x2
    reference_y = ref.y1 if use_truck_trace and ref.y1 is not None else ref.y2
    dx = np.diff(reference_x)
    dy = np.diff(reference_y)
    length_squared = dx * dx + dy * dy
    query_dx = float(x) - reference_x[:-1]
    query_dy = float(y) - reference_y[:-1]
    fractions = np.clip(
        (query_dx * dx + query_dy * dy) / length_squared, 0.0, 1.0
    )
    projected_x = reference_x[:-1] + fractions * dx
    projected_y = reference_y[:-1] + fractions * dy
    distances = np.hypot(float(x) - projected_x, float(y) - projected_y)
    segment_index = int(np.argmin(distances))
    fraction = float(fractions[segment_index])
    projection_s = float(
        ref.station[segment_index]
        + fraction * (ref.station[segment_index + 1] - ref.station[segment_index])
    )
    return (
        float(projected_x[segment_index]),
        float(projected_y[segment_index]),
        projection_s,
        segment_index,
        fraction,
    )


def get_reference_heading(s, reference, ref_y=None, ref_s=None) -> float:
    """Compatibility name for smoothly sampled reference motion yaw."""

    ref = _coerce_reference(reference, ref_y, ref_s)
    return sample_reference_at_station(float(s), ref).motion_yaw


def cartesian_to_frenet(
    x, y, reference, ref_y=None, ref_s=None
) -> tuple[float, float]:
    """Convert a point; positive lateral offset is left of motion direction."""

    ref = _coerce_reference(reference, ref_y, ref_s)
    projection_x, projection_y, projection_s, _, _ = project_point_to_reference(
        x, y, ref
    )
    sample = sample_reference_at_station(projection_s, ref)
    normal_x = -np.sin(sample.motion_yaw)
    normal_y = np.cos(sample.motion_yaw)
    lateral = (
        (float(x) - projection_x) * normal_x
        + (float(y) - projection_y) * normal_y
    )
    return projection_s, float(lateral)


def frenet_to_cartesian(
    s, d, reference, ref_y=None, ref_s=None
) -> tuple[float, float]:
    """Convert station/offset using the smoothly sampled motion normal."""

    ref = _coerce_reference(reference, ref_y, ref_s)
    sample = sample_reference_at_station(float(s), ref)
    normal_x = -np.sin(sample.motion_yaw)
    normal_y = np.cos(sample.motion_yaw)
    return (
        float(sample.x2 + float(d) * normal_x),
        float(sample.y2 + float(d) * normal_y),
    )
