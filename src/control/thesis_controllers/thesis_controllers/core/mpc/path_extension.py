"""Curve-fitted continuation of a path beyond either endpoint."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


_STRAIGHT_CURVATURE_EPS = 1.0e-6
_MAX_FIT_RADIUS_M = 1.0e4
_CIRCLE_FIT_TOLERANCE = 0.05
_MIN_FIT_SPAN_M = 1.0e-3
_MIN_FIT_SAMPLES = 3


@dataclass(frozen=True)
class PathExtension:
    """Constant-curvature continuation anchored at a path endpoint."""

    x0: float
    y0: float
    theta0: float
    curvature: float

    def evaluate(self, distance: float) -> tuple[float, float, float]:
        """Return ``(x, y, theta)`` at positive distance along the extension."""
        d = float(distance)
        theta = self.theta0 + self.curvature * d
        if abs(self.curvature) < _STRAIGHT_CURVATURE_EPS:
            x = self.x0 + d * math.cos(self.theta0)
            y = self.y0 + d * math.sin(self.theta0)
        else:
            radius = 1.0 / self.curvature
            x = self.x0 + radius * (math.sin(theta) - math.sin(self.theta0))
            y = self.y0 - radius * (math.cos(theta) - math.cos(self.theta0))
        return float(x), float(y), float(theta)


def fit_path_extension(
    x_seg,
    y_seg,
    s_seg,
    *,
    at_end: bool = True,
    fit_window: float = 4.0,
    max_curvature: float = 1.0,
) -> PathExtension | None:
    """Fit a bounded continuation beyond one endpoint of a sampled path.

    A least-squares circle supplies endpoint heading and curvature. Nearly
    straight, collinear, or poorly fitted samples fall back to a fitted line.
    Invalid or degenerate input returns ``None`` so callers can clamp safely.
    """
    x = np.asarray(x_seg, dtype=float).reshape(-1)
    y = np.asarray(y_seg, dtype=float).reshape(-1)
    s = np.asarray(s_seg, dtype=float).reshape(-1)
    if x.size < 2 or y.size != x.size or s.size != x.size:
        return None
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(s))):
        return None

    window = max(float(fit_window), _MIN_FIT_SPAN_M)
    if at_end:
        anchor = x.size - 1
        selected = np.flatnonzero(s >= s[-1] - window)
        if selected.size < _MIN_FIT_SAMPLES:
            selected = np.arange(max(0, x.size - _MIN_FIT_SAMPLES), x.size)
    else:
        anchor = 0
        selected = np.flatnonzero(s <= s[0] + window)
        if selected.size < _MIN_FIT_SAMPLES:
            selected = np.arange(0, min(x.size, _MIN_FIT_SAMPLES))

    xw = x[selected]
    yw = y[selected]
    x_anchor = float(x[anchor])
    y_anchor = float(y[anchor])
    if at_end:
        tx = x_anchor - float(xw[0])
        ty = y_anchor - float(yw[0])
    else:
        tx = x_anchor - float(xw[-1])
        ty = y_anchor - float(yw[-1])
    norm = math.hypot(tx, ty)
    if norm < _MIN_FIT_SPAN_M:
        neighbour = anchor - 1 if at_end else anchor + 1
        if neighbour < 0 or neighbour >= x.size:
            return None
        tx = x_anchor - float(x[neighbour])
        ty = y_anchor - float(y[neighbour])
        norm = math.hypot(tx, ty)
        if norm < _MIN_FIT_SPAN_M:
            return None
    tx /= norm
    ty /= norm
    chord_heading = math.atan2(ty, tx)

    dx = xw - x_anchor
    dy = yw - y_anchor
    u = dx * tx + dy * ty
    v = -dx * ty + dy * tx

    curvature = 0.0
    tangent_u, tangent_v = 1.0, 0.0
    circle = _fit_circle(u, v)
    fitted_arc = False
    if circle is not None:
        centre_u, centre_v, radius = circle
        if radius <= _MAX_FIT_RADIUS_M:
            tangent_u, tangent_v = centre_v / radius, -centre_u / radius
            if tangent_u < 0.0:
                tangent_u, tangent_v = -tangent_u, -tangent_v
            to_left = tangent_u * centre_v - tangent_v * centre_u
            curvature = (1.0 / radius) if to_left > 0.0 else -(1.0 / radius)
            fitted_arc = True
    if not fitted_arc:
        slope = _fit_slope(u, v)
        if slope is None:
            return None
        scale = math.hypot(1.0, slope)
        tangent_u, tangent_v = 1.0 / scale, slope / scale
        curvature = 0.0

    if not (math.isfinite(curvature) and math.isfinite(tangent_u) and math.isfinite(tangent_v)):
        return None
    limit = abs(float(max_curvature))
    if limit > 0.0:
        curvature = float(np.clip(curvature, -limit, limit))
    theta0 = chord_heading + math.atan2(tangent_v, tangent_u)
    return PathExtension(x_anchor, y_anchor, theta0, float(curvature))


def _fit_circle(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float] | None:
    if u.size < _MIN_FIT_SAMPLES or float(np.ptp(u)) < _MIN_FIT_SPAN_M:
        return None
    design = np.column_stack([u, v, np.ones_like(u)])
    rhs = -(u * u + v * v)
    try:
        solution, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(solution)):
        return None
    centre_u = -0.5 * float(solution[0])
    centre_v = -0.5 * float(solution[1])
    radius_sq = centre_u * centre_u + centre_v * centre_v - float(solution[2])
    if not math.isfinite(radius_sq) or radius_sq <= _MIN_FIT_SPAN_M:
        return None
    radius = math.sqrt(radius_sq)
    residual = np.hypot(u - centre_u, v - centre_v) - radius
    rms = float(np.sqrt(np.mean(residual * residual)))
    if not math.isfinite(rms) or rms > max(_MIN_FIT_SPAN_M, _CIRCLE_FIT_TOLERANCE * radius):
        return None
    return centre_u, centre_v, radius


def _fit_slope(u: np.ndarray, v: np.ndarray) -> float | None:
    if u.size < 2 or float(np.ptp(u)) < _MIN_FIT_SPAN_M:
        return None
    try:
        coeffs = np.polyfit(u, v, 1)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.all(np.isfinite(coeffs)):
        return None
    return float(coeffs[0])
