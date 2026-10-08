"""Virtual continuation of a path beyond its endpoint.

The hitch-angle (gamma) reference is built from a point one look-ahead distance
along the path. Within the last `Llook` metres that point used to be clamped to
the final sample, so the look-ahead collapsed toward zero exactly where accurate
articulation matters most: the bearing to a target the trailer is nearly sitting
on is dominated by noise, and the reference stops being usable.
`terminal_gamma_scale` masked that by fading gamma to zero.

Fitting a curve to the tail of the path and continuing it past the endpoint
keeps a full look-ahead distance available all the way to the goal.

The fit is a least-squares circle through the tail samples, and the
continuation is the arc that circle defines. A circle is used rather than a
polynomial for two reasons: it is the natural two-parameter model of a path tail
(heading and curvature), and it stays bounded however far it is evaluated, where
a quadratic extrapolates without limit. A quadratic in the tangent frame also
biases curvature low once the window sweeps a noticeable angle. A nearly
straight tail simply produces a very large radius, which is treated as straight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Below this curvature the arc is evaluated as a straight line; 1e-6 1/m is a
# 1000 km radius, far beyond any path this controller will see.
_STRAIGHT_CURVATURE_EPS = 1e-6
# A circle fit returning a radius larger than this is a straight tail.
_MAX_FIT_RADIUS_M = 1.0e4
# Largest RMS radial residual, as a fraction of the fitted radius, at which a
# circle fit is still believed. Collinear samples produce a meaningless circle
# that this rejects; a genuinely noisy tail falls back to a straight extension.
_CIRCLE_FIT_TOLERANCE = 0.05
# A fit window shorter than this has no usable geometry to fit.
_MIN_FIT_SPAN_M = 1e-3
# Samples nearest the endpoint to fall back on when the requested window spans
# fewer than three of them.
_MIN_FIT_SAMPLES = 3


@dataclass(frozen=True)
class PathExtension:
    """Constant-curvature continuation anchored at a path endpoint.

    `theta0` points in the direction the continuation grows (the direction of
    travel), which for an extension off the start of a path is opposite to the
    path's own index-forward tangent.
    """

    x0: float
    y0: float
    theta0: float
    curvature: float

    def evaluate(self, distance: float):
        """Return `(x, y, theta)` a `distance` along the continuation."""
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
    at_end: bool = True,
    fit_window: float = 4.0,
    max_curvature: float = 1.0,
):
    """Fit a continuation of a polyline beyond one of its endpoints.

    `at_end` selects which endpoint to grow from: the last sample (the normal
    forward case) or the first (when the segment is driven in reverse, so
    progress runs toward decreasing arclength).

    Returns `None` when the tail is too short or too degenerate to fit, which
    callers must treat as "no extension available" and fall back to clamping.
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

    # Frame for the fit: u along the chord from the far end of the window to the
    # anchor, v to its left. A chord is used rather than the final
    # sample-to-sample difference because it averages out per-sample jitter in a
    # dense path; the circle fit below recovers the true endpoint tangent, so
    # this only has to be roughly right.
    if at_end:
        tx = x_anchor - float(xw[0])
        ty = y_anchor - float(yw[0])
    else:
        tx = x_anchor - float(xw[-1])
        ty = y_anchor - float(yw[-1])
    norm = math.hypot(tx, ty)
    if norm < _MIN_FIT_SPAN_M:
        # Degenerate window (all samples effectively coincident): fall back to
        # the single sample step adjacent to the anchor.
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
    fitted_arc = False
    circle = _fit_circle(u, v)
    if circle is not None:
        centre_u, centre_v, radius = circle
        if radius <= _MAX_FIT_RADIUS_M:
            # At the anchor (the local origin) the tangent is perpendicular to
            # the radius vector, taken in the growth (+u) direction.
            tangent_u, tangent_v = centre_v / radius, -centre_u / radius
            if tangent_u < 0.0:
                tangent_u, tangent_v = -tangent_u, -tangent_v
            # A centre to the left of travel is a left (positive-curvature) turn.
            to_left = tangent_u * centre_v - tangent_v * centre_u
            curvature = (1.0 / radius) if to_left > 0.0 else -(1.0 / radius)
            fitted_arc = True
    if not fitted_arc:
        # Straight or too-few-samples tail: a line fit still gives the heading.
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
        curvature = float(min(max(curvature, -limit), limit))

    # Anchor the continuation exactly on the real endpoint so the virtual path
    # joins the real one without a step.
    theta0 = chord_heading + math.atan2(tangent_v, tangent_u)
    return PathExtension(x0=x_anchor, y0=y_anchor, theta0=theta0, curvature=float(curvature))


def _fit_circle(u, v):
    """Least-squares circle through local-frame points; `(cu, cv, radius)`."""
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
    # The algebraic solve always returns *a* circle, including for collinear
    # points where it is meaningless (the centre lands on the line itself and
    # the tangent it implies is perpendicular to the path). Keep the fit only
    # if the samples actually lie on the circle it found.
    residual = np.hypot(u - centre_u, v - centre_v) - radius
    rms = float(np.sqrt(np.mean(residual * residual)))
    if not math.isfinite(rms) or rms > max(_MIN_FIT_SPAN_M, _CIRCLE_FIT_TOLERANCE * radius):
        return None
    return centre_u, centre_v, radius


def _fit_slope(u, v):
    """Least-squares line slope `dv/du`, or `None` if it cannot be fitted."""
    if u.size < 2 or float(np.ptp(u)) < _MIN_FIT_SPAN_M:
        return None
    try:
        coeffs = np.polyfit(u, v, 1)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.all(np.isfinite(coeffs)):
        return None
    return float(coeffs[0])
