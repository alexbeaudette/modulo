"""Validation-only path generation for FourStateMPC demos and tests."""

from __future__ import annotations

import numpy as np

from four_state_mpc import PathReference


def direction_sign(direction: str) -> float:
    """Return numeric sign for a direction label."""
    if direction == "reverse":
        return -1.0
    if direction == "forward":
        return 1.0
    raise ValueError("direction must be 'forward' or 'reverse'.")


def make_validation_path(kind: str = "line", direction: str = "forward", ds: float = 0.1) -> PathReference:
    """Create a validation path with MATLAB-compatible columns."""
    kind = kind.lower()
    sign = direction_sign(direction)
    if kind in ("line", "straight"):
        path = _line_path(sign, ds)
    elif kind == "merge":
        path = _merge_path(sign, ds)
    elif kind == "circle":
        path = _circle_path(sign, ds)
    elif kind in ("sinusoid", "sinusoidal"):
        path = _sinusoid_path(sign, ds)
    elif kind == "spline":
        path = _spline_path(sign, ds)
    elif kind == "parkingfr":
        path = _parking_forward_reverse_path(ds)
    else:
        raise ValueError(f"Unknown validation path kind: {kind}")
    return PathReference.from_array(path)


def _pack_path(x, y, theta, direction, label):
    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    kappa = (dx * ddy - dy * ddx) / np.maximum((dx**2 + dy**2) ** 1.5, 1e-9)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    return np.column_stack([x, y, theta, s, kappa, direction, label])


def _line_path(sign: float, ds: float):
    s = np.arange(0.0, 60.0 + ds, ds)
    x = s
    y = np.zeros_like(s)
    theta = np.zeros_like(s)
    if sign < 0.0:
        theta = np.pi * np.ones_like(s)
    direction = sign * np.ones_like(s)
    label = np.ones_like(s)
    return _pack_path(x, y, theta, direction, label)


def _merge_path(sign: float, ds: float):
    x = np.arange(-30.0, 70.0 + ds, ds)
    sigma = 0.5 * (1.0 + np.tanh((x - 20.0) / 8.0))
    y = 6.0 * sigma
    theta = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    if sign < 0.0:
        theta = np.unwrap(theta + np.pi)
    direction = sign * np.ones_like(x)
    label = np.ones_like(x)
    return _pack_path(x, y, theta, direction, label)


def _circle_path(sign: float, ds: float):
    radius = 30.0
    dtheta = ds / radius
    t = np.arange(0.0, 2.0 * np.pi, dtheta)
    x = radius * np.cos(t)
    y = radius + radius * np.sin(t)
    theta = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    if sign < 0.0:
        theta = np.unwrap(theta + np.pi)
    direction = sign * np.ones_like(x)
    label = np.ones_like(x)
    return _pack_path(x, y, theta, direction, label)


def _sinusoid_path(sign: float, ds: float):
    x = np.arange(0.0, 80.0 + ds, ds)
    y = 4.0 * np.sin(2.0 * np.pi * x / 40.0)
    theta = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    if sign < 0.0:
        theta = np.unwrap(theta + np.pi)
    direction = sign * np.ones_like(x)
    label = np.ones_like(x)
    return _pack_path(x, y, theta, direction, label)


def _spline_path(sign: float, ds: float):
    control_x = np.array([0.0, 12.0, 26.0, 42.0, 58.0, 76.0])
    control_y = np.array([0.0, 0.8, 6.0, -3.5, 4.5, 1.5])
    x = np.arange(control_x[0], control_x[-1] + ds, ds)
    try:
        from scipy.interpolate import CubicSpline

        y = CubicSpline(control_x, control_y, bc_type="natural")(x)
    except ImportError:  # pragma: no cover - SciPy is a package dependency
        y = np.interp(x, control_x, control_y)
    theta = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    if sign < 0.0:
        theta = np.unwrap(theta + np.pi)
    direction = sign * np.ones_like(x)
    label = np.ones_like(x)
    return _pack_path(x, y, theta, direction, label)


def _parking_forward_reverse_path(ds: float):
    """Small forward/reverse path used only to exercise labels and signs."""
    x1 = np.arange(0.0, 20.0 + ds, ds)
    y1 = np.zeros_like(x1)
    x2 = np.full(20, x1[-1])
    y2 = np.linspace(ds, 8.0, x2.size)
    x = np.concatenate([x1, x2])
    y = np.concatenate([y1, y2])
    direction = np.concatenate([np.ones_like(x1), -np.ones_like(x2)])
    label = np.concatenate([np.ones_like(x1), 2.0 * np.ones_like(x2)])
    theta = np.zeros_like(x)
    split = x1.size
    theta[:split] = 0.0
    theta[split:] = -np.pi / 2.0
    return _pack_path(x, y, theta, direction, label)
