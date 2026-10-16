"""Virtual look-ahead: curve-fit continuation past the end of a path."""

from dataclasses import replace

import numpy as np
import pytest

from truck_trailer_mpc.core.config import TruckTrailerMpcConfig
from truck_trailer_mpc.core.path_extension import PathExtension, fit_path_extension
from truck_trailer_mpc.core.path_reference import PathReference
from truck_trailer_mpc.core.reference_builder import solve_gamma_reference


def _polyline(x, y, direction=1.0, label=0.0):
    """Build a PathReference from an (x, y) polyline with tangent headings."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    theta = np.arctan2(np.gradient(y), np.gradient(x))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    kappa = np.zeros_like(x)
    return PathReference(
        x=x,
        y=y,
        theta=theta,
        s=s,
        kappa=kappa,
        direction=np.full_like(x, float(direction)),
        label=np.full_like(x, float(label)),
    )


def _straight_path(length=10.0, n=101, direction=1.0):
    x = np.linspace(0.0, length, n)
    return _polyline(x, np.zeros_like(x), direction=direction)


def _arc_path(radius=8.0, sweep=np.pi / 3.0, n=121, direction=1.0):
    """Constant-curvature arc starting at the origin heading +x."""
    phi = np.linspace(0.0, sweep, n)
    return _polyline(radius * np.sin(phi), radius * (1.0 - np.cos(phi)), direction=direction)


# --- the fit itself -------------------------------------------------------


def test_extension_of_a_straight_tail_is_straight_and_anchored():
    path = _straight_path()
    ext = fit_path_extension(path.x, path.y, path.s, at_end=True)
    assert ext is not None
    assert ext.x0 == pytest.approx(10.0)
    assert ext.y0 == pytest.approx(0.0)
    assert ext.theta0 == pytest.approx(0.0, abs=1e-6)
    assert ext.curvature == pytest.approx(0.0, abs=1e-6)
    x, y, theta = ext.evaluate(3.0)
    assert (x, y) == (pytest.approx(13.0), pytest.approx(0.0, abs=1e-6))
    assert theta == pytest.approx(0.0, abs=1e-6)


def test_extension_recovers_the_curvature_of_an_arc():
    radius = 8.0
    path = _arc_path(radius=radius)
    ext = fit_path_extension(path.x, path.y, path.s, at_end=True, fit_window=4.0)
    assert ext is not None
    # Left-turning arc: positive curvature of 1/radius.
    assert ext.curvature == pytest.approx(1.0 / radius, rel=0.05)
    # Continuing 2 m stays on the same circle, so the distance to the centre is
    # preserved. Centre is 'radius' to the left of the endpoint.
    cx = ext.x0 - radius * np.sin(ext.theta0)
    cy = ext.y0 + radius * np.cos(ext.theta0)
    x, y, _ = ext.evaluate(2.0)
    assert np.hypot(x - cx, y - cy) == pytest.approx(radius, rel=1e-3)


def test_extension_is_continuous_with_the_path_at_zero_distance():
    path = _arc_path()
    ext = fit_path_extension(path.x, path.y, path.s, at_end=True)
    x, y, _ = ext.evaluate(0.0)
    assert (x, y) == (pytest.approx(path.x[-1]), pytest.approx(path.y[-1]))


def test_extension_off_the_start_grows_backwards():
    path = _straight_path()
    ext = fit_path_extension(path.x, path.y, path.s, at_end=False)
    assert ext is not None
    assert (ext.x0, ext.y0) == (pytest.approx(0.0), pytest.approx(0.0, abs=1e-6))
    # Grows away from the path, i.e. toward -x.
    assert np.cos(ext.theta0) == pytest.approx(-1.0, abs=1e-6)
    x, _, _ = ext.evaluate(2.0)
    assert x == pytest.approx(-2.0)


def test_curvature_is_clamped():
    path = _arc_path(radius=0.5, sweep=np.pi / 2.0)
    ext = fit_path_extension(path.x, path.y, path.s, at_end=True, max_curvature=0.5)
    assert abs(ext.curvature) <= 0.5 + 1e-9


@pytest.mark.parametrize(
    "x, y, s",
    [
        ([0.0], [0.0], [0.0]),                       # single sample
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),  # coincident
        ([0.0, 1.0, np.nan], [0.0, 0.0, 0.0], [0.0, 1.0, 2.0]),  # non-finite
    ],
)
def test_degenerate_tails_return_no_extension(x, y, s):
    assert fit_path_extension(x, y, s, at_end=True) is None


def test_extension_evaluates_far_without_diverging():
    """An arc stays bounded where a raw quadratic extrapolation would not."""
    ext = PathExtension(x0=0.0, y0=0.0, theta0=0.0, curvature=0.2)
    radius = 1.0 / 0.2
    for distance in (1.0, 10.0, 100.0):
        x, y, _ = ext.evaluate(distance)
        assert np.hypot(x - 0.0, y - radius) == pytest.approx(radius, rel=1e-9)


# --- integration with the gamma reference ---------------------------------


def _gamma_at(path, config, x2, y2, psi2, v1=1.0):
    """Solve the gamma reference for a trailer pose on `path`."""
    i0 = int(np.argmin(np.hypot(path.x - x2, path.y - y2)))
    return solve_gamma_reference(x2, y2, psi2, v1, i0, 0.0, path, config)


def test_lookahead_goes_virtual_only_near_the_end():
    config = TruckTrailerMpcConfig()
    length = 10.0
    look = config.Llook
    path = _straight_path(length=length)
    # Far from the end: a real sample a full Llook ahead exists.
    start_x = 2.0
    mid = _gamma_at(path, config, start_x, 0.0, 0.0)
    assert mid["lookahead_is_virtual"] is False
    assert mid["sT"] == pytest.approx(start_x + look, abs=0.1)
    # Within Llook of the end: the look-ahead must be continued past it.
    near_x = length - look / 2.0
    near = _gamma_at(path, config, near_x, 0.0, 0.0)
    assert near["lookahead_is_virtual"] is True
    assert near["sT"] == pytest.approx(near_x + look, abs=0.1)
    assert near["X_refT"] == pytest.approx(near_x + look, abs=0.1)


def test_virtual_lookahead_keeps_full_distance_at_the_endpoint():
    """The old clamp collapsed the look-ahead to zero exactly at the goal."""
    config = TruckTrailerMpcConfig()
    path = _straight_path(length=10.0)
    at_end = _gamma_at(path, config, 10.0, 0.0, 0.0)
    reach = np.hypot(at_end["X_refT"] - 10.0, at_end["Y_refT"] - 0.0)
    assert reach == pytest.approx(config.Llook, rel=0.05)

    disabled = replace(config, enable_virtual_lookahead=False)
    clamped = _gamma_at(path, disabled, 10.0, 0.0, 0.0)
    assert np.hypot(clamped["X_refT"] - 10.0, clamped["Y_refT"]) == pytest.approx(0.0, abs=1e-6)


def test_virtual_lookahead_holds_a_curved_reference_through_the_end():
    """On an arc the articulation reference should not decay to zero."""
    config = TruckTrailerMpcConfig()
    path = _arc_path(radius=8.0, sweep=np.pi / 2.0)
    x_end, y_end = float(path.x[-1]), float(path.y[-1])
    psi2 = float(path.theta[-1])

    enabled = _gamma_at(path, config, x_end, y_end, psi2)
    disabled = _gamma_at(path, replace(config, enable_virtual_lookahead=False), x_end, y_end, psi2)

    # Old behaviour: terminal blend drives gamma to zero at the endpoint.
    assert disabled["gamma_ref"] == pytest.approx(0.0, abs=1e-9)
    # New behaviour: a real articulation reference survives, turning the same
    # way as the arc (left turn -> positive hitch angle).
    assert enabled["gamma_ref"] > np.deg2rad(2.0)


def test_gamma_reference_is_continuous_across_the_path_end():
    """No step as the look-ahead crosses from real samples to the extension."""
    config = TruckTrailerMpcConfig()
    path = _arc_path(radius=8.0, sweep=np.pi / 2.0)
    total = float(path.s[-1])
    gammas = []
    for target_s in np.linspace(total - config.Llook - 0.5, total, 40):
        i = int(np.argmin(np.abs(path.s - target_s)))
        psi2 = float(path.theta[i])
        gammas.append(_gamma_at(path, config, float(path.x[i]), float(path.y[i]), psi2)["gamma_ref"])
    steps = np.abs(np.diff(gammas))
    assert float(np.max(steps)) < np.deg2rad(2.0)


def test_reverse_segment_extends_off_the_start():
    config = TruckTrailerMpcConfig()
    look = config.Llook
    path = _straight_path(length=10.0, direction=-1.0)
    # Sit within Llook of the start so the look-ahead must run off the front.
    start_x = look / 2.0
    near_start = _gamma_at(path, config, start_x, 0.0, np.pi, v1=-1.0)
    assert near_start["lookahead_is_virtual"] is True
    # Progress runs toward decreasing x, so the target lies before the origin.
    assert near_start["X_refT"] == pytest.approx(start_x - look, abs=0.1)


def test_gamma_reference_stays_within_the_articulation_limit():
    config = TruckTrailerMpcConfig()
    path = _arc_path(radius=2.0, sweep=np.pi / 2.0)
    for target_s in np.linspace(0.0, float(path.s[-1]), 25):
        i = int(np.argmin(np.abs(path.s - target_s)))
        out = _gamma_at(path, config, float(path.x[i]), float(path.y[i]), float(path.theta[i]))
        assert abs(out["gamma_ref"]) <= np.deg2rad(35.0) + 1e-9


def test_disabled_virtual_lookahead_reproduces_the_previous_reference():
    """Guard the fallback: with the flag off, nothing about gamma changes."""
    config = replace(TruckTrailerMpcConfig(), enable_virtual_lookahead=False)
    path = _straight_path(length=10.0)
    for x2 in (1.0, 5.0, 8.0, 9.5, 10.0):
        out = _gamma_at(path, config, x2, 0.0, 0.0)
        assert out["lookahead_is_virtual"] is False
        assert out["sT"] <= float(path.s[-1]) + 1e-9
