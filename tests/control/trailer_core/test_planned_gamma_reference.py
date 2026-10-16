"""gamma_reference_mode: the planner's hitch angle versus the look-ahead law."""

from dataclasses import replace

import numpy as np
import pytest

from truck_trailer_mpc.core.config import TruckTrailerMpcConfig
from truck_trailer_mpc.core.path_reference import PathReference
from truck_trailer_mpc.core.reference_builder import generate_reference, planned_gamma_reference


def _straight_path(gamma, length=10.0):
    x = np.linspace(0.0, length, gamma.size)
    return PathReference(
        x=x, y=np.zeros_like(x), theta=np.zeros_like(x),
        s=x.copy(), kappa=np.zeros_like(x),
        direction=np.ones_like(x), label=np.ones_like(x),
        gamma=gamma,
    )


def _reference(config, path, x2):
    X0 = np.array([x2, 0.0, 0.0, 0.0])
    A, B, W = np.eye(4), np.zeros((4, 1)), np.zeros(4)
    return generate_reference(X0, A, B, W, np.array([0.0]), 0.3, 1.0, path, config)


def test_planned_mode_uses_the_planned_angle_at_the_projection():
    gamma = np.linspace(0.0, 0.5, 101)            # 0 .. 0.5 rad along 10 m
    config = replace(TruckTrailerMpcConfig(), gamma_reference_mode="planned")
    ref = _reference(config, _straight_path(gamma), 4.0)
    assert ref.i0 == 40
    assert ref.gamma_ref == pytest.approx(gamma[40])


def test_planned_mode_is_clamped_to_the_articulation_limit():
    config = replace(TruckTrailerMpcConfig(), gamma_reference_mode="planned", gamma_max_rad=0.3)
    path = _straight_path(np.full(101, -1.2))
    assert planned_gamma_reference(10, path, config) == pytest.approx(-0.3)


def test_planned_mode_requires_the_planned_angle():
    config = replace(TruckTrailerMpcConfig(), gamma_reference_mode="planned")
    path = replace(_straight_path(np.zeros(101)), gamma=None)
    with pytest.raises(ValueError, match="PathReference.gamma"):
        _reference(config, path, 4.0)


def test_lookahead_mode_ignores_the_planned_angle():
    path = _straight_path(np.full(101, 0.4))
    lookahead = _reference(TruckTrailerMpcConfig(), path, 4.0)
    assert lookahead.gamma_ref == pytest.approx(0.0, abs=1e-9)   # on a straight path, aligned


def test_unknown_mode_is_rejected():
    config = replace(TruckTrailerMpcConfig(), gamma_reference_mode="sideways")
    with pytest.raises(ValueError, match="gamma_reference_mode"):
        _reference(config, _straight_path(np.zeros(101)), 4.0)


def test_path_reference_validates_gamma_length():
    with pytest.raises(ValueError, match="gamma"):
        _straight_path(np.zeros(101)).__class__(
            x=np.zeros(3), y=np.zeros(3), theta=np.zeros(3), s=np.arange(3.0), kappa=np.zeros(3),
            direction=np.ones(3), label=np.ones(3), gamma=np.zeros(2),
        )

