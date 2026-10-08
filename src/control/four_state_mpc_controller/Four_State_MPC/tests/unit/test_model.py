"""Unit tests for four-state model helpers."""

from __future__ import annotations

import numpy as np

from four_state_mpc import FourStateMpcConfig
from four_state_mpc.models import build_affine_model, continuous_dynamics, propagate_state


def test_affine_model_shapes():
    config = FourStateMpcConfig()
    model = build_affine_model(np.zeros(4), 0.0, 1.0, config)
    assert model.A.shape == (4, 4)
    assert model.B.shape == (4, 1)
    assert model.W.shape == (4,)
    assert model.Ad.shape == (4, 4)
    assert model.Bd.shape == (4, 1)
    assert model.Wd.shape == (4,)


def test_zero_steering_zero_gamma_moves_along_heading():
    config = FourStateMpcConfig()
    f = continuous_dynamics([0.0, 0.0, 0.0, 0.0], 0.0, 1.0, config)
    np.testing.assert_allclose(f, [1.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_propagate_wraps_angles():
    config = FourStateMpcConfig()
    X_next = propagate_state([0.0, 0.0, 4.0, -4.0], 0.0, 0.0, config)
    assert -np.pi <= X_next[2] < np.pi
    assert -np.pi <= X_next[3] < np.pi
