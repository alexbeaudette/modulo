"""Unit tests for four-state model helpers."""

from __future__ import annotations

import numpy as np

from truck_trailer_mpc.core import TruckTrailerMpcConfig
from truck_trailer_mpc.core.models import build_affine_model, continuous_dynamics, predict_states, propagate_state


def test_affine_model_shapes():
    config = TruckTrailerMpcConfig()
    model = build_affine_model(np.zeros(4), 0.0, 1.0, config)
    assert model.A.shape == (4, 4)
    assert model.B.shape == (4, 1)
    assert model.W.shape == (4,)
    assert model.Ad.shape == (4, 4)
    assert model.Bd.shape == (4, 1)
    assert model.Wd.shape == (4,)


def test_zero_steering_zero_gamma_moves_along_heading():
    config = TruckTrailerMpcConfig()
    f = continuous_dynamics([0.0, 0.0, 0.0, 0.0], 0.0, 1.0, config)
    np.testing.assert_allclose(f, [1.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_propagate_wraps_angles():
    config = TruckTrailerMpcConfig()
    X_next = propagate_state([0.0, 0.0, 4.0, -4.0], 0.0, 0.0, config)
    assert -np.pi <= X_next[2] < np.pi
    assert -np.pi <= X_next[3] < np.pi


def test_prediction_rolls_out_the_planned_inputs():
    config = TruckTrailerMpcConfig()
    plan = np.array([[0.0] * 5, [0.5] * 5])  # [delta; V1] per stage
    states = predict_states([0.0, 0.0, 0.0, 0.0], plan, config)
    assert states.shape == (6, 4)
    np.testing.assert_allclose(states[:, 0], 0.5 * config.Ts * np.arange(6), atol=1e-12)
    np.testing.assert_allclose(states[:, 1:], 0.0, atol=1e-12)
