"""Tests for the path-aligned three-state controller cost."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from truck_trailer_mpc.core.error_state_cost import (
    build_error_state_prediction,
    normalize_error_state_weight,
    physical_state_to_error_state,
)


def test_physical_state_maps_to_path_aligned_errors():
    state = np.array([4.0, 3.0, np.pi / 2.0 + 0.2, -0.1])
    error = physical_state_to_error_state(
        state, x_ref=4.0, y_ref=2.0, psi_ref=np.pi / 2.0, gamma_ref=-0.3
    )
    np.testing.assert_allclose(error, [0.0, 0.2, 0.2], atol=1.0e-12)


def test_error_projection_has_three_errors_per_physical_stage():
    horizon = 2
    Ax = np.vstack([np.eye(4), np.eye(4)])
    Bu = np.zeros((4 * horizon, 2 * horizon))
    D = np.zeros(4 * horizon)
    ref = SimpleNamespace(
        X_des=np.array([1.0, 2.0]),
        Y_des=np.array([0.0, 0.0]),
        theta_des=np.array([0.0, 0.0]),
        gamma_ref=0.1,
        gamma_des=np.array([0.1, 0.1]),
    )
    prediction = build_error_state_prediction(Ax, Bu, D, ref)
    assert prediction.error_Ax.shape == (3 * horizon, 4)
    assert prediction.error_Bu.shape == (3 * horizon, 2 * horizon)
    assert prediction.error_D.shape == (3 * horizon,)
    # Along-track X displacement is intentionally absent from the lateral cost.
    np.testing.assert_allclose(prediction.Cbar[[0, 3], [0, 4]], [0.0, 0.0])


def test_controller_weights_reduce_to_error_weights():
    reduced = normalize_error_state_weight(np.diag([200.0, 200.0, 90.0, 50.0]))
    np.testing.assert_allclose(reduced, np.diag([200.0, 90.0, 50.0]))
