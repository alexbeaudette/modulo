"""Unit tests for legacy steering-only and joint-input QP assembly."""

from __future__ import annotations

import numpy as np

from truck_trailer_mpc.core import TruckTrailerMpcConfig
from truck_trailer_mpc.core.models import build_affine_model
from truck_trailer_mpc.core.qp_solver import build_qp_problem


def test_legacy_steering_qp_problem_shapes():
    config = TruckTrailerMpcConfig(N=5)
    model = build_affine_model(np.zeros(4), 0.0, 1.0, config)
    X_ref = np.zeros(config.nx * config.N)
    problem = build_qp_problem(
        model.Ad,
        model.Bd,
        model.Wd,
        np.diag([200.0, 200.0, 90.0, 50.0]),
        float(np.asarray(config.R)[0, 0]),
        float(np.asarray(config.P)[0, 0]),
        config.N,
        np.array([0.0]),
        np.zeros(4),
        X_ref,
        config.umin,
        config.umax,
        config.delta_umin,
        config.delta_umax,
    )
    assert problem.H.shape == (config.N, config.N)
    assert problem.f.shape == (config.N,)
    assert problem.lower.shape == (2 * config.N,)
    assert problem.upper.shape == (2 * config.N,)
