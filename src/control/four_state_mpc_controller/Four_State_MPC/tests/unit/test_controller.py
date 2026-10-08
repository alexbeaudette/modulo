"""Unit tests for the FourStateMPC controller."""

from __future__ import annotations

import numpy as np

from four_state_mpc import FourStateMpcConfig, FourStateMpcController
from validation.path_generation import make_validation_path


def test_controller_step_exposes_solver_status():
    config = FourStateMpcConfig(N=8)
    path = make_validation_path("line", "forward", ds=0.25)
    X0 = np.array([path.x[0], path.y[0], path.theta[0], 0.0])
    output = FourStateMpcController(config).step(X0, 0.0, 1.0, path)
    assert np.isfinite(output.command.delta)
    assert output.debug["solver_status"] in ("solved", "solved inaccurate")


def test_reverse_path_uses_reverse_weight_mode():
    config = FourStateMpcConfig(N=8)
    path = make_validation_path("line", "reverse", ds=0.25)
    X0 = np.array([path.x[0], path.y[0], path.theta[0], 0.0])
    output = FourStateMpcController(config).step(X0, 0.0, -1.0, path)
    assert output.debug["weight_mode"] == "reverse"
