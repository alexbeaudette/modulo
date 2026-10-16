"""Unit tests for the TruckTrailerMPC controller."""

from __future__ import annotations

import numpy as np

from truck_trailer_mpc.core import TruckTrailerMpcConfig, TruckTrailerMpcController
from truck_trailer_mpc.core import PathReference


def make_straight_path(direction):
    station = np.arange(0.0, 10.25, 0.25)
    sign = 1.0 if direction == "forward" else -1.0
    zeros = np.zeros_like(station)
    return PathReference(
        x=sign * station, y=zeros, theta=zeros, s=station, kappa=zeros,
        direction=np.full_like(station, sign), label=np.ones_like(station),
    )


def test_controller_step_exposes_solver_status():
    config = TruckTrailerMpcConfig(N=8)
    path = make_straight_path("forward")
    X0 = np.array([path.x[0], path.y[0], path.theta[0], 0.0])
    output = TruckTrailerMpcController(config).step(X0, 0.0, 1.0, path)
    assert np.isfinite(output.command.delta)
    assert output.debug["solver_status"] in ("solved", "solved inaccurate")


def test_reverse_path_uses_reverse_weight_mode():
    config = TruckTrailerMpcConfig(N=8)
    path = make_straight_path("reverse")
    X0 = np.array([path.x[0], path.y[0], path.theta[0], 0.0])
    output = TruckTrailerMpcController(config).step(X0, 0.0, -1.0, path)
    assert output.debug["weight_mode"] == "reverse"
