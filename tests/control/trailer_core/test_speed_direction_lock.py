"""lock_speed_to_path_direction: the commanded speed stays in the path's gear."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from truck_trailer_mpc.core import TruckTrailerMpcConfig, TruckTrailerMpcController, PathReference
from truck_trailer_mpc.core.controller import _speed_bounds


def straight_path(direction: float, length: float = 5.0, step: float = 0.05) -> PathReference:
    """Trailer path along +x; a reverse path is driven towards -x."""
    count = int(round(length / step)) + 1
    x = direction * np.arange(count) * step
    zeros = np.zeros(count)
    velocity = np.full(count, 0.2 * direction)
    velocity[-1] = 0.0
    return PathReference(
        x=x, y=zeros, theta=zeros,  # trailer faces +x in both gears
        s=np.abs(x), kappa=zeros,
        direction=np.full(count, direction), label=np.ones(count), velocity=velocity,
        gamma=zeros,
    )


def test_bounds_follow_the_active_sample_gear():
    config = TruckTrailerMpcConfig(lock_speed_to_path_direction=True)
    assert _speed_bounds(config, straight_path(1.0), 3) == (0.0, config.V1_max_mps)
    assert _speed_bounds(config, straight_path(-1.0), 3) == (config.V1_min_mps, 0.0)
    unlocked = TruckTrailerMpcConfig()
    assert _speed_bounds(unlocked, straight_path(1.0), 3) == (unlocked.V1_min_mps, unlocked.V1_max_mps)


def test_lock_distance_limits_the_lock_to_the_segment_end():
    config = TruckTrailerMpcConfig(lock_speed_to_path_direction=True, speed_direction_lock_distance_m=1.0)
    path = straight_path(1.0)                     # 5 m, samples every 0.05 m
    assert _speed_bounds(config, path, 10) == (config.V1_min_mps, config.V1_max_mps)   # 4.5 m to go
    assert _speed_bounds(config, path, path.length - 15) == (0.0, config.V1_max_mps)   # 0.7 m to go


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_locked_command_never_leaves_the_gear_at_the_path_end(direction):
    pytest.importorskip("osqp")
    config = replace(TruckTrailerMpcConfig(), gamma_reference_mode="planned", lock_speed_to_path_direction=True)
    path = straight_path(direction)
    # Level with the end, 0.3 m to the side, and the previous command was in
    # the other gear (what the rocking at the path end looked like).
    state = np.array([path.x[-1], 0.3, 0.05, 0.0])
    output = TruckTrailerMpcController(config).step(
        state, np.array([0.0, -0.07 * direction]), 0.0, path, path.length - 1, measured_V1=0.0
    )
    assert output.debug["solver_status"] in ("solved", "solved inaccurate", 1, 2)
    assert direction * output.command.V1 >= -1e-9
    lower, upper = output.debug["V1_bounds"]
    assert (lower, upper) == ((0.0, config.V1_max_mps) if direction > 0 else (config.V1_min_mps, 0.0))
