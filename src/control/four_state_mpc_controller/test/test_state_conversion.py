"""Tests for controller-state reconstruction helpers."""

from dataclasses import dataclass

import pytest

from four_state_mpc_controller.angle import wrap_to_pi
from four_state_mpc_controller.state_conversion import (
    PlanarPose,
    explicit_state_from_full_poses,
    explicit_state_from_hitch_angle,
)


@dataclass(frozen=True)
class GeometryStub:
    L1c: float = 0.25
    L2: float = 10.0


def test_full_pose_state_preserves_gamma_convention():
    state = explicit_state_from_full_poses(
        PlanarPose(1.0, 2.0, 0.4),
        PlanarPose(-8.0, 2.0, -0.1),
    )

    assert state.gamma == pytest.approx(0.5)
    assert state.as_array().tolist() == pytest.approx([-8.0, 2.0, -0.1, 0.5])


def test_hitch_angle_reconstruction_preserves_gamma_convention():
    state = explicit_state_from_hitch_angle(PlanarPose(0.0, 0.0, 0.3), 0.2, GeometryStub())

    assert state.gamma == pytest.approx(0.2)
    assert wrap_to_pi(0.3 - state.psi2) == pytest.approx(0.2)
