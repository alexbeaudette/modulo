"""Tests for the joint steering-and-velocity MPC problem shape."""

from types import SimpleNamespace

import numpy as np

from four_state_mpc import FourStateMpcConfig, FourStateMpcController, PathReference


class RecordingSolver:
    def __init__(self):
        self.problem = None

    def solve(self, problem):
        self.problem = problem
        horizon = problem.H.shape[0]
        return SimpleNamespace(
            U=np.zeros(horizon),
            status="solved",
            objective=0.0,
            iterations=0,
        )


def test_joint_controller_qp_optimizes_steering_and_velocity():
    config = FourStateMpcConfig(N=5)
    solver = RecordingSolver()
    controller = FourStateMpcController(config=config, solver=solver)
    path = PathReference(
        x=np.linspace(0.0, 5.0, 6),
        y=np.zeros(6),
        theta=np.zeros(6),
        s=np.linspace(0.0, 5.0, 6),
        kappa=np.zeros(6),
        direction=np.ones(6),
        label=np.ones(6),
    )

    output = controller.step(
        state=np.array([0.0, 0.0, 0.0, 0.0]),
        delta_prev=np.array([0.0, 1.0]),
        V1_reference=1.0,
        path_reference=path,
    )

    assert config.nu == 2
    assert solver.problem.H.shape == (2 * config.N, 2 * config.N)
    assert solver.problem.Bu.shape == (config.N * config.nx, 2 * config.N)
    assert output.debug["u_plan"].shape == (2, config.N)
