"""Controller orchestration for the four-state truck-trailer MPC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import FourStateMpcConfig
from .geometry import measurement_from_state
from .math_utils import wrap_to_pi_float
from .models import build_affine_model
from .path_reference import PathReference
from .qp_solver import QpSolver, build_qp_problem
from .reference_builder import generate_reference, stacked_reference


@dataclass(frozen=True)
class ControllerCommand:
    """Command produced by one four-state MPC step."""

    delta: float
    V1: float


@dataclass(frozen=True)
class ControllerOutput:
    """Controller result, metadata, and next reference search index."""

    command: ControllerCommand
    debug: dict
    search_start_idx: int


class FourStateMpcController:
    """Four-state MPC controller ported from the MATLAB prototype."""

    def __init__(self, config: FourStateMpcConfig | None = None, solver: QpSolver | None = None):
        self.config = config or FourStateMpcConfig()
        self.solver = solver or QpSolver.from_config(self.config)

    def step(
        self,
        state,
        delta_prev: float,
        V1_reference: float,
        path_reference: PathReference,
        search_start_idx: int = 0,
    ) -> ControllerOutput:
        """Run one MPC step.

        `V1_reference` is signed. Positive values represent forward motion;
        negative values represent reverse motion, matching the signed velocity
        reference pattern used by `Trailer_LTV_MPC`.
        """
        config = self.config
        X = np.asarray(state, dtype=float).reshape(4)
        X = X.copy()
        X[2] = wrap_to_pi_float(float(X[2]))
        X[3] = wrap_to_pi_float(float(X[3]))
        V1_reference = float(V1_reference)
        measurement = measurement_from_state(X, V1_reference, config.geom)
        active_label, active_idx = _active_label_from_nearest_path_sample(X, path_reference, search_start_idx)
        model = build_affine_model(X, delta_prev, V1_reference, config)
        ref = generate_reference(
            X,
            model.Ad,
            model.Bd,
            model.Wd,
            np.array([delta_prev]),
            V1_reference,
            active_label,
            path_reference,
            config,
        )
        motion_sign = float(np.sign(V1_reference) or 1.0)
        Q, weight_mode = config.weights_for_mode(motion_sign)
        problem = build_qp_problem(
            model.Ad,
            model.Bd,
            model.Wd,
            Q,
            config.R,
            config.P,
            config.N,
            np.array([delta_prev]),
            X,
            stacked_reference(ref, config),
            config.umin,
            config.umax,
            config.delta_umin,
            config.delta_umax,
        )
        solution = self.solver.solve(problem)
        u_plan = solution.U.reshape((config.nu, config.N), order="F")
        delta = float(u_plan[0, 0])
        command = ControllerCommand(delta=delta, V1=V1_reference)
        debug = {
            "measurement": measurement,
            "model": model,
            "ref": ref,
            "u_plan": u_plan,
            "weight_mode": weight_mode,
            "active_label": active_label,
            "active_path_idx": active_idx,
            "V1_reference": V1_reference,
            "solver": solution,
            "solver_status": solution.status,
            "solver_iterations": solution.iterations,
            "solver_objective": solution.objective,
        }
        return ControllerOutput(command=command, debug=debug, search_start_idx=int(ref.i0))


def _active_label_from_nearest_path_sample(X, path: PathReference, search_start_idx: int) -> tuple[float, int]:
    """Choose the active path label from the nearest reference sample."""
    start_idx = int(np.clip(search_start_idx, 0, path.length - 1))
    distances = np.hypot(path.x[start_idx:] - float(X[0]), path.y[start_idx:] - float(X[1]))
    local_idx = int(np.argmin(distances))
    idx = start_idx + local_idx
    return float(path.label[idx]), idx
