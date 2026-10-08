"""Small closed-loop validation helper for FourStateMPC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from four_state_mpc import FourStateMpcConfig, FourStateMpcController, PathReference
from four_state_mpc.geometry import measurement_from_state
from four_state_mpc.math_utils import wrap_to_pi_float
from four_state_mpc.models import propagate_state


@dataclass(frozen=True)
class ClosedLoopResult:
    """Arrays recorded from a FourStateMPC closed-loop run."""

    t_s: np.ndarray
    states: np.ndarray
    delta: np.ndarray
    solver_status: list[str]
    solver_iterations: np.ndarray
    labels: np.ndarray
    reference_x: np.ndarray
    reference_y: np.ndarray
    reference_theta: np.ndarray
    reference_s: np.ndarray
    reference_direction: np.ndarray
    truck_rear_x: np.ndarray
    truck_rear_y: np.ndarray
    hitch_x: np.ndarray
    hitch_y: np.ndarray
    psi1: np.ndarray
    gamma: np.ndarray
    errors_m: np.ndarray
    heading_errors_rad: np.ndarray

    def summary(self) -> dict:
        """Return a compact tracking summary."""
        finite_errors = self.errors_m[np.isfinite(self.errors_m)]
        finite_heading = self.heading_errors_rad[np.isfinite(self.heading_errors_rad)]
        return {
            "steps": int(self.delta.size),
            "duration_s": float(self.t_s[-1]) if self.t_s.size else 0.0,
            "path_length_m": float(self.reference_s[-1] - self.reference_s[0]),
            "terminal_error_m": float(finite_errors[-1]) if finite_errors.size else float("nan"),
            "max_error_m": float(np.max(finite_errors)) if finite_errors.size else float("nan"),
            "max_heading_error_deg": float(np.rad2deg(np.max(np.abs(finite_heading)))) if finite_heading.size else float("nan"),
            "solver_succeeded": bool(all(status in ("solved", "solved inaccurate") for status in self.solver_status)),
            "max_solver_iterations": int(np.max(self.solver_iterations)) if self.solver_iterations.size else 0,
            "final_state": self.states[-1].tolist(),
        }


def run_closed_loop_path(
    path: PathReference,
    V1_reference: float,
    config: FourStateMpcConfig | None = None,
    steps: int = 100,
    initial_state=None,
) -> ClosedLoopResult:
    """Run a compact closed-loop case for tests and examples."""
    config = config or FourStateMpcConfig()
    controller = FourStateMpcController(config)
    X = np.asarray(initial_state if initial_state is not None else [path.x[0], path.y[0], path.theta[0], 0.0], dtype=float)
    delta_prev = 0.0
    search_start_idx = 0
    states = np.zeros((steps + 1, 4))
    delta = np.zeros(steps)
    labels = np.zeros(steps)
    solver_iterations = np.zeros(steps, dtype=int)
    truck_rear_x = np.zeros(steps + 1)
    truck_rear_y = np.zeros(steps + 1)
    hitch_x = np.zeros(steps + 1)
    hitch_y = np.zeros(steps + 1)
    psi1 = np.zeros(steps + 1)
    gamma = np.zeros(steps + 1)
    errors_m = np.zeros(steps + 1)
    heading_errors = np.zeros(steps + 1)
    statuses: list[str] = []
    states[0] = X
    _record_measurement_arrays(0, X, V1_reference, path, config, truck_rear_x, truck_rear_y, hitch_x, hitch_y, psi1, gamma, errors_m, heading_errors)
    for step in range(steps):
        output = controller.step(X, delta_prev, V1_reference, path, search_start_idx)
        delta_prev = output.command.delta
        search_start_idx = output.search_start_idx
        X = propagate_state(X, delta_prev, output.command.V1, config)
        states[step + 1] = X
        delta[step] = delta_prev
        labels[step] = output.debug["active_label"]
        statuses.append(output.debug["solver_status"])
        solver_iterations[step] = int(output.debug["solver_iterations"])
        _record_measurement_arrays(
            step + 1,
            X,
            output.command.V1,
            path,
            config,
            truck_rear_x,
            truck_rear_y,
            hitch_x,
            hitch_y,
            psi1,
            gamma,
            errors_m,
            heading_errors,
        )
    return ClosedLoopResult(
        t_s=np.arange(steps + 1) * config.Ts,
        states=states,
        delta=delta,
        solver_status=statuses,
        solver_iterations=solver_iterations,
        labels=labels,
        reference_x=path.x,
        reference_y=path.y,
        reference_theta=path.theta,
        reference_s=path.s,
        reference_direction=path.direction,
        truck_rear_x=truck_rear_x,
        truck_rear_y=truck_rear_y,
        hitch_x=hitch_x,
        hitch_y=hitch_y,
        psi1=psi1,
        gamma=gamma,
        errors_m=errors_m,
        heading_errors_rad=heading_errors,
    )


def _record_measurement_arrays(
    idx: int,
    X,
    V1: float,
    path: PathReference,
    config: FourStateMpcConfig,
    truck_rear_x,
    truck_rear_y,
    hitch_x,
    hitch_y,
    psi1,
    gamma,
    errors_m,
    heading_errors,
) -> None:
    measurement = measurement_from_state(X, V1, config.geom)
    truck_rear_x[idx] = measurement.x1
    truck_rear_y[idx] = measurement.y1
    hitch_x[idx] = measurement.xh
    hitch_y[idx] = measurement.yh
    psi1[idx] = measurement.psi1
    gamma[idx] = measurement.gamma
    closest = _nearest_path_index(measurement.x2, measurement.y2, path)
    errors_m[idx] = float(np.hypot(measurement.x2 - path.x[closest], measurement.y2 - path.y[closest]))
    heading_errors[idx] = wrap_to_pi_float(measurement.psi2 - float(path.theta[closest]))


def _nearest_path_index(x: float, y: float, path: PathReference) -> int:
    return int(np.argmin(np.hypot(path.x - x, path.y - y)))
