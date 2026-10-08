"""Lightweight smoke checks for joint-input error-state FourStateMPC."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from four_state_mpc import FourStateMpcConfig, FourStateMpcController, PathReference, load_controller_config
from four_state_mpc.models import propagate_state
from four_state_mpc.two_input_model import build_affine_v1_input_model
from validation.path_generation import make_validation_path


def check(condition: bool, message: str):
    if not condition:
        raise AssertionError(message)
    print(f"ok - {message}")


def main() -> int:
    config = FourStateMpcConfig(N=8)
    loaded = load_controller_config(ROOT / "configs" / "default.yaml")
    check(loaded.nx == 4 and loaded.nu == 2, "config loader returns four-state/two-input dimensions")
    path = make_validation_path("sinusoid", "forward", ds=0.25)
    check(isinstance(path, PathReference), "validation path creates PathReference")
    X0 = np.array([path.x[0], path.y[0], path.theta[0], 0.0])
    model = build_affine_v1_input_model(X0, 0.0, 1.0, config)
    check(model.Ad.shape == (4, 4), "physical discrete A shape")
    check(model.Bd.shape == (4, 2), "physical discrete B shape")
    controller = FourStateMpcController(config)
    output = controller.step(X0, 0.0, 1.0, path)
    check(output.debug["cost_formulation"] == "path_aligned_3_state_error", "path-aligned error cost selected")
    check(output.debug["error_state"].shape == (3,), "current error state has three components")
    check(output.debug["error_prediction"].error_Bu.shape == (3 * config.N, 2 * config.N), "error prediction retains two inputs")
    check(np.isfinite(output.command.delta), "controller delta finite")
    check(np.isfinite(output.command.V1), "controller speed finite")
    check(output.debug["solver_status"] in ("solved", "solved inaccurate"), "solver status exposed")
    X1 = propagate_state(X0, output.command.delta, output.command.V1, config)
    check(np.all(np.isfinite(X1)), "plant propagation finite")
    reverse_path = make_validation_path("line", "reverse", ds=0.25)
    reverse_output = controller.step(
        np.array([reverse_path.x[0], reverse_path.y[0], reverse_path.theta[0], 0.0]),
        0.0, -1.0, reverse_path,
    )
    check(reverse_output.debug["weight_mode"] == "reverse", "reverse sign selects reverse weights")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
