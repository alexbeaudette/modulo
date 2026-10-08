"""Run a few compact FourStateMPC validation cases."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from four_state_mpc import FourStateMpcConfig
from validation.closed_loop import run_closed_loop_path
from validation.path_generation import direction_sign, make_validation_path


def main() -> int:
    config = FourStateMpcConfig(N=12)
    cases = [
        ("line", "forward"),
        ("sinusoid", "forward"),
        ("spline", "forward"),
        ("merge", "forward"),
        ("line", "reverse"),
    ]
    for path_kind, direction in cases:
        path = make_validation_path(path_kind, direction, ds=0.25)
        result = run_closed_loop_path(path, direction_sign(direction), config, steps=20)
        summary = result.summary()
        print(
            f"{path_kind}_{direction}: final=({result.states[-1,0]:.2f}, "
            f"{result.states[-1,1]:.2f}), max_error={summary['max_error_m']:.3f}, "
            f"solver={result.solver_status[-1]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
