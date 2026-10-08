# AGENTS.md

## Project Overview

This repo contains the Python port of the four-state truck-trailer MPC prototype
from `../MPC_script_Rev2/`.

The main artifact is an importable controller library under
`src/four_state_mpc/`. Keep controller logic separate from demos, plotting,
simulation experiments, and validation scaffolding.

## Critical Conventions

- Preserve `gamma = psi1 - psi2`.
- Four-state MPC state is `[X2, Y2, psi2, gamma]`.
- MPC input is physical truck front steering `delta`.
- `V1` is the signed truck rear-axle longitudinal speed.
- `delta` is the physical truck front steering angle.
- Use `atan2(y, x)` for angle recovery.
- Compute angle differences first, then wrap.
- Do not wrap angles inside `sin()` or `cos()`.
- Do not tune weights, constraints, horizons, rate limits, lookahead distances,
  geometry values, or path conventions unless explicitly requested.

## Architecture Rules

- Keep the controller package importable and readable.
- The controller consumes `PathReference` arrays from a planner/demo layer.
- Do not put planner logic in the controller core.
- Do not put plotting in the controller core.
- Keep solver-specific code isolated in `qp_solver.py`.
- Prefer explicit dataclasses and small functions over script-style modules.

## Python Workflow

Before claiming success, run at least:

```bash
python tests/run_smoke.py
```

When dependencies are installed, also run:

```bash
pip install -e ".[dev]"
pytest
python examples/run_basic_cases.py
```

If SciPy, OSQP, or pytest are unavailable, say exactly which checks could not
run and which dependency is missing.
