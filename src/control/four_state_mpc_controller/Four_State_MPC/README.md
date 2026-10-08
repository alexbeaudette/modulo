# FourStateMPC

Python controller package for the four-state truck-trailer MPC prototype from
`../MPC_script_Rev2/`.

The controller state is:

```text
[X2, Y2, psi2, gamma]
```

The controller input is the physical truck steering angle `delta`, with signed
truck rear-axle speed `V1_reference` supplied by the caller.

Current validation defaults use `Ts = 0.05 s`, `N = 40`, and `Llook = 3.0 m`.

## Layout

- `src/four_state_mpc/`: importable controller package
- `configs/`: default YAML controller configuration
- `examples/`: small runnable demos
- `validation/`: test-only path generation and closed-loop helpers
- `tests/`: smoke and unit tests

## Quick Start

```bash
pip install -e ".[dev]"
python tests/run_smoke.py
python examples/run_basic_cases.py
```

Path generation is intentionally validation/demo scaffolding. The controller
core consumes `PathReference` objects and does not own planner logic.

## Plot And Animate A Tracking Case

```bash
python validation/run_closed_loop_case.py --path sinusoid --direction forward
```

The validation runner defaults to `--steps auto` and `--speed-mps 1.0`, so it
chooses enough simulation steps to cover the path and then skips animation
frames for faster playback.

Useful noninteractive checks:

```bash
python validation/run_closed_loop_case.py --path spline --direction forward --steps auto --speed-mps 1.0 --no-show-figures --no-show-animation --save-figures
python validation/run_closed_loop_case.py --path sinusoid --direction forward --steps auto --speed-mps 1.0 --no-show-animation
```

For a short debug run, override the automatic path-length run:

```bash
python validation/run_closed_loop_case.py --path spline --steps 300 --no-show-animation
```

To sweep gamma-reference lookahead distances:

```bash
python validation/sweep_gamma_lookahead.py --path sinusoid --steps 800
python validation/sweep_gamma_lookahead.py --path spline --steps 800 --lookaheads 1.0 1.5 2.0 3.0 4.0 5.0
python validation/sweep_gamma_lookahead.py --paths sinusoid spline --steps 800
```

Supported validation paths include `line`, `straight`, `merge`, `circle`,
`sinusoid`, `spline`, and `parkingfr`.
