"""Run one closed-loop FourStateMPC validation case with plots and animation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from four_state_mpc import FourStateMpcConfig, load_controller_config
from validation.closed_loop import run_closed_loop_path
from validation.path_generation import direction_sign, make_validation_path


PATH_TYPE = "sinusoid"
DIRECTION = "forward"
N_STEPS = None
SPEED_MPS = 0.6
PATH_SAMPLE_SPACING_M = 0.2
CONFIG_PATH = "configs/default.yaml"
SHOW_FIGURES = True
SHOW_ANIMATION = True
ANIMATION_INTERVAL_MS = 8
ANIMATION_MAX_FRAMES = 350
SAVE_RESULTS = False
SAVE_FIGURES = False
OUTPUT_DIR = "outputs/validation"


@dataclass(frozen=True)
class ValidationRunOptions:
    """CLI options for one validation run."""

    path: str = PATH_TYPE
    direction: str = DIRECTION
    steps: int | None = N_STEPS
    speed_mps: float = SPEED_MPS
    ds: float = PATH_SAMPLE_SPACING_M
    config: str = CONFIG_PATH
    show_figures: bool = SHOW_FIGURES
    show_animation: bool = SHOW_ANIMATION
    animation_interval_ms: int = ANIMATION_INTERVAL_MS
    animation_max_frames: int | None = ANIMATION_MAX_FRAMES
    save_results: bool = SAVE_RESULTS
    save_figures: bool = SAVE_FIGURES
    output_dir: str = OUTPUT_DIR


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_controller_config(args.config)
    result = run_case(args, config)
    print_summary(args, result.summary())

    output_dir = None
    if args.save_results or args.save_figures:
        output_dir = make_output_dir(args, Path(args.output_dir))
    if args.save_results:
        save_result(result, output_dir)
        print(f"Saved validation result: {output_dir}")
    if args.show_figures or args.show_animation or args.save_figures:
        render_visuals(result, config, args, output_dir)
    return 0


def parse_args(argv=None) -> ValidationRunOptions:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", choices=["line", "straight", "merge", "circle", "sinusoid", "sinusoidal", "spline", "parkingfr"], default=PATH_TYPE)
    parser.add_argument("--direction", choices=["forward", "reverse"], default=DIRECTION)
    parser.add_argument("--steps", type=_steps_arg, default="auto", help="Simulation steps, or 'auto' to cover the path.")
    parser.add_argument("--speed-mps", type=float, default=SPEED_MPS, help="Unsigned speed magnitude for validation runs.")
    parser.add_argument("--ds", type=float, default=PATH_SAMPLE_SPACING_M)
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--show-figures", action=argparse.BooleanOptionalAction, default=SHOW_FIGURES)
    parser.add_argument("--show-animation", action=argparse.BooleanOptionalAction, default=SHOW_ANIMATION)
    parser.add_argument("--animation-interval-ms", type=int, default=ANIMATION_INTERVAL_MS)
    parser.add_argument("--animation-max-frames", type=int, default=ANIMATION_MAX_FRAMES)
    parser.add_argument("--save-results", action="store_true", default=SAVE_RESULTS)
    parser.add_argument("--save-figures", action="store_true", default=SAVE_FIGURES)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    return ValidationRunOptions(**vars(parser.parse_args(argv)))


def run_case(args: ValidationRunOptions, config: FourStateMpcConfig | None = None):
    config = config or load_controller_config(args.config)
    path = make_validation_path(args.path, args.direction, args.ds)
    speed = abs(args.speed_mps)
    if speed <= 0.0:
        raise ValueError("--speed-mps must be positive.")
    steps = resolve_steps(args.steps, path, config, speed)
    V1_reference = direction_sign(args.direction) * speed
    return run_closed_loop_path(path, V1_reference, config, steps)


def render_visuals(result, config: FourStateMpcConfig, args: ValidationRunOptions, output_dir: Path | None = None):
    from validation.plotting import animate_tracking, plot_diagnostics, save_figures, show_visuals

    figures = None
    if args.show_figures or args.save_figures:
        figures = plot_diagnostics(result, config)
    if args.save_figures:
        save_figures(figures, output_dir)
        print(f"Saved validation figures: {output_dir}")
    animation = None
    if args.show_animation:
        animation = animate_tracking(
            result,
            config,
            interval_ms=args.animation_interval_ms,
            max_frames=args.animation_max_frames,
        )
    if args.show_figures or args.show_animation:
        show_visuals()
    return figures, animation


def print_summary(args: ValidationRunOptions, summary: dict) -> None:
    print("\nFourStateMPC closed-loop validation")
    print(f"  case: {args.path}_{args.direction}")
    print(f"  speed: {args.speed_mps:.3f} m/s")
    print(f"  steps: {summary['steps']}")
    print(f"  duration: {summary['duration_s']:.2f} s")
    print(f"  path length: {summary['path_length_m']:.3f} m")
    print(f"  terminal error: {summary['terminal_error_m']:.3f} m")
    print(f"  max error: {summary['max_error_m']:.3f} m")
    print(f"  max heading error: {summary['max_heading_error_deg']:.3f} deg")
    print(
        "  solver: "
        f"{'solved all steps' if summary['solver_succeeded'] else 'failed/non-solved step present'}, "
        f"max iter {summary['max_solver_iterations']}"
    )
    print(f"  final state [X2, Y2, psi2, gamma]: {summary['final_state']}")


def resolve_steps(requested_steps: int | None, path, config: FourStateMpcConfig, speed_mps: float) -> int:
    """Resolve requested steps, using path length and speed when set to auto."""
    if requested_steps is not None:
        return int(requested_steps)
    path_length = float(path.s[-1] - path.s[0])
    seconds = 1.15 * path_length / max(speed_mps, np.finfo(float).eps)
    return max(1, int(np.ceil(seconds / config.Ts)))


def _steps_arg(value: str) -> int | None:
    if str(value).lower() == "auto":
        return None
    steps = int(value)
    if steps <= 0:
        raise argparse.ArgumentTypeError("--steps must be positive or 'auto'.")
    return steps


def make_output_dir(args: ValidationRunOptions, output_root: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_root / f"{timestamp}_{args.path}_{args.direction}"
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def save_result(result, output_dir: Path) -> None:
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result.summary(), handle, indent=2)
    np.savez(
        output_dir / "timeseries.npz",
        t_s=result.t_s,
        states=result.states,
        delta=result.delta,
        labels=result.labels,
        solver_status=np.asarray(result.solver_status, dtype=object),
        solver_iterations=result.solver_iterations,
        reference_x=result.reference_x,
        reference_y=result.reference_y,
        reference_theta=result.reference_theta,
        reference_s=result.reference_s,
        reference_direction=result.reference_direction,
        truck_rear_x=result.truck_rear_x,
        truck_rear_y=result.truck_rear_y,
        hitch_x=result.hitch_x,
        hitch_y=result.hitch_y,
        psi1=result.psi1,
        gamma=result.gamma,
        errors_m=result.errors_m,
        heading_errors_rad=result.heading_errors_rad,
    )


if __name__ == "__main__":
    raise SystemExit(main())
