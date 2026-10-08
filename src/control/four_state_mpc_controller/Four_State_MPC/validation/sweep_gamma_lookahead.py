"""Sweep gamma-reference lookahead distances and rank tracking quality."""

from __future__ import annotations

import argparse
from dataclasses import replace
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
from validation.run_closed_loop_case import resolve_steps


DEFAULT_LOOKAHEADS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)


def main(argv=None) -> int:
    args = parse_args(argv)
    base_config = load_controller_config(args.config)
    speed = abs(args.speed_mps)
    if speed <= 0.0:
        raise ValueError("--speed-mps must be positive.")
    path_names = args.paths if args.paths else [args.path]

    rows = []
    for lookahead_m in args.lookaheads:
        config = replace(base_config, Llook=float(lookahead_m))
        case_metrics = []
        for path_name in path_names:
            path = make_validation_path(path_name, args.direction, args.ds)
            steps = resolve_steps(args.steps, path, base_config, speed)
            V1_reference = direction_sign(args.direction) * speed
            result = run_closed_loop_path(path, V1_reference, config, steps)
            metrics = compute_metrics(result)
            metrics["path"] = path_name
            case_metrics.append(metrics)
            if len(path_names) == 1:
                print(format_case_row(float(lookahead_m), metrics))
        aggregate = aggregate_metrics(case_metrics)
        rows.append({"Llook": float(lookahead_m), "cases": case_metrics, **aggregate})
        if len(path_names) > 1:
            print(format_row(rows[-1]))

    best = min(rows, key=lambda row: row["score"])
    print("\nBest gamma_ref lookahead")
    print(format_row(best))
    if len(path_names) > 1:
        for case in best["cases"]:
            print("  " + format_case_row(best["Llook"], case))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", choices=["line", "straight", "merge", "circle", "sinusoid", "sinusoidal", "spline", "parkingfr"], default="sinusoid")
    parser.add_argument("--paths", nargs="+", choices=["line", "straight", "merge", "circle", "sinusoid", "sinusoidal", "spline", "parkingfr"])
    parser.add_argument("--direction", choices=["forward", "reverse"], default="forward")
    parser.add_argument("--steps", type=_steps_arg, default=800, help="Simulation steps, or 'auto'.")
    parser.add_argument("--ds", type=float, default=0.2)
    parser.add_argument("--speed-mps", type=float, default=1.0)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--lookaheads", nargs="+", type=float, default=list(DEFAULT_LOOKAHEADS))
    return parser.parse_args(argv)


def compute_metrics(result):
    errors = np.asarray(result.errors_m, dtype=float)
    heading = np.abs(np.asarray(result.heading_errors_rad, dtype=float))
    gamma = np.abs(np.asarray(result.gamma, dtype=float))
    finite_errors = errors[np.isfinite(errors)]
    finite_heading = heading[np.isfinite(heading)]
    finite_gamma = gamma[np.isfinite(gamma)]
    rms_error = float(np.sqrt(np.mean(finite_errors**2))) if finite_errors.size else float("inf")
    max_error = float(np.max(finite_errors)) if finite_errors.size else float("inf")
    terminal_error = float(finite_errors[-1]) if finite_errors.size else float("inf")
    max_heading_deg = float(np.rad2deg(np.max(finite_heading))) if finite_heading.size else float("inf")
    max_gamma_deg = float(np.rad2deg(np.max(finite_gamma))) if finite_gamma.size else float("inf")
    solver_ok = all(status in ("solved", "solved inaccurate") for status in result.solver_status)
    score = rms_error + 0.25 * terminal_error + 0.05 * max_error + 0.01 * max_heading_deg
    if not solver_ok:
        score += 1e6
    return {
        "rms_error": rms_error,
        "max_error": max_error,
        "terminal_error": terminal_error,
        "max_heading_deg": max_heading_deg,
        "max_gamma_deg": max_gamma_deg,
        "solver_ok": solver_ok,
        "score": float(score),
    }


def aggregate_metrics(case_metrics):
    """Aggregate metrics across multiple paths for one lookahead value."""
    return {
        "rms_error": float(np.mean([metrics["rms_error"] for metrics in case_metrics])),
        "max_error": float(np.max([metrics["max_error"] for metrics in case_metrics])),
        "terminal_error": float(np.mean([metrics["terminal_error"] for metrics in case_metrics])),
        "max_heading_deg": float(np.max([metrics["max_heading_deg"] for metrics in case_metrics])),
        "max_gamma_deg": float(np.max([metrics["max_gamma_deg"] for metrics in case_metrics])),
        "solver_ok": bool(all(metrics["solver_ok"] for metrics in case_metrics)),
        "score": float(np.mean([metrics["score"] for metrics in case_metrics])),
    }


def format_row(row) -> str:
    return (
        f"Llook={row['Llook']:>4.1f} m | "
        f"avg_rms={row['rms_error']:>7.3f} m | "
        f"max={row['max_error']:>7.3f} m | "
        f"avg_terminal={row['terminal_error']:>7.3f} m | "
        f"max_head={row['max_heading_deg']:>7.2f} deg | "
        f"max_gamma={row['max_gamma_deg']:>7.2f} deg | "
        f"solver={'ok' if row['solver_ok'] else 'FAIL'} | "
        f"score={row['score']:>8.3f}"
    )


def format_case_row(lookahead_m: float, row) -> str:
    path = f"{row['path']} | " if "path" in row else ""
    return (
        f"{path}Llook={lookahead_m:>4.1f} m | "
        f"rms={row['rms_error']:>7.3f} m | "
        f"max={row['max_error']:>7.3f} m | "
        f"terminal={row['terminal_error']:>7.3f} m | "
        f"max_head={row['max_heading_deg']:>7.2f} deg | "
        f"max_gamma={row['max_gamma_deg']:>7.2f} deg | "
        f"solver={'ok' if row['solver_ok'] else 'FAIL'} | "
        f"score={row['score']:>8.3f}"
    )


def _steps_arg(value: str) -> int | None:
    if str(value).lower() == "auto":
        return None
    steps = int(value)
    if steps <= 0:
        raise argparse.ArgumentTypeError("--steps must be positive or 'auto'.")
    return steps


if __name__ == "__main__":
    raise SystemExit(main())
