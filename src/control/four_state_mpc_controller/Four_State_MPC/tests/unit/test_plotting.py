"""Smoke tests for validation plotting helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from four_state_mpc import FourStateMpcConfig
from validation.closed_loop import run_closed_loop_path
from validation.path_generation import direction_sign, make_validation_path
from validation.plotting import animate_tracking, plot_diagnostics


def test_plotting_and_animation_construct_without_display():
    config = FourStateMpcConfig(N=8)
    path = make_validation_path("sinusoid", "forward", ds=0.5)
    result = run_closed_loop_path(path, direction_sign("forward"), config, steps=5)
    figures = plot_diagnostics(result, config)
    animation = animate_tracking(result, config, max_frames=5)
    assert set(figures.as_dict()) == {"path_tracking", "tracking_errors", "steering", "motion"}
    assert type(animation).__name__ == "FuncAnimation"
