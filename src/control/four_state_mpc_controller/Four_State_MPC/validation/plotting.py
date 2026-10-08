"""MATLAB-style plotting and animation helpers for FourStateMPC validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from four_state_mpc import FourStateMpcConfig

from validation.closed_loop import ClosedLoopResult


@dataclass(frozen=True)
class ValidationFigures:
    """Figures produced for a closed-loop run."""

    path_tracking: object
    tracking_errors: object
    steering: object
    motion: object

    def as_dict(self) -> dict[str, object]:
        return {
            "path_tracking": self.path_tracking,
            "tracking_errors": self.tracking_errors,
            "steering": self.steering,
            "motion": self.motion,
        }


def plot_diagnostics(result: ClosedLoopResult, config: FourStateMpcConfig) -> ValidationFigures:
    """Create the standard diagnostic figure set."""
    return ValidationFigures(
        path_tracking=plot_path_tracking(result),
        tracking_errors=_plot_tracking_errors(result),
        steering=_plot_steering(result, config),
        motion=_plot_motion(result),
    )


def plot_path_tracking(result: ClosedLoopResult):
    """Plot reference and actual trailer-rear paths."""
    plt = _pyplot()
    fig, ax = plt.subplots(num="FourStateMPC Path Tracking", figsize=(10.5, 6.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(
        result.reference_x,
        result.reference_y,
        "--",
        color=(0.45, 0.45, 0.45),
        linewidth=2.8,
        label="Reference Path",
    )
    ax.plot(
        result.states[:, 0],
        result.states[:, 1],
        "-",
        color=(0.0, 0.30, 0.85),
        linewidth=2.8,
        label="Actual Trailer Path",
    )
    ax.plot(result.states[0, 0], result.states[0, 1], "o", color=(0.0, 0.55, 0.2), label="Start")
    ax.plot(result.states[-1, 0], result.states[-1, 1], "s", color=(0.85, 0.15, 0.1), label="End")
    ax.set_title("FourStateMPC Trailer Path Tracking", fontsize=16, fontweight="bold")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.axis("equal")
    _style_single_axis(ax)
    _style_legend(ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.88), borderaxespad=0.0))
    fig.tight_layout()
    return fig


def animate_tracking(
    result: ClosedLoopResult,
    config: FourStateMpcConfig,
    *,
    interval_ms: int = 15,
    max_frames: int | None = 800,
):
    """Create a simple truck-trailer path-tracking animation."""
    plt = _pyplot()
    animation = _animation_module()
    frames = _animation_frames(result, max_frames)
    body = _body_dimensions(config)

    fig, ax = plt.subplots(num="FourStateMPC Animation", figsize=(14.0, 7.0))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    (reference_line,) = ax.plot(
        result.reference_x,
        result.reference_y,
        ":",
        color=(0.74, 0.74, 0.74),
        linewidth=2.8,
        label="Reference Path",
    )
    (trace_line,) = ax.plot([], [], "-", color=(0.22, 0.70, 1.0), linewidth=3.0, label="Trailer Rear Path")
    (hitch_line,) = ax.plot([], [], "-", color=(1.0, 0.82, 0.25), linewidth=1.7, label="Hitch Link")
    (hitch_marker,) = ax.plot([], [], "o", markerfacecolor=(1.0, 0.82, 0.25), markeredgecolor="white", markersize=6)
    trailer_patch = plt.Polygon(
        np.zeros((4, 2)),
        closed=True,
        facecolor=(0.72, 0.72, 0.72, 0.42),
        edgecolor=(0.88, 0.88, 0.88),
        linewidth=2.0,
        label="Trailer Body",
    )
    truck_patch = plt.Polygon(
        np.zeros((4, 2)),
        closed=True,
        facecolor=(0.12, 0.72, 0.86, 0.38),
        edgecolor=(0.44, 0.92, 1.0),
        linewidth=2.0,
        label="Truck Body",
    )
    ax.add_patch(trailer_patch)
    ax.add_patch(truck_patch)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    _style_dark_axis(ax)
    _set_path_limits(ax, result, body)
    _style_legend(
        ax.legend(
            handles=[reference_line, trace_line, hitch_line, trailer_patch, truck_patch],
            loc="center left",
            bbox_to_anchor=(1.01, 0.78),
            borderaxespad=0.0,
        )
    )
    fig.subplots_adjust(left=0.055, right=0.84, bottom=0.105, top=0.9)

    def update(frame_idx: int):
        trace_line.set_data(result.states[: frame_idx + 1, 0], result.states[: frame_idx + 1, 1])
        hitch_line.set_data(
            [result.truck_rear_x[frame_idx], result.hitch_x[frame_idx], result.states[frame_idx, 0]],
            [result.truck_rear_y[frame_idx], result.hitch_y[frame_idx], result.states[frame_idx, 1]],
        )
        hitch_marker.set_data([result.hitch_x[frame_idx]], [result.hitch_y[frame_idx]])
        trailer_patch.set_xy(
            _body_polygon(
                result.states[frame_idx, 0],
                result.states[frame_idx, 1],
                result.states[frame_idx, 2],
                body.trailer_front,
                body.trailer_rear,
                body.trailer_width,
            )
        )
        truck_patch.set_xy(
            _body_polygon(
                result.truck_rear_x[frame_idx],
                result.truck_rear_y[frame_idx],
                result.psi1[frame_idx],
                body.truck_front,
                body.truck_rear,
                body.truck_width,
            )
        )
        ax.set_title(
            f"FourStateMPC Vehicle and Path Tracking | t = {result.t_s[frame_idx]:.2f} s",
            fontsize=14,
            fontweight="bold",
            color="white",
        )
        return trace_line, hitch_line, hitch_marker, trailer_patch, truck_patch

    return animation.FuncAnimation(fig, update, frames=frames, interval=interval_ms, blit=False, repeat=False)


def save_figures(figures: ValidationFigures, output_dir) -> None:
    """Save validation figures as PNG files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.as_dict().items():
        fig.savefig(output_dir / f"{name}.png", dpi=150, bbox_inches="tight")


def show_visuals() -> None:
    """Show open Matplotlib figures and animations."""
    _pyplot().show()


def _plot_tracking_errors(result: ClosedLoopResult):
    plt = _pyplot()
    fig, axes = plt.subplots(2, 1, num="FourStateMPC Tracking Errors", figsize=(9.5, 6.0), sharex=True)
    _style_white_figure(fig, axes)
    axes[0].plot(result.t_s, result.errors_m, color=(0.0, 0.25, 0.95), linewidth=2.0)
    axes[0].set_ylabel("Position error [m]")
    axes[1].plot(result.t_s, np.rad2deg(result.heading_errors_rad), color=(0.85, 0.20, 0.10), linewidth=2.0)
    axes[1].set_ylabel("Heading error [deg]")
    axes[1].set_xlabel("Time [s]")
    fig.suptitle("FourStateMPC Tracking Errors", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return fig


def _plot_steering(result: ClosedLoopResult, config: FourStateMpcConfig):
    plt = _pyplot()
    fig, ax = plt.subplots(num="FourStateMPC Steering", figsize=(10.5, 4.8))
    fig.patch.set_facecolor("white")
    _style_single_axis(ax)
    t_u = result.t_s[:-1]
    ax.plot(t_u, np.rad2deg(result.delta), color=(0.0, 0.25, 0.95), linewidth=2.0, label="delta")
    ax.axhline(np.rad2deg(config.umax), color=(0.85, 0.15, 0.1), linestyle="--", linewidth=1.3, label="Limits")
    ax.axhline(np.rad2deg(config.umin), color=(0.85, 0.15, 0.1), linestyle="--", linewidth=1.3)
    ax.set_title("FourStateMPC Steering Command", fontsize=15, fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Steering [deg]")
    _style_legend(ax.legend(loc="center right"))
    fig.tight_layout()
    return fig


def _plot_motion(result: ClosedLoopResult):
    plt = _pyplot()
    fig, axes = plt.subplots(3, 1, num="FourStateMPC Motion", figsize=(10.5, 7.0), sharex=True)
    _style_white_figure(fig, axes)
    axes[0].plot(result.t_s, np.rad2deg(result.states[:, 2]), color=(0.0, 0.25, 0.95), linewidth=2.0, label="psi2")
    axes[0].plot(result.t_s, np.rad2deg(result.psi1), "--", color=(0.85, 0.20, 0.10), linewidth=1.8, label="psi1")
    axes[0].set_ylabel("Heading [deg]")
    _style_legend(axes[0].legend(loc="center right"))
    axes[1].plot(result.t_s, np.rad2deg(result.gamma), color=(0.10, 0.65, 0.25), linewidth=2.0)
    axes[1].set_ylabel("gamma [deg]")
    axes[2].step(result.t_s[:-1], result.labels, where="post", color=(0.42, 0.22, 0.85), linewidth=2.0)
    axes[2].set_ylabel("Segment label")
    axes[2].set_xlabel("Time [s]")
    fig.suptitle("FourStateMPC Motion Diagnostics", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return fig


def _style_white_figure(fig, axes) -> None:
    fig.patch.set_facecolor("white")
    for ax in np.ravel(axes):
        _style_single_axis(ax)


def _style_single_axis(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color=(0.90, 0.90, 0.90), linewidth=0.8)
    ax.tick_params(direction="in", top=True, right=True)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.9)


def _style_dark_axis(ax) -> None:
    ax.set_facecolor("black")
    ax.grid(True, color=(0.25, 0.25, 0.25), linewidth=1.0, alpha=0.7)
    ax.tick_params(direction="in", top=True, right=True, colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    for spine in ax.spines.values():
        spine.set_color((0.74, 0.74, 0.74))
        spine.set_linewidth(1.2)


def _style_legend(legend) -> None:
    if legend is None:
        return
    legend.get_frame().set_facecolor("black")
    legend.get_frame().set_edgecolor((0.55, 0.55, 0.55))
    for text in legend.get_texts():
        text.set_color("white")


@dataclass(frozen=True)
class _BodyDimensions:
    trailer_front: float
    trailer_rear: float
    trailer_width: float
    truck_front: float
    truck_rear: float
    truck_width: float


def _body_dimensions(config: FourStateMpcConfig) -> _BodyDimensions:
    return _BodyDimensions(
        trailer_front=config.geom.L2,
        trailer_rear=max(0.8, 0.10 * config.geom.L2),
        trailer_width=2.6,
        truck_front=config.geom.L1 + max(0.9, 0.30 * config.geom.L1),
        truck_rear=max(0.8, 0.25 * config.geom.L1),
        truck_width=2.4,
    )


def _set_path_limits(ax, result: ClosedLoopResult, body: _BodyDimensions) -> None:
    x_values = np.concatenate([result.reference_x, result.states[:, 0], result.truck_rear_x, result.hitch_x])
    y_values = np.concatenate([result.reference_y, result.states[:, 1], result.truck_rear_y, result.hitch_y])
    pad_x = max(4.0, 0.08 * (np.max(x_values) - np.min(x_values)), 0.5 * body.truck_front)
    pad_y = max(4.0, 0.08 * (np.max(y_values) - np.min(y_values)), 0.5 * body.truck_front)
    ax.set_xlim(float(np.min(x_values) - pad_x), float(np.max(x_values) + pad_x))
    ax.set_ylim(float(np.min(y_values) - pad_y), float(np.max(y_values) + pad_y))


def _body_polygon(x_anchor: float, y_anchor: float, heading: float, front: float, rear: float, width: float) -> np.ndarray:
    longitudinal = np.array([np.cos(heading), np.sin(heading)])
    lateral = np.array([-np.sin(heading), np.cos(heading)])
    anchor = np.array([x_anchor, y_anchor], dtype=float)
    front_center = anchor + front * longitudinal
    rear_center = anchor - rear * longitudinal
    half_width = 0.5 * width
    return np.vstack(
        [
            front_center + half_width * lateral,
            front_center - half_width * lateral,
            rear_center - half_width * lateral,
            rear_center + half_width * lateral,
        ]
    )


def _animation_frames(result: ClosedLoopResult, max_frames: int | None) -> np.ndarray:
    frame_count = result.states.shape[0]
    if max_frames is None or frame_count <= max_frames:
        return np.arange(frame_count)
    return np.unique(np.linspace(0, frame_count - 1, max_frames, dtype=int))


def _pyplot():
    import matplotlib.pyplot as plt

    return plt


def _animation_module():
    import matplotlib.animation as animation

    return animation
