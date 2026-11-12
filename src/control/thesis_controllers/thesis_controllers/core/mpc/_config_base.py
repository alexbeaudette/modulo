"""Typed configuration defaults for the four-state MPC controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Geometry:
    """Truck-trailer geometry for the front-hitch prototype."""

    L1: float = 3.261
    L1c: float = 0.261
    L2: float = 10.0


@dataclass(frozen=True)
class FourStateMpcConfig:
    """Controller tuning and solver settings ported from `parameters.m`."""

    geom: Geometry = field(default_factory=Geometry)
    Llook: float = 2.7
    gamma_lookahead_mode: Literal["fixed", "adaptive_curvature"] = "fixed"
    adaptive_gamma_curvature_gain: float = 2.0
    adaptive_gamma_curvature_window_m: float | None = None
    adaptive_gamma_lookahead_min_m: float | None = None
    adaptive_gamma_lookahead_max_m: float | None = None
    adaptive_gamma_lookahead_min_L2_ratio: float = 0.15
    adaptive_gamma_lookahead_max_L2_ratio: float = 0.45
    Ts: float = 0.05
    nx: int = 4
    nu: int = 1
    N: int = 40
    umin: float = -np.pi / 6.0
    umax: float = np.pi / 6.0
    max_steer_rate_radps: float = np.deg2rad(20.0)
    Q_fwd: np.ndarray = field(default_factory=lambda: np.diag([200.0, 50.0, 90.0]))  # e_y, e_psi, e_gamma
    Q_rev: np.ndarray = field(default_factory=lambda: np.diag([100.0, 50.0, 150.0]))
    Q_forward_correction_fwd: np.ndarray = field(default_factory=lambda: np.diag([50.0, 100.0, 0.0]))
    R: float = 15.0
    P: float = 50.0
    osqp_max_iter: int = 20000
    osqp_eps_abs: float | None = None
    osqp_eps_rel: float | None = None
    osqp_polish: bool = False
    osqp_warm_start: bool = True

    # Two-input physical-speed MPC settings for u = [delta_f, V1].
    V1_reference_mps: float = -1.0
    V1_min_abs_mps: float = 0.2
    V1_max_abs_mps: float = 1.5
    V1_rate_max_mps2: float = 0.5
    enable_adaptive_V1_reference: bool = True
    adaptive_V1_min_scale: float = 0.35
    adaptive_V1_cte_start_m: float = 0.20
    adaptive_V1_cte_full_m: float = 1.00
    adaptive_V1_heading_start_rad: float = float(np.deg2rad(5.0))
    adaptive_V1_heading_full_rad: float = float(np.deg2rad(25.0))
    adaptive_V1_gamma_start_rad: float = float(np.deg2rad(20.0))
    adaptive_V1_gamma_full_rad: float = float(np.deg2rad(40.0))
    enable_start_end_V1_profile: bool = True
    V1_profile_start_ramp_m: float = 6.0
    V1_profile_end_ramp_m: float = 8.0
    V1_profile_stop_tolerance_mps: float = 0.05
    enable_geometry_adaptive_V1_ref: bool = False
    geometry_adaptive_V1_min_scale: float = 0.5
    geometry_adaptive_V1_kappa_start_1pm: float = 0.1
    geometry_adaptive_V1_kappa_full_1pm: float = 0.5
    R_v1: np.ndarray = field(default_factory=lambda: np.diag([15.0, 80.0]))
    P_v1: np.ndarray = field(default_factory=lambda: np.diag([50.0, 50.0]))
    # Error-state slack and soft-band settings for [e_y, e_psi, e_gamma].
    error_state_slack_mode: Literal["soft_bound", "soft_error_band"] = "soft_bound"
    error_state_slack_lateral_bound_m: float = 0.25
    error_state_slack_heading_bound_rad: float = float(np.deg2rad(5.0))
    error_state_slack_gamma_bound_rad: float = float(np.deg2rad(10.0))
    error_state_slack_Ws: np.ndarray = field(default_factory=lambda: np.diag([1.0e5, 1.0e5, 1.0e5]))
    error_state_slack_linear_weight: np.ndarray = field(default_factory=lambda: np.array([1.0e3, 1.0e3, 1.0e3]))
    error_state_slack_active_tolerance: float = 1.0e-6
    qp_constraint_infinity: float = 1.0e20

    soft_error_band_lateral_m: float = 0.25
    soft_error_band_heading_rad: float = float(np.deg2rad(7.5))
    soft_error_band_gamma_rad: float = float(np.deg2rad(10.0))
    soft_error_band_inside_lateral_weight_scale: float = 0.10
    soft_error_band_inside_heading_weight_scale: float = 0.10
    soft_error_band_inside_gamma_weight_scale: float = 0.10
    soft_error_band_slack_lateral_weight: float = 1.0e5
    soft_error_band_slack_heading_weight: float = 1.0e5
    soft_error_band_slack_gamma_weight: float = 1.0e5
    soft_error_band_slack_lateral_linear_weight: float = 0.0
    soft_error_band_slack_heading_linear_weight: float = 0.0
    soft_error_band_slack_gamma_linear_weight: float = 0.0

    # Supervisor wrapper settings. The wrapper is direct-steering aware; it
    # strengthens gamma/slack behavior during harsh-turn mode instead of
    # using the trailer-LTV delta_T reference push.
    supervisor_mode: Literal["off", "auto_harsh_turn", "force_harsh_turn"] = "off"
    supervisor_gamma_trigger_rad: float = float(np.deg2rad(60.0))
    supervisor_cross_track_trigger_m: float = 1.5
    supervisor_curvature_trigger_1pm: float = 0.10
    supervisor_harsh_turn_gamma_weight_scale: float = 2.0
    supervisor_harsh_turn_slack_gamma_weight_scale: float = 2.0
    # MATLAB-style validation supervisor settings for u = [delta_f, V1].
    enable_forward_correction: bool = False
    forward_correction_gamma_trigger_rad: float = float(np.deg2rad(60.0))
    forward_correction_cross_track_trigger_m: float = 1.5
    forward_correction_heading_trigger_rad: float = float(np.deg2rad(15.0))
    forward_correction_terminal_heading_threshold_rad: float = float(np.deg2rad(15.0))
    forward_correction_solver_failure_trigger_count: int = 1
    forward_correction_no_progress_trigger_steps: int = 25
    forward_correction_max_steps: int = 250
    forward_correction_gamma_exit_rad: float = float(np.deg2rad(35.0))
    forward_correction_cross_track_exit_m: float = 0.35
    forward_correction_heading_exit_rad: float = float(np.deg2rad(10.0))
    forward_correction_V1_forward_mps: float = 1.0
    forward_correction_V1_reverse_mps: float = -1.0
    forward_correction_station_lookahead_m: float = 2.0
    enable_forward_correction_adaptive_lookahead: bool = False
    forward_correction_adaptive_lookahead_min_m: float = 0.5
    forward_correction_adaptive_lookahead_max_m: float | None = None
    forward_correction_adaptive_lookahead_curvature_low_abs_1pm: float = 0.02
    forward_correction_adaptive_lookahead_curvature_high_abs_1pm: float = 0.15
    forward_correction_adaptive_lookahead_curvature_window_m: float = 5.0
    forward_correction_target_distance_m: float = 50.0
    forward_correction_target_reached_tolerance_m: float = 1.0
    forward_correction_target_pass_radius_m: float = float("nan")
    forward_correction_return_to_anchor: bool = True
    forward_correction_anchor_reached_tolerance_m: float = 1.0
    forward_correction_anchor_pass_radius_m: float = 2.0
    enable_forward_correction_early_release: bool = True
    forward_correction_early_release_heading_rad: float = float(np.deg2rad(10.0))
    forward_correction_early_release_cross_track_m: float = 0.35
    forward_correction_early_release_target_distance_m: float = 10.0
    forward_correction_method: str = "mpc"
    forward_correction_tracking_point: str = "hitch"
    forward_correction_forward_path_lookahead_m: float = 3.0
    harsh_turn_enable: bool = True
    harsh_turn_curvature_trigger_1pm: float = 0.10
    harsh_turn_cross_track_trigger_m: float = 2.5
    harsh_turn_gamma_trigger_rad: float = float(np.deg2rad(60.0))
    harsh_turn_gamma_exit_rad: float = float(np.deg2rad(35.0))
    gamma_reference_source: Literal["controller_generated", "rolling_plan"] = "controller_generated"

    def __post_init__(self):
        if self.gamma_reference_source not in {"controller_generated", "rolling_plan"}:
            raise ValueError(
                "gamma_reference_source must be 'controller_generated' or 'rolling_plan', "
                f"got {self.gamma_reference_source!r}"
            )

    @property
    def delta_umin(self) -> float:
        return -self.Ts * self.max_steer_rate_radps

    @property
    def delta_umax(self) -> float:
        return self.Ts * self.max_steer_rate_radps

    def weights_for_mode(self, mode: float):
        """Return state weights and a readable mode label."""
        if mode < 0.0:
            return np.asarray(self.Q_rev, dtype=float), "reverse"
        return np.asarray(self.Q_fwd, dtype=float), "forward"
