"""Typed configuration defaults for the joint four-state MPC controller."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Geometry:
    """Truck-trailer geometry for the Autoware vehicle."""

    L1: float = 0.70
    L1c: float = 0.20
    L2: float = 2.75


@dataclass(frozen=True)
class FourStateMpcConfig:
    """Controller tuning and solver settings."""

    geom: Geometry = field(default_factory=Geometry)
    # Look-ahead for the gamma reference [m]. Also the denominator of the gamma
    # law (see reference_builder.solve_gamma_reference), so it doubles as the
    # articulation gain. Keep in sync with configs/controller.yaml, and equal to
    # the value in autoware_four_state_lateral_mpc_controller so the two
    # packages produce the same gamma reference.
    Llook: float = 1.0
    # Hard limit on the commanded hitch angle [rad]. Was a hardcoded 35 deg in
    # reference_builder; the trailer physically articulates to about 80 deg.
    #
    # Note the gamma law has its own ceiling of atan2(2*L1, Llook), reached at
    # theta_h = 90 deg, so this clamp only bites when it sits below that:
    #     Llook 3.0 -> 25.0 deg ceiling (a 35 deg clamp could never fire)
    #     Llook 1.0 -> 54.5 deg ceiling
    #     Llook 0.5 -> 70.4 deg ceiling
    gamma_max_rad: float = np.deg2rad(80.0)
    # Where the hitch-angle reference comes from:
    #   "lookahead" - the gamma law above: aim the trailer at the path point one
    #                 Llook (a distance) ahead, virtually extended past the end.
    #   "planned"   - the planner's own hitch angle at the trailer's projection
    #                 on the path (PathReference.gamma; the ROS node fills it
    #                 from the reference pair as truck yaw - trailer yaw).
    # Either way the result is clamped to gamma_max_rad.
    gamma_reference_mode: str = "lookahead"
    Ts: float = 0.05
    nx: int = 4
    nu: int = 2
    N: int = 40
    umin: float = -0.436332
    umax: float = 0.436332
    max_steer_rate_radps: float = np.deg2rad(30.0)
    Q_fwd: np.ndarray = field(
        default_factory=lambda: np.diag([200.0, 90.0, 50.0])
    )
    Q_rev: np.ndarray = field(
        default_factory=lambda: np.diag([100.0, 50.0, 150.0])
    )
    # Input order is [physical front steering delta, signed truck speed V1].
    R: np.ndarray = field(default_factory=lambda: np.diag([1.0, 80.0]))
    P: np.ndarray = field(default_factory=lambda: np.diag([50.0, 50.0]))
    # Signed rear-axle speed bounds [m/s]. Must not exceed the vehicle
    # interface's cap (canbridge.py MAX_SPEED_MPS): steering and speed are
    # optimized jointly here, so a chassis clamp on V1 leaves the steering half
    # of the solution optimal for a speed that was never executed.
    V1_min_mps: float = -0.5
    V1_max_mps: float = 0.5
    max_V1_rate_mps2: float = 0.5
    # Keep the commanded speed in the gear of the path at the active sample:
    # V1 in [0, V1_max] on a forward sample, [V1_min, 0] on a reverse one.
    # Without it the MPC may back up inside a forward segment to fix a lateral
    # error near the path end, which makes it rock back and forth at the end
    # instead of stopping. Planners that change gear do it between segments.
    lock_speed_to_path_direction: bool = False
    # Apply that lock only within this arc length [m] of the end of the active
    # segment (None: everywhere). Mid-path the MPC sometimes needs a short move
    # in the other gear to recover an overshot hitch angle at the start of a
    # reverse leg; locked everywhere, it then stops for good.
    speed_direction_lock_distance_m: float | None = None

    # Virtual look-ahead. The gamma reference needs a target one Llook ahead;
    # within the last Llook of a path there is no such sample, so the target
    # used to be clamped to the endpoint and the reference degenerated. When
    # enabled, the tail of the path is curve-fitted and continued past its end
    # so a full look-ahead is always available. See path_extension.py.
    enable_virtual_lookahead: bool = True
    # Arclength of path tail used for the curve fit. Wants to be a few samples
    # long to average out jitter, but short enough that the fitted curvature
    # reflects how the path actually ends rather than its whole shape.
    virtual_lookahead_fit_window_m: float = 4.0
    # Curvature clamp on the continuation [1/m]. 1.0 is a 1 m radius, tighter
    # than this vehicle turns; it bounds a fit distorted by a noisy tail.
    virtual_lookahead_max_curvature: float = 1.0

    @property
    def delta_umin(self) -> float:
        return -self.Ts * self.max_steer_rate_radps

    @property
    def delta_umax(self) -> float:
        return self.Ts * self.max_steer_rate_radps

    @property
    def V1_rate_min(self) -> float:
        return -self.Ts * self.max_V1_rate_mps2

    @property
    def V1_rate_max(self) -> float:
        return self.Ts * self.max_V1_rate_mps2

    def weights_for_mode(self, mode: float):
        """Return state weights and a readable mode label."""
        if mode < 0.0:
            return np.asarray(self.Q_rev, dtype=float), "reverse"
        return np.asarray(self.Q_fwd, dtype=float), "forward"
