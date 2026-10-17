"""Shared front-hitch articulated kinematic propagation."""

from __future__ import annotations

import math

from .angles import wrap_to_pi
from .geometry import PlannerGeometry
from .state import PlannerState


def propagate_curvature(
    state: PlannerState,
    curvature: float,
    distance: float,
    geometry: PlannerGeometry,
) -> PlannerState:
    """Propagate one signed-distance interval with the articulated model.

    The truck rear axle follows its constant-curvature arc exactly.  The
    articulation equation, parameterised by signed truck travel ``s``, is

    ``d gamma / ds = kappa - (sin(gamma) + L1c*kappa*cos(gamma)) / L2``.

    A scalar implicit-midpoint step advances ``gamma``.  Implicit midpoint is
    self-adjoint, so changing the sign of ``distance`` applies the inverse
    discrete physical map (up to floating-point solution accuracy).  This is
    important for reverse-time and bidirectional reachability; a left-endpoint
    trailer-yaw update is not self-inverse even though the truck arc is exact.

    The midpoint equation is very mild for the repository's normal intervals
    (0.15 m samples and 1 m primitives), so a fixed small Newton solve is both
    deterministic and substantially cheaper than a general nonlinear solve.
    """

    if abs(curvature) > 1.0e-9:
        psi1 = wrap_to_pi(state.psi1 + distance * curvature)
        x1 = state.x1 + (math.sin(psi1) - math.sin(state.psi1)) / curvature
        y1 = state.y1 - (math.cos(psi1) - math.cos(state.psi1)) / curvature
    else:
        psi1 = state.psi1
        x1 = state.x1 + distance * math.cos(state.psi1)
        y1 = state.y1 + distance * math.sin(state.psi1)
    gamma = state.gamma
    trailer_wheelbase = max(geometry.trailer_wheelbase, 1.0e-6)

    def articulation_rate(value: float) -> float:
        return curvature - (
            math.sin(value)
            + geometry.hitch_offset * curvature * math.cos(value)
        ) / trailer_wheelbase

    # Solve m - gamma_n - ds/2*f(m) = 0, then reflect gamma_n about
    # the midpoint: gamma_{n+1} = 2*m - gamma_n.  Four fixed iterations
    # converge to machine precision over the physically relevant domain and
    # avoid convergence-path-dependent iteration counts in replay.
    midpoint_gamma = gamma + 0.5 * distance * articulation_rate(gamma)
    for _ in range(4):
        sine = math.sin(midpoint_gamma)
        cosine = math.cos(midpoint_gamma)
        residual = (
            midpoint_gamma
            - gamma
            - 0.5 * distance * (
                curvature
                - (sine + geometry.hitch_offset * curvature * cosine)
                / trailer_wheelbase
            )
        )
        rate_derivative = -(
            cosine - geometry.hitch_offset * curvature * sine
        ) / trailer_wheelbase
        residual_derivative = 1.0 - 0.5 * distance * rate_derivative
        midpoint_gamma -= residual / residual_derivative

    # Advance trailer yaw directly with its midpoint rate.  This is algebraically
    # identical to reconstructing it from the reflected articulation, but it
    # avoids subtractive cancellation for tiny intervals near zero articulation.
    trailer_yaw_rate = (
        math.sin(midpoint_gamma)
        + geometry.hitch_offset * curvature * math.cos(midpoint_gamma)
    ) / trailer_wheelbase
    psi2_unwrapped = state.psi2 + distance * trailer_yaw_rate
    psi2 = (
        psi2_unwrapped
        if -math.pi <= psi2_unwrapped < math.pi
        else wrap_to_pi(psi2_unwrapped)
    )
    return PlannerState(x1, y1, psi1, psi2, distance < 0.0)


def propagate_steering(
    state: PlannerState,
    steering: float,
    distance: float,
    geometry: PlannerGeometry,
) -> PlannerState:
    """Propagate using physical front steering without enforcing a limit."""

    curvature = math.tan(steering) / geometry.truck_wheelbase
    return propagate_curvature(state, curvature, distance, geometry)
