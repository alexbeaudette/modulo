"""Shared articulated planning state and pose reconstruction."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .angles import wrap_to_pi
from .geometry import PlannerGeometry


@dataclass(frozen=True)
class PlannerState:
    """Planar articulated state using the repository geometry nomenclature."""

    x1: float
    y1: float
    psi1: float
    psi2: float
    reverse: bool = False

    @property
    def gamma(self) -> float:
        """Signed hitch angle ``psi1 - psi2`` wrapped to ``[-pi, pi)``."""

        return wrap_to_pi(self.psi1 - self.psi2)


def hitch_position(
    state: PlannerState, geometry: PlannerGeometry
) -> tuple[float, float]:
    """Return the front-hitch position for an articulated state."""

    return (
        state.x1 + geometry.hitch_offset * math.cos(state.psi1),
        state.y1 + geometry.hitch_offset * math.sin(state.psi1),
    )


def trailer_rear_axle_position(
    state: PlannerState, geometry: PlannerGeometry
) -> tuple[float, float]:
    """Recover the trailer rear-axle position from the truck-origin state."""

    hitch_x, hitch_y = hitch_position(state, geometry)
    return (
        hitch_x - geometry.trailer_wheelbase * math.cos(state.psi2),
        hitch_y - geometry.trailer_wheelbase * math.sin(state.psi2),
    )
