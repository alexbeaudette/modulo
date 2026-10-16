"""State conversion helpers for the truck-trailer MPC ROS adapter."""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from .angle import wrap_to_pi


@dataclass(frozen=True)
class PlanarPose:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class FourStateControllerState:
    X2: float
    Y2: float
    psi2: float
    gamma: float

    def as_array(self) -> np.ndarray:
        return np.array([self.X2, self.Y2, self.psi2, self.gamma], dtype=float)


def explicit_state_from_full_poses(truck_rear_axle: PlanarPose, trailer_rear_axle: PlanarPose) -> FourStateControllerState:
    """Build the controller state when both truck and trailer poses are available."""
    psi1 = wrap_to_pi(truck_rear_axle.yaw)
    psi2 = wrap_to_pi(trailer_rear_axle.yaw)
    return FourStateControllerState(
        X2=trailer_rear_axle.x,
        Y2=trailer_rear_axle.y,
        psi2=psi2,
        gamma=wrap_to_pi(psi1 - psi2),
    )


def explicit_state_from_hitch_angle(truck_rear_axle: PlanarPose, hitch_angle: float, geom) -> FourStateControllerState:
    """Reconstruct trailer rear-axle pose from truck pose and front-hitch articulation.

    The controller convention is gamma = psi1 - psi2. Therefore a measured
    hitch/articulation angle must use the same sign convention before calling
    this function.
    """
    psi1 = wrap_to_pi(truck_rear_axle.yaw)
    gamma = wrap_to_pi(hitch_angle)
    psi2 = wrap_to_pi(psi1 - gamma)
    Xh = truck_rear_axle.x - geom.L1c * cos(psi1)
    Yh = truck_rear_axle.y - geom.L1c * sin(psi1)
    X2 = Xh - geom.L2 * cos(psi2)
    Y2 = Yh - geom.L2 * sin(psi2)
    return FourStateControllerState(
        X2=X2,
        Y2=Y2,
        psi2=psi2,
        gamma=gamma,
    )
