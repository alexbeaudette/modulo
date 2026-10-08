"""Frenet-specific candidate data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..common import wrap_to_pi

if TYPE_CHECKING:
    from .articulated_reconstruction import ArticulatedReconstructionResult


@dataclass
class FrenetCandidate:
    """One trailer-rear-axle Frenet candidate, not an executable trajectory."""

    terminal_offset: float
    direction: float
    reference_station: np.ndarray
    lateral_offset: np.ndarray
    d_prime: np.ndarray
    d_double_prime: np.ndarray
    x2: np.ndarray
    y2: np.ndarray
    path_station: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=float)
    )
    motion_yaw: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=float)
    )
    psi2: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=float)
    )
    x2_curvature: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=float)
    )
    reconstruction: ArticulatedReconstructionResult | None = None
    collision: bool = False
    minimum_clearance: float = float("inf")
    cost: float = float("inf")
    cost_components: dict[str, float] = field(default_factory=dict)
    feasible: bool = True
    invalid_reason: str = ""

    @property
    def s(self) -> np.ndarray:
        """Compatibility alias for ``reference_station``."""

        return self.reference_station

    @property
    def d(self) -> np.ndarray:
        """Compatibility alias for ``lateral_offset``."""

        return self.lateral_offset

    @property
    def articulated_states(self):
        """Authoritative reconstructed states, when reconstruction succeeded."""

        if self.reconstruction is None or not self.reconstruction.success:
            return None
        return self.reconstruction.states

    @property
    def steering(self):
        """Per-interval physical steering commands."""

        if self.reconstruction is None or not self.reconstruction.success:
            return None
        return self.reconstruction.steering

    @property
    def propagation_distance(self):
        """Per-interval signed truck rear-axle travel distances."""

        if self.reconstruction is None or not self.reconstruction.success:
            return None
        return self.reconstruction.propagation_distance

    @property
    def x1(self):
        """Truck rear-axle x derived from authoritative reconstructed states."""

        return self._state_values("x1")

    @property
    def y1(self):
        """Truck rear-axle y derived from authoritative reconstructed states."""

        return self._state_values("y1")

    @property
    def psi1(self):
        """Physical truck yaw derived from authoritative reconstructed states."""

        return self._state_values("psi1")

    @property
    def reconstructed_psi2(self):
        """Physical reconstructed trailer yaw, distinct from desired geometry."""

        return self._state_values("psi2")

    @property
    def gamma(self):
        """Signed ``psi1 - psi2`` from reconstructed states."""

        states = self.articulated_states
        if states is None:
            return None
        return np.asarray(
            [
                wrap_to_pi(state.gamma)
                for state in states
            ],
            dtype=float,
        )

    def _state_values(self, name: str):
        states = self.articulated_states
        if states is None:
            return None
        return np.asarray([getattr(state, name) for state in states], dtype=float)
