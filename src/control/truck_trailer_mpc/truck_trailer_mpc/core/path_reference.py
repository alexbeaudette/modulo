"""Path-reference contract consumed by the truck-trailer MPC controller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PathReference:
    """Discrete path samples, optionally including signed velocity references."""

    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    s: np.ndarray
    kappa: np.ndarray
    direction: np.ndarray
    label: np.ndarray
    velocity: np.ndarray | None = None
    # Planned hitch angle psi_truck - psi_trailer [rad] per sample (optional).
    gamma: np.ndarray | None = None

    def __post_init__(self):
        arrays = [
            np.asarray(value, dtype=float).reshape(-1)
            for value in (self.x, self.y, self.theta, self.s, self.kappa, self.direction, self.label)
        ]
        lengths = {arr.size for arr in arrays}
        if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
            raise ValueError("All PathReference arrays must have the same nonzero length.")
        for name, value in zip(
            ("x", "y", "theta", "s", "kappa", "direction", "label"), arrays
        ):
            object.__setattr__(self, name, value)
        if self.velocity is not None:
            velocity = np.asarray(self.velocity, dtype=float).reshape(-1)
            if velocity.size != arrays[0].size:
                raise ValueError("PathReference velocity must match the path length.")
            if not np.all(np.isfinite(velocity)):
                raise ValueError("PathReference velocity values must be finite.")
            object.__setattr__(self, "velocity", velocity)
        if self.gamma is not None:
            gamma = np.asarray(self.gamma, dtype=float).reshape(-1)
            if gamma.size != arrays[0].size:
                raise ValueError("PathReference gamma must match the path length.")
            if not np.all(np.isfinite(gamma)):
                raise ValueError("PathReference gamma values must be finite.")
            object.__setattr__(self, "gamma", gamma)

    @classmethod
    def from_array(cls, path):
        """Build from seven legacy columns plus an optional velocity column."""
        arr = np.asarray(path, dtype=float)
        if arr.ndim != 2 or arr.shape[1] not in (7, 8):
            raise ValueError("Path array must have shape (n, 7) or (n, 8).")
        args = [arr[:, idx] for idx in range(7)]
        return cls(*args, velocity=arr[:, 7] if arr.shape[1] == 8 else None)

    def as_array(self) -> np.ndarray:
        columns = list(self.as_tuple())
        if self.velocity is not None:
            columns.append(self.velocity)
        return np.column_stack(columns)

    def as_tuple(self):
        return (self.x, self.y, self.theta, self.s, self.kappa, self.direction, self.label)

    @property
    def length(self) -> int:
        return int(self.x.size)
