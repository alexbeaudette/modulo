"""Path-reference contract consumed by the four-state MPC controller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PathReference:
    """Discrete path samples with direction and segment labels."""

    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    s: np.ndarray
    kappa: np.ndarray
    direction: np.ndarray
    label: np.ndarray
    is_terminal: bool = True
    stop_at_end: bool = True
    gamma: np.ndarray | None = None

    def __post_init__(self):
        arrays = [np.asarray(value, dtype=float).reshape(-1) for value in self.as_tuple()]
        lengths = {arr.size for arr in arrays}
        if len(lengths) != 1:
            raise ValueError("All PathReference arrays must have the same length.")
        if not lengths or next(iter(lengths)) == 0:
            raise ValueError("PathReference must contain at least one sample.")
        object.__setattr__(self, "x", arrays[0])
        object.__setattr__(self, "y", arrays[1])
        object.__setattr__(self, "theta", arrays[2])
        object.__setattr__(self, "s", arrays[3])
        object.__setattr__(self, "kappa", arrays[4])
        object.__setattr__(self, "direction", arrays[5])
        object.__setattr__(self, "label", arrays[6])
        object.__setattr__(self, "is_terminal", bool(self.is_terminal))
        object.__setattr__(self, "stop_at_end", bool(self.stop_at_end))
        if self.gamma is not None:
            gamma = np.asarray(self.gamma, dtype=float).reshape(-1)
            if gamma.size != arrays[0].size:
                raise ValueError("PathReference gamma must have the same length as the path arrays.")
            if not np.all(np.isfinite(gamma)):
                raise ValueError("PathReference gamma must contain only finite values.")
            object.__setattr__(self, "gamma", gamma)

    @classmethod
    def from_array(cls, path):
        """Build from columns `[x, y, theta, s, kappa, direction, label]`."""
        arr = np.asarray(path, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 7:
            raise ValueError("Path array must have shape (n, 7).")
        return cls(*(arr[:, idx] for idx in range(7)))

    def as_array(self) -> np.ndarray:
        """Return path columns `[x, y, theta, s, kappa, direction, label]`."""
        return np.column_stack(self.as_tuple())

    def as_tuple(self):
        return (self.x, self.y, self.theta, self.s, self.kappa, self.direction, self.label)

    @property
    def length(self) -> int:
        return int(self.x.size)
