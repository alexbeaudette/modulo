"""Public controller configuration, including terminal-preview settings."""

from __future__ import annotations

from dataclasses import dataclass

from ._config_base import FourStateMpcConfig as _BaseFourStateMpcConfig
from ._config_base import Geometry


@dataclass(frozen=True)
class FourStateMpcConfig(_BaseFourStateMpcConfig):
    """Controller settings with curve-fitted terminal gamma preview enabled."""

    enable_virtual_lookahead: bool = True
    virtual_lookahead_fit_window_m: float = 4.0
    virtual_lookahead_max_curvature: float = 1.0
