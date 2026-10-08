"""Two-input affine model for physical steering and signed truck speed."""

from __future__ import annotations

import numpy as np

from .models import (
    AffineModel,
    continuous_A_matrix,
    continuous_B_matrix,
    continuous_dynamics,
    discretize_affine_model,
    signed_hitch_offset,
)
from .math_utils import wrap_to_pi_float


def build_affine_v1_input_model(X0, delta0: float, V1: float, config) -> AffineModel:
    """Linearize the plant with physical inputs ``u = [delta, V1]``."""
    X0 = np.asarray(X0, dtype=float).reshape(4)
    x0 = np.array(
        [X0[0], X0[1], wrap_to_pi_float(float(X0[2])), wrap_to_pi_float(float(X0[3]))],
        dtype=float,
    )
    geom = config.geom
    hitch = signed_hitch_offset(geom)
    A = continuous_A_matrix(geom.L1, hitch, geom.L2, delta0, x0[2], x0[3], V1)
    B_delta = continuous_B_matrix(
        geom.L1, hitch, geom.L2, delta0, x0[2], x0[3], V1
    ).reshape(4)
    # f is exactly linear in signed V1, including at a zero-speed operating point.
    B_v1 = continuous_dynamics(x0, delta0, 1.0, config)
    B = np.column_stack([B_delta, B_v1])
    f0 = continuous_dynamics(x0, delta0, V1, config)
    W = f0 - A @ x0 - B @ np.array([float(delta0), float(V1)])
    Ad, Bd, Wd = discretize_affine_model(A, B, W, config.Ts)
    return AffineModel(A=A, B=B, W=W, Ad=Ad, Bd=Bd, Wd=Wd)
