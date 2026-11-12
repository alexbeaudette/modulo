"""Reference generation with curve-fitted terminal gamma look-ahead."""

from __future__ import annotations

import numpy as np

from . import _reference_builder_base as _base
from ._reference_builder_base import *  # noqa: F401,F403 - preserve public helpers
from .math_utils import wrap_to_pi_float
from .path_extension import fit_path_extension


_solve_gamma_reference_without_terminal_fit = _base.solve_gamma_reference


def solve_gamma_reference(x2, y2, psi2, V1, i0, label, path, config):
    """Build gamma preview, fitting terminal path geometry when it runs short."""
    result = _solve_gamma_reference_without_terminal_fit(
        x2, y2, psi2, V1, i0, label, path, config
    )
    if not (
        config.enable_virtual_lookahead
        and result["endpoint_clamped"]
        and (bool(path.is_terminal) or bool(path.stop_at_end))
    ):
        return result

    indices = np.flatnonzero(path.label == label)
    local_matches = np.flatnonzero(indices == i0)
    if indices.size < 2 or local_matches.size == 0:
        return result
    i0_local = int(local_matches[0])
    x_seg = path.x[indices]
    y_seg = path.y[indices]
    s_seg = np.concatenate(
        [[0.0], np.cumsum(np.hypot(np.diff(x_seg), np.diff(y_seg)))]
    )
    progress_sign = float(result["ref_mode"])
    at_end = progress_sign >= 0.0
    extension = fit_path_extension(
        x_seg,
        y_seg,
        s_seg,
        at_end=at_end,
        fit_window=config.virtual_lookahead_fit_window_m,
        max_curvature=config.virtual_lookahead_max_curvature,
    )
    if extension is None:
        return result

    boundary_local = len(s_seg) - 1 if at_end else 0
    boundary_station = float(s_seg[boundary_local])
    extension_length = abs(float(result["sT_unclamped"] - boundary_station))
    x_ref, y_ref, theta_travel = extension.evaluate(extension_length)
    theta_path = theta_travel if at_end else theta_travel + np.pi
    kappa_preview = extension.curvature if at_end else -extension.curvature
    s0 = float(s_seg[i0_local])
    preview_distance = abs(float(result["sT_unclamped"] - s0))
    theta_goal = float(np.arctan2(y_ref - y2, x_ref - x2))
    theta_h = wrap_to_pi_float(theta_goal - float(psi2))
    gamma_ref = 0.0 if preview_distance <= np.finfo(float).eps else float(
        np.arctan2(2.0 * config.geom.L1 * np.sin(theta_h), preview_distance)
    )
    steering = _base.controller_steering_reference(kappa_preview, gamma_ref, config)
    result.update(
        gamma_ref=gamma_ref,
        theta_h=theta_h,
        sT=float(result["sT_unclamped"]),
        iT=int(indices[boundary_local]),
        theta_goal=theta_goal,
        theta_pathT=wrap_to_pi_float(theta_path),
        heading_err_ref=theta_h,
        X_refT=x_ref,
        Y_refT=y_ref,
        preview_clamped=False,
        kappa_preview=kappa_preview,
        continuation_used=True,
        continuation_length_m=extension_length,
        kappa_source_idx=int(indices[boundary_local]),
        gamma_preview_distance_m=preview_distance,
        **steering,
    )
    return result


# The base implementation's generate_reference resolves this global at runtime.
_base.solve_gamma_reference = solve_gamma_reference
