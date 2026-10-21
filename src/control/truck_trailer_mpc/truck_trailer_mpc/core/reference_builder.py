"""Reference generation for the truck-trailer MPC horizon."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import TruckTrailerMpcConfig
from .math_utils import align_angle_to_reference, clamp, sign_nonzero, wrap_to_pi_float
from .path_extension import fit_path_extension
from .path_reference import PathReference
from .segment_manager import closest_point_on_segment


@dataclass(frozen=True)
class ReferenceHorizon:
    """Current and predicted references for the truck-trailer MPC."""

    errors: float
    X_ref0: float
    Y_ref0: float
    theta_ref0: float
    i0: int
    X_des: np.ndarray
    Y_des: np.ndarray
    theta_des: np.ndarray
    gamma_ref: float
    # Hitch-angle reference per horizon stage (gamma_ref repeated in lookahead mode).
    gamma_des: np.ndarray
    theta_h: float
    s_rem: float
    sT: float
    iT: int
    theta_goal: float
    theta_pathT: float
    heading_err_ref: float
    ref_mode: float
    X_refT: float
    Y_refT: float
    lookahead_is_virtual: bool


def generate_reference(X0, Ad, Bd, Wd, U0, V1: float, label: float, path: PathReference, config: TruckTrailerMpcConfig):
    """Build current closest-point and horizon references."""
    errors, X_ref0, Y_ref0, theta_ref0, i0 = error_calculation(X0, label, path)
    X_des, Y_des, theta_des = predictive_horizon(X0, Ad, Bd, Wd, U0, label, path, config.N)
    gamma_data = solve_gamma_reference(X0[0], X0[1], X0[2], V1, i0, label, path, config)
    mode = str(getattr(config, "gamma_reference_mode", "lookahead"))
    if mode == "planned":
        gamma_data["gamma_ref"] = planned_gamma_reference(i0, path, config)
        gamma_des = planned_gamma_horizon(i0, label, V1, path, config)
    elif mode == "lookahead":
        gamma_des = np.full(config.N, gamma_data["gamma_ref"])
    else:
        raise ValueError(f"Unknown gamma_reference_mode {mode!r}; expected 'lookahead' or 'planned'.")
    return ReferenceHorizon(
        errors=errors,
        X_ref0=X_ref0,
        Y_ref0=Y_ref0,
        theta_ref0=theta_ref0,
        i0=i0,
        X_des=X_des,
        Y_des=Y_des,
        theta_des=theta_des,
        gamma_ref=gamma_data["gamma_ref"],
        gamma_des=gamma_des,
        theta_h=gamma_data["theta_h"],
        s_rem=gamma_data["s_rem"],
        sT=gamma_data["sT"],
        iT=gamma_data["iT"],
        theta_goal=gamma_data["theta_goal"],
        theta_pathT=gamma_data["theta_pathT"],
        heading_err_ref=gamma_data["heading_err_ref"],
        ref_mode=gamma_data["ref_mode"],
        X_refT=gamma_data["X_refT"],
        Y_refT=gamma_data["Y_refT"],
        lookahead_is_virtual=gamma_data["lookahead_is_virtual"],
    )


def stacked_reference(ref: ReferenceHorizon, config: TruckTrailerMpcConfig):
    """Stack horizon state reference as `[X2,Y2,psi2,gamma]` stages."""
    X_ref = np.zeros(config.nx * config.N)
    for idx in range(config.N):
        row = slice(config.nx * idx, config.nx * (idx + 1))
        X_ref[row] = [ref.X_des[idx], ref.Y_des[idx], ref.theta_des[idx], ref.gamma_des[idx]]
    return X_ref


def error_calculation(X0, label: float, path: PathReference):
    """Find closest discrete path sample on the active segment."""
    theta_ref, distance, point, i0 = closest_point_on_segment(float(X0[0]), float(X0[1]), label, path)
    return float(distance), float(point[0]), float(point[1]), float(theta_ref), int(i0)


def predictive_horizon(X0, Ad, Bd, Wd, U0, label: float, path: PathReference, N: int):
    """Predict future states under previous steering and nearest-sample references."""
    Xk = np.asarray(X0, dtype=float).reshape(4)
    U0 = np.asarray(U0, dtype=float).reshape(1)
    X_des = np.zeros(N)
    Y_des = np.zeros(N)
    theta_des = np.zeros(N)
    if not np.any(path.label == label):
        return X_des, Y_des, theta_des
    for idx in range(N):
        Xk = np.asarray(Ad) @ Xk + np.asarray(Bd).reshape(4, 1) @ U0 + np.asarray(Wd).reshape(4)
        Xk[2] = wrap_to_pi_float(float(Xk[2]))
        Xk[3] = wrap_to_pi_float(float(Xk[3]))
        theta_ref, _, point, _ = closest_point_on_segment(float(Xk[0]), float(Xk[1]), label, path)
        X_des[idx] = point[0]
        Y_des[idx] = point[1]
        theta_des[idx] = align_angle_to_reference(theta_ref, float(Xk[2]))
    return X_des, Y_des, theta_des


def solve_gamma_reference(x2, y2, psi2, V1: float, i0: int, label: float, path: PathReference, config: TruckTrailerMpcConfig):
    """Compute lookahead hitch-angle reference from the MATLAB prototype logic."""
    psi2 = wrap_to_pi_float(float(psi2))
    result = {
        "gamma_ref": 0.0,
        "theta_h": 0.0,
        "s_rem": 0.0,
        "sT": 0.0,
        "iT": int(i0),
        "theta_goal": 0.0,
        "theta_pathT": 0.0,
        "heading_err_ref": 0.0,
        "ref_mode": 0.0,
        "X_refT": float(x2),
        "Y_refT": float(y2),
        "lookahead_is_virtual": False,
    }
    idx = np.flatnonzero(path.label == label)
    if idx.size < 2:
        return result
    local_matches = np.flatnonzero(idx == i0)
    if local_matches.size == 0:
        return result
    i0_local = int(local_matches[0])
    x_seg = path.x[idx]
    y_seg = path.y[idx]
    theta_seg = path.theta[idx]
    ds = np.hypot(np.diff(x_seg), np.diff(y_seg))
    s_seg = np.concatenate([[0.0], np.cumsum(ds)])
    s0 = float(s_seg[i0_local])
    dir_cmd = float(path.direction[i0])
    if dir_cmd == 0.0:
        dir_cmd = sign_nonzero(V1)
    theta_idx = segment_index_heading(x_seg, y_seg, i0_local)
    heading_alignment = sign_nonzero(np.cos(wrap_to_pi_float(theta_seg[i0_local] - theta_idx)))
    progress_sign = sign_nonzero(dir_cmd * heading_alignment)
    s_start = float(s_seg[0])
    s_end = float(s_seg[-1])
    sT_raw = s0 + progress_sign * config.Llook

    # Past the end of the path there is no sample a full Llook ahead. Clamping
    # to the endpoint collapses the look-ahead and the bearing to it degenerates
    # into noise, so continue the path with a curve fit of its tail instead.
    # `overshoot` is bounded by Llook, since s0 always lies on the path.
    extension = None
    overshoot = 0.0
    theta_index_flip = 0.0
    if getattr(config, "enable_virtual_lookahead", False):
        if progress_sign >= 0.0 and sT_raw > s_end:
            overshoot = sT_raw - s_end
            at_end = True
        elif progress_sign < 0.0 and sT_raw < s_start:
            overshoot = s_start - sT_raw
            at_end = False
            # An extension off the start grows opposite to the path's own
            # index-forward tangent, which `path.theta` follows.
            theta_index_flip = np.pi
        else:
            at_end = None
        if at_end is not None:
            extension = fit_path_extension(
                x_seg,
                y_seg,
                s_seg,
                at_end=at_end,
                fit_window=getattr(config, "virtual_lookahead_fit_window_m", 4.0),
                max_curvature=getattr(config, "virtual_lookahead_max_curvature", 1.0),
            )

    if extension is not None and overshoot > 0.0:
        x_ref, y_ref, theta_travel = extension.evaluate(overshoot)
        theta_pathT = wrap_to_pi_float(theta_travel + theta_index_flip)
        sT = sT_raw
        # Report the real endpoint the continuation grows from; there is no
        # discrete sample at a virtual look-ahead point.
        iT = int(idx[-1] if progress_sign >= 0.0 else idx[0])
        lookahead_is_virtual = True
    else:
        sT = clamp(sT_raw, s_start, s_end)
        iT_local = int(np.argmin(np.abs(s_seg - sT)))
        iT = int(idx[iT_local])
        x_ref = float(path.x[iT])
        y_ref = float(path.y[iT])
        theta_pathT = wrap_to_pi_float(float(path.theta[iT]))
        lookahead_is_virtual = False
    theta_goal = float(np.arctan2(y_ref - y2, x_ref - x2))
    theta_h = wrap_to_pi_float(theta_goal - psi2)
    s_rem = float(s_seg[-1] - s0 if progress_sign >= 0.0 else s0 - s_seg[0])
    s_rem = max(0.0, s_rem)
    gamma_raw = float(
        np.arctan2(2.0 * config.geom.L1 * np.sin(theta_h), config.Llook)
    )
    # The terminal blend exists to hide a collapsing look-ahead by fading gamma
    # to zero near the endpoint. A virtual look-ahead keeps the full Llook, so
    # the reference stays valid and the fade would only throw it away. Fall back
    # to the blend whenever the continuation is unavailable (disabled, or a tail
    # too degenerate to fit).
    if lookahead_is_virtual:
        gamma_ref = gamma_raw
    else:
        gamma_ref = gamma_raw * terminal_gamma_scale(s_rem, config.Llook)
    gamma_limit = abs(float(getattr(config, "gamma_max_rad", np.deg2rad(80.0))))
    gamma_ref = clamp(gamma_ref, -gamma_limit, gamma_limit)
    result.update(
        gamma_ref=gamma_ref,
        theta_h=theta_h,
        s_rem=s_rem,
        sT=sT,
        iT=iT,
        theta_goal=theta_goal,
        theta_pathT=theta_pathT,
        heading_err_ref=theta_h,
        ref_mode=progress_sign,
        X_refT=x_ref,
        Y_refT=y_ref,
        lookahead_is_virtual=lookahead_is_virtual,
    )
    return result


def planned_gamma_reference(i0: int, path: PathReference, config: TruckTrailerMpcConfig) -> float:
    """Planner hitch angle at the trailer's projection, clamped to gamma_max_rad."""
    if path.gamma is None:
        raise ValueError("gamma_reference_mode 'planned' needs PathReference.gamma (the planned hitch angle).")
    gamma_limit = abs(float(getattr(config, "gamma_max_rad", np.deg2rad(80.0))))
    index = int(np.clip(i0, 0, path.length - 1))
    return clamp(wrap_to_pi_float(float(path.gamma[index])), -gamma_limit, gamma_limit)


# Slowest the horizon advances along the path, so a zero planned speed (a
# segment's final sample) still looks ahead.
MIN_HORIZON_SPEED_MPS = 0.05


def planned_gamma_horizon(i0: int, label: float, V1: float, path: PathReference,
                          config: TruckTrailerMpcConfig) -> np.ndarray:
    """Planner hitch angle for each horizon stage, clamped to gamma_max_rad.

    Stage k reads the plan k+1 steps of Ts ahead of the trailer's projection,
    advancing along the path at the planned speed (path.velocity, else |V1|).
    A single value at the projection hid every upcoming change: on a turn entry
    the MPC turned in late, then stalled or folded the trailer (2026-10-21 sim).
    The planned speed is the truck's; the trailer moves slower in tight turns,
    so the reference there reads slightly further ahead.
    """
    idx = np.flatnonzero(path.label == label)
    if idx.size < 2:
        return np.full(config.N, planned_gamma_reference(i0, path, config))
    s_seg = path.s[idx]
    gamma_seg = np.unwrap(path.gamma[idx])
    speed_seg = np.abs(path.velocity[idx]) if path.velocity is not None else np.full(idx.size, abs(float(V1)))
    station = float(path.s[int(np.clip(i0, 0, path.length - 1))])
    stations = np.empty(config.N)
    for stage in range(config.N):
        speed = max(float(np.interp(station, s_seg, speed_seg)), MIN_HORIZON_SPEED_MPS)
        station = min(station + speed * config.Ts, float(s_seg[-1]))
        stations[stage] = station
    gamma = np.interp(stations, s_seg, gamma_seg)
    gamma_limit = abs(float(getattr(config, "gamma_max_rad", np.deg2rad(80.0))))
    return np.clip(np.arctan2(np.sin(gamma), np.cos(gamma)), -gamma_limit, gamma_limit)


def terminal_gamma_scale(s_rem: float, lookahead: float) -> float:
    """Smoothstep scale: one outside the terminal region and zero at its end."""
    if lookahead <= 0.0:
        return 0.0
    ratio = clamp(float(s_rem) / float(lookahead), 0.0, 1.0)
    return ratio * ratio * (3.0 - 2.0 * ratio)


def segment_index_heading(x_seg, y_seg, i_local: int):
    """Recover path tangent heading near a segment index."""
    if i_local < len(x_seg) - 1:
        dx = x_seg[i_local + 1] - x_seg[i_local]
        dy = y_seg[i_local + 1] - y_seg[i_local]
    else:
        dx = x_seg[i_local] - x_seg[i_local - 1]
        dy = y_seg[i_local] - y_seg[i_local - 1]
    return float(np.arctan2(dy, dx))
