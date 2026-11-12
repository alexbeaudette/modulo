"""Reference generation for the four-state MPC horizon."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import FourStateMpcConfig
from .math_utils import align_angle_to_reference, clamp, sign_nonzero, wrap_to_pi_float
from .path_reference import PathReference
from .segment_manager import closest_point_on_segment


@dataclass(frozen=True)
class ReferenceHorizon:
    """Current and predicted references for the four-state MPC."""

    errors: float
    X_ref0: float
    Y_ref0: float
    theta_ref0: float
    i0: int
    X_des: np.ndarray
    Y_des: np.ndarray
    theta_des: np.ndarray
    gamma_ref: float
    gamma_ref_horizon: np.ndarray
    gamma_ref_controller_generated: float
    gamma_reference_source_requested: str
    gamma_reference_source_used: str
    gamma_reference_fallback_reason: str | None
    reference_station_horizon: np.ndarray
    reference_index_horizon: np.ndarray
    gamma_interpolation_index_horizon: np.ndarray
    gamma_lookahead_m: float
    gamma_curvature_abs: float
    gamma_lookahead_mode: str
    theta_h: float
    s_rem: float
    sT: float
    sT_unclamped: float
    iT: int
    theta_goal: float
    theta_pathT: float
    heading_err_ref: float
    ref_mode: float
    X_refT: float
    Y_refT: float
    preview_clamped: bool
    kappa_preview: float
    delta_ref: float
    delta_ref_raw: float
    delta_ref_tan_raw: float
    delta_ref_denominator: float
    delta_ref_valid: bool
    continuation_used: bool
    continuation_length_m: float
    kappa_source_idx: int
    gamma_lookahead_nominal_m: float
    gamma_preview_distance_m: float
    endpoint_clamped: bool
    path_is_terminal: bool
    path_stop_at_end: bool
    tracking_point: str
    tracking_length_m: float


def generate_reference(X0, Ad, Bd, Wd, U0, V1: float, label: float, path: PathReference, config: FourStateMpcConfig):
    """Build current closest-point and horizon references."""
    errors, X_ref0, Y_ref0, theta_ref0, i0 = error_calculation(X0, label, path, config)
    X_des, Y_des, theta_des, station_horizon, index_horizon = predictive_horizon(
        X0, Ad, Bd, Wd, U0, label, path, config
    )
    gamma_data = solve_gamma_reference(X0[0], X0[1], X0[2], V1, i0, label, path, config)
    gamma_ref_override = getattr(path, "gamma_ref_override", None)
    if gamma_ref_override is not None and np.isfinite(float(gamma_ref_override)):
        gamma_data = dict(gamma_data)
        gamma_data["gamma_ref"] = float(gamma_ref_override)
    generated_gamma_ref = float(gamma_data["gamma_ref"])
    gamma_horizon, gamma_source_used, fallback_reason, interpolation_indices = resolve_gamma_reference_horizon(
        path,
        label,
        station_horizon,
        generated_gamma_ref,
        gamma_data["ref_mode"],
        config,
    )
    return ReferenceHorizon(
        errors=errors,
        X_ref0=X_ref0,
        Y_ref0=Y_ref0,
        theta_ref0=theta_ref0,
        i0=i0,
        X_des=X_des,
        Y_des=Y_des,
        theta_des=theta_des,
        gamma_ref=float(gamma_horizon[0]),
        gamma_ref_horizon=gamma_horizon,
        gamma_ref_controller_generated=generated_gamma_ref,
        gamma_reference_source_requested=str(config.gamma_reference_source),
        gamma_reference_source_used=gamma_source_used,
        gamma_reference_fallback_reason=fallback_reason,
        reference_station_horizon=station_horizon,
        reference_index_horizon=index_horizon,
        gamma_interpolation_index_horizon=interpolation_indices,
        gamma_lookahead_m=gamma_data["gamma_lookahead_m"],
        gamma_curvature_abs=gamma_data["gamma_curvature_abs"],
        gamma_lookahead_mode=gamma_data["gamma_lookahead_mode"],
        theta_h=gamma_data["theta_h"],
        s_rem=gamma_data["s_rem"],
        sT=gamma_data["sT"],
        sT_unclamped=gamma_data["sT_unclamped"],
        iT=gamma_data["iT"],
        theta_goal=gamma_data["theta_goal"],
        theta_pathT=gamma_data["theta_pathT"],
        heading_err_ref=gamma_data["heading_err_ref"],
        ref_mode=gamma_data["ref_mode"],
        X_refT=gamma_data["X_refT"],
        Y_refT=gamma_data["Y_refT"],
        preview_clamped=gamma_data["preview_clamped"],
        kappa_preview=gamma_data["kappa_preview"],
        delta_ref=gamma_data["delta_ref"],
        delta_ref_raw=gamma_data["delta_ref_raw"],
        delta_ref_tan_raw=gamma_data["delta_ref_tan_raw"],
        delta_ref_denominator=gamma_data["delta_ref_denominator"],
        delta_ref_valid=gamma_data["delta_ref_valid"],
        continuation_used=gamma_data["continuation_used"],
        continuation_length_m=gamma_data["continuation_length_m"],
        kappa_source_idx=gamma_data["kappa_source_idx"],
        gamma_lookahead_nominal_m=gamma_data["gamma_lookahead_nominal_m"],
        gamma_preview_distance_m=gamma_data["gamma_preview_distance_m"],
        endpoint_clamped=gamma_data["endpoint_clamped"],
        path_is_terminal=gamma_data["path_is_terminal"],
        path_stop_at_end=gamma_data["path_stop_at_end"],
        tracking_point=_path_tracking_point(path),
        tracking_length_m=_path_tracking_length(path, config),
    )


def stacked_reference(ref: ReferenceHorizon, config: FourStateMpcConfig):
    """Stack horizon state reference as `[X2,Y2,psi2,gamma]` stages."""
    X_ref = np.zeros(config.nx * config.N)
    for idx in range(config.N):
        row = slice(config.nx * idx, config.nx * (idx + 1))
        gamma_ref = (
            ref.gamma_ref
            if ref.gamma_reference_source_used == "controller_generated"
            else ref.gamma_ref_horizon[idx]
        )
        X_ref[row] = [ref.X_des[idx], ref.Y_des[idx], ref.theta_des[idx], gamma_ref]
    return X_ref


def error_calculation(X0, label: float, path: PathReference, config: FourStateMpcConfig):
    """Find closest discrete path sample on the active segment."""
    x_point, y_point = _state_tracking_xy(X0, path, config)
    theta_ref, distance, point, i0 = closest_point_on_segment(float(x_point), float(y_point), label, path)
    return float(distance), float(point[0]), float(point[1]), float(theta_ref), int(i0)


def predictive_horizon(X0, Ad, Bd, Wd, U0, label: float, path: PathReference, config: FourStateMpcConfig):
    """Predict future states under previous steering and nearest-sample references."""
    Xk = np.asarray(X0, dtype=float).reshape(4)
    U0 = np.asarray(U0, dtype=float).reshape(-1)
    N = int(config.N)
    X_des = np.zeros(N)
    Y_des = np.zeros(N)
    theta_des = np.zeros(N)
    station_des = np.zeros(N)
    index_des = np.zeros(N, dtype=int)
    if not np.any(path.label == label):
        return X_des, Y_des, theta_des, station_des, index_des
    for idx in range(N):
        Xk = np.asarray(Ad) @ Xk + np.asarray(Bd, dtype=float).reshape(4, -1) @ U0 + np.asarray(Wd).reshape(4)
        Xk[2] = wrap_to_pi_float(float(Xk[2]))
        Xk[3] = wrap_to_pi_float(float(Xk[3]))
        x_point, y_point = _state_tracking_xy(Xk, path, config)
        theta_ref, _, point, point_idx = closest_point_on_segment(float(x_point), float(y_point), label, path)
        X_des[idx] = point[0]
        Y_des[idx] = point[1]
        theta_des[idx] = align_angle_to_reference(theta_ref, float(Xk[2]))
        station_des[idx] = projection_station(path, label, point_idx, point)
        index_des[idx] = point_idx
    return X_des, Y_des, theta_des, station_des, index_des


def projection_station(path: PathReference, label: float, point_idx: int, point) -> float:
    """Recover the path station of a continuous closest-point projection."""
    idx = int(point_idx)
    if idx >= path.length - 1 or path.label[idx + 1] != label:
        return float(path.s[idx])
    dx = float(path.x[idx + 1] - path.x[idx])
    dy = float(path.y[idx + 1] - path.y[idx])
    length_sq = dx * dx + dy * dy
    if length_sq <= np.finfo(float).eps:
        return float(path.s[idx])
    point = np.asarray(point, dtype=float).reshape(2)
    fraction = float(np.clip(((point[0] - path.x[idx]) * dx + (point[1] - path.y[idx]) * dy) / length_sq, 0.0, 1.0))
    return float(path.s[idx] + fraction * (path.s[idx + 1] - path.s[idx]))


def resolve_gamma_reference_horizon(
    path: PathReference,
    label: float,
    station_horizon,
    generated_gamma_ref: float,
    progress_sign: float,
    config: FourStateMpcConfig,
) -> tuple[np.ndarray, str, str | None, np.ndarray]:
    """Select a constant generated gamma or wrapped stagewise planner gamma."""
    stations = np.asarray(station_horizon, dtype=float).reshape(int(config.N))
    generated = np.full(int(config.N), float(generated_gamma_ref), dtype=float)
    empty_indices = np.full(int(config.N), -1, dtype=int)
    if config.gamma_reference_source == "controller_generated":
        return generated, "controller_generated", None, empty_indices
    planner_gamma = getattr(path, "gamma", None)
    if planner_gamma is None:
        return generated, "controller_generated", "active rolling path has no gamma", empty_indices

    segment_indices = np.flatnonzero(path.label == label)
    if segment_indices.size == 0:
        return generated, "controller_generated", "active rolling path label has no samples", empty_indices
    segment_s = np.asarray(path.s[segment_indices], dtype=float)
    segment_gamma = np.asarray(planner_gamma, dtype=float).reshape(-1)[segment_indices]
    order = np.argsort(segment_s, kind="stable")
    segment_indices = segment_indices[order]
    segment_s = segment_s[order]
    segment_gamma = segment_gamma[order]

    # A nonterminal rolling plan may contain repeated padding at its boundary.
    # Retain the last gamma attached to a real interval and hold it thereafter.
    if not path.is_terminal and segment_s.size > 1:
        if progress_sign >= 0.0:
            reliable = np.flatnonzero(np.diff(segment_s) > np.finfo(float).eps)
            boundary = int(reliable[-1] + 1) if reliable.size else 0
            segment_s = segment_s[: boundary + 1]
            segment_gamma = segment_gamma[: boundary + 1]
            segment_indices = segment_indices[: boundary + 1]
        else:
            reliable = np.flatnonzero(np.diff(segment_s) > np.finfo(float).eps)
            boundary = int(reliable[0]) if reliable.size else segment_s.size - 1
            segment_s = segment_s[boundary:]
            segment_gamma = segment_gamma[boundary:]
            segment_indices = segment_indices[boundary:]

    # np.interp requires unique ascending stations. For a terminal path the
    # actual terminal sample wins when terminal padding repeats its station.
    unique_s, first = np.unique(segment_s, return_index=True)
    if path.is_terminal and progress_sign >= 0.0:
        _, reverse_first = np.unique(segment_s[::-1], return_index=True)
        selected = np.sort(segment_s.size - 1 - reverse_first)
        unique_s = segment_s[selected]
        unique_gamma = segment_gamma[selected]
        unique_indices = segment_indices[selected]
    else:
        unique_gamma = segment_gamma[first]
        unique_indices = segment_indices[first]
    unwrapped = np.unwrap(unique_gamma)
    gamma_horizon = np.interp(stations, unique_s, unwrapped, left=unwrapped[0], right=unwrapped[-1])
    gamma_horizon = (gamma_horizon + np.pi) % (2.0 * np.pi) - np.pi
    lower = np.searchsorted(unique_s, stations, side="right") - 1
    lower = np.clip(lower, 0, unique_s.size - 1)
    interpolation_indices = unique_indices[lower].astype(int, copy=False)
    return gamma_horizon, "rolling_plan", None, interpolation_indices

def _path_tracking_point(path: PathReference) -> str:
    value = str(getattr(path, "tracking_point", "trailer_rear_axle")).lower().strip().replace("-", "_").replace(" ", "_")
    if value in {"hitch", "trailer_hitch"}:
        return "hitch"
    return "trailer_rear_axle"


def _path_tracking_length(path: PathReference, config: FourStateMpcConfig) -> float:
    return float(config.geom.L2) if _path_tracking_point(path) == "hitch" else 0.0


def _state_tracking_xy(X, path: PathReference, config: FourStateMpcConfig) -> tuple[float, float]:
    X = np.asarray(X, dtype=float).reshape(4)
    if _path_tracking_point(path) == "hitch":
        return (
            float(X[0]) + float(config.geom.L2) * np.cos(float(X[2])),
            float(X[1]) + float(config.geom.L2) * np.sin(float(X[2])),
        )
    return float(X[0]), float(X[1])

def solve_gamma_reference(x2, y2, psi2, V1: float, i0: int, label: float, path: PathReference, config: FourStateMpcConfig):
    """Compute a path-lookahead hitch-angle reference."""
    psi2 = wrap_to_pi_float(float(psi2))
    result = {
        "gamma_ref": 0.0,
        "gamma_lookahead_m": float(config.Llook),
        "gamma_curvature_abs": 0.0,
        "gamma_lookahead_mode": str(config.gamma_lookahead_mode),
        "theta_h": 0.0,
        "s_rem": 0.0,
        "sT": 0.0,
        "sT_unclamped": 0.0,
        "iT": int(i0),
        "theta_goal": 0.0,
        "theta_pathT": 0.0,
        "heading_err_ref": 0.0,
        "ref_mode": 0.0,
        "X_refT": float(x2),
        "Y_refT": float(y2),
        "preview_clamped": False,
        "kappa_preview": 0.0,
        "delta_ref": 0.0,
        "delta_ref_raw": 0.0,
        "delta_ref_tan_raw": 0.0,
        "delta_ref_denominator": float("nan"),
        "delta_ref_valid": False,
        "continuation_used": False,
        "continuation_length_m": 0.0,
        "kappa_source_idx": int(i0),
        "gamma_lookahead_nominal_m": float(config.Llook),
        "gamma_preview_distance_m": 0.0,
        "endpoint_clamped": False,
        "path_is_terminal": bool(path.is_terminal),
        "path_stop_at_end": bool(path.stop_at_end),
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
    kappa_seg = path.kappa[idx]
    ds = np.hypot(np.diff(x_seg), np.diff(y_seg))
    s_seg = np.concatenate([[0.0], np.cumsum(ds)])
    s0 = float(s_seg[i0_local])
    dir_cmd = float(path.direction[i0])
    if dir_cmd == 0.0:
        dir_cmd = sign_nonzero(V1)
    theta_idx = segment_index_heading(x_seg, y_seg, i0_local)
    heading_alignment = sign_nonzero(np.cos(wrap_to_pi_float(theta_seg[i0_local] - theta_idx)))
    progress_sign = sign_nonzero(dir_cmd * heading_alignment)
    Llook_eff, curvature_abs = gamma_reference_lookahead(s_seg, kappa_seg, i0_local, progress_sign, config)
    sT_unclamped = s0 + progress_sign * Llook_eff
    sT = clamp(sT_unclamped, float(s_seg[0]), float(s_seg[-1]))
    preview_clamped = not np.isclose(sT, sT_unclamped)
    endpoint_clamped = preview_clamped
    continuation_used = False
    continuation_length_m = 0.0
    iT_local = int(np.argmin(np.abs(s_seg - sT)))
    iT = int(idx[iT_local])
    theta_unwrapped = np.unwrap(theta_seg)
    x_ref = float(np.interp(sT, s_seg, x_seg))
    y_ref = float(np.interp(sT, s_seg, y_seg))
    theta_pathT_unwrapped = float(np.interp(sT, s_seg, theta_unwrapped))
    kappa_preview = float(np.interp(sT, s_seg, kappa_seg))
    kappa_source_local = iT_local
    allow_continuation = not bool(path.is_terminal) and not bool(path.stop_at_end)
    if preview_clamped and allow_continuation:
        boundary_local = len(s_seg) - 1 if progress_sign >= 0.0 else 0
        boundary_station = float(s_seg[boundary_local])
        boundary_kappa, kappa_source_local = last_reliable_curvature(s_seg, kappa_seg, boundary_local, progress_sign)
        signed_extension = float(sT_unclamped - boundary_station)
        x_ref, y_ref, theta_pathT_unwrapped = continue_constant_curvature(
            float(x_seg[boundary_local]),
            float(y_seg[boundary_local]),
            float(theta_unwrapped[boundary_local]),
            boundary_kappa,
            signed_extension,
        )
        kappa_preview = boundary_kappa
        sT = sT_unclamped
        preview_clamped = False
        continuation_used = True
        continuation_length_m = abs(signed_extension)
    theta_pathT = wrap_to_pi_float(theta_pathT_unwrapped)
    theta_goal = float(np.arctan2(y_ref - y2, x_ref - x2))
    theta_h = wrap_to_pi_float(theta_goal - psi2)
    s_rem = float(s_seg[-1] - s0 if progress_sign >= 0.0 else s0 - s_seg[0])
    s_rem = max(0.0, s_rem)
    preview_distance = abs(float(sT - s0))
    gamma_ref = 0.0 if preview_distance <= np.finfo(float).eps else float(
        np.arctan2(2.0 * config.geom.L1 * np.sin(theta_h), preview_distance)
    )
    steering_data = controller_steering_reference(kappa_preview, gamma_ref, config)
    # gamma_ref = clamp(gamma_ref, -np.deg2rad(35.0), np.deg2rad(35.0))
    result.update(
        gamma_ref=gamma_ref,
        gamma_lookahead_m=Llook_eff,
        gamma_curvature_abs=curvature_abs,
        gamma_lookahead_mode=str(config.gamma_lookahead_mode),
        theta_h=theta_h,
        s_rem=s_rem,
        sT=sT,
        sT_unclamped=sT_unclamped,
        iT=iT,
        theta_goal=theta_goal,
        theta_pathT=theta_pathT,
        heading_err_ref=theta_h,
        ref_mode=progress_sign,
        X_refT=x_ref,
        Y_refT=y_ref,
        preview_clamped=preview_clamped,
        kappa_preview=kappa_preview,
        delta_ref=steering_data["delta_ref"],
        delta_ref_raw=steering_data["delta_ref_raw"],
        delta_ref_tan_raw=steering_data["delta_ref_tan_raw"],
        delta_ref_denominator=steering_data["delta_ref_denominator"],
        delta_ref_valid=steering_data["delta_ref_valid"],
        continuation_used=continuation_used,
        continuation_length_m=continuation_length_m,
        kappa_source_idx=int(idx[kappa_source_local]),
        gamma_lookahead_nominal_m=Llook_eff,
        gamma_preview_distance_m=preview_distance,
        endpoint_clamped=endpoint_clamped,
        path_is_terminal=bool(path.is_terminal),
        path_stop_at_end=bool(path.stop_at_end),
    )
    return result


def last_reliable_curvature(s_seg, kappa_seg, boundary_local: int, progress_sign: float) -> tuple[float, int]:
    """Return finite curvature attached to the last nondegenerate path interval."""
    stations = np.asarray(s_seg, dtype=float)
    values = np.asarray(kappa_seg, dtype=float)
    step = -1 if progress_sign >= 0.0 else 1
    stop = -1 if step < 0 else values.size
    for idx in range(int(boundary_local), stop, step):
        if progress_sign >= 0.0:
            usable = idx > 0 and stations[idx] - stations[idx - 1] > np.finfo(float).eps
        else:
            usable = idx < stations.size - 1 and stations[idx + 1] - stations[idx] > np.finfo(float).eps
        if usable and np.isfinite(values[idx]):
            return float(values[idx]), int(idx)
    return 0.0, int(boundary_local)


def continue_constant_curvature(x0: float, y0: float, theta0: float, kappa: float, signed_distance: float):
    """Continue a nonterminal local path without consuming planner steering."""
    values = np.asarray([x0, y0, theta0, kappa, signed_distance], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Constant-curvature continuation geometry must be finite.")
    if abs(float(kappa)) <= np.finfo(float).eps:
        return (
            float(x0 + signed_distance * np.cos(theta0)),
            float(y0 + signed_distance * np.sin(theta0)),
            float(theta0),
        )
    theta1 = float(theta0 + kappa * signed_distance)
    return (
        float(x0 + (np.sin(theta1) - np.sin(theta0)) / kappa),
        float(y0 + (np.cos(theta0) - np.cos(theta1)) / kappa),
        theta1,
    )


def controller_steering_reference(kappa_preview: float, gamma_ref: float, config: FourStateMpcConfig) -> dict:
    """Invert the front-hitch trailer-curvature equation for physical steering."""
    q = float(kappa_preview)
    gamma = float(gamma_ref)
    geom = config.geom
    denominator = float(geom.L1c * (q * geom.L2 * np.sin(gamma) + np.cos(gamma)))
    numerator = float(geom.L1 * (q * geom.L2 * np.cos(gamma) - np.sin(gamma)))
    tolerance = 100.0 * np.finfo(float).eps * max(1.0, abs(numerator), abs(denominator))
    valid = bool(np.isfinite(numerator) and np.isfinite(denominator) and abs(denominator) > tolerance)
    tan_raw = float(numerator / denominator) if valid else 0.0
    delta_raw = float(np.arctan(tan_raw)) if np.isfinite(tan_raw) else 0.0
    valid = bool(valid and np.isfinite(delta_raw))
    if not valid:
        tan_raw = 0.0
        delta_raw = 0.0
    delta_ref = clamp(delta_raw, float(config.umin), float(config.umax))
    return {
        "delta_ref": delta_ref,
        "delta_ref_raw": delta_raw,
        "delta_ref_tan_raw": tan_raw,
        "delta_ref_denominator": denominator,
        "delta_ref_valid": valid,
    }


def gamma_reference_lookahead(s_seg, kappa_seg, i0_local: int, progress_sign: float, config: FourStateMpcConfig) -> tuple[float, float]:
    """Return the effective path lookahead used to compute `gamma_ref`."""
    fixed_lookahead = max(float(config.Llook), np.finfo(float).eps)
    if config.gamma_lookahead_mode == "fixed":
        curvature_abs = lookahead_abs_curvature(s_seg, kappa_seg, i0_local, progress_sign, fixed_lookahead)
        return fixed_lookahead, curvature_abs
    if config.gamma_lookahead_mode != "adaptive_curvature":
        raise ValueError(f"Unknown gamma_lookahead_mode: {config.gamma_lookahead_mode!r}")

    min_lookahead, max_lookahead = adaptive_lookahead_bounds(config)
    nominal_lookahead = clamp(fixed_lookahead, min_lookahead, max_lookahead)
    curvature_window_m = adaptive_curvature_window_m(config, nominal_lookahead)
    curvature_abs = lookahead_abs_curvature(s_seg, kappa_seg, i0_local, progress_sign, curvature_window_m)
    curvature_scale = curvature_abs * max(float(config.geom.L2), np.finfo(float).eps)
    gain = max(float(config.adaptive_gamma_curvature_gain), 0.0)
    lookahead = nominal_lookahead / (1.0 + gain * curvature_scale)
    return clamp(lookahead, min_lookahead, max_lookahead), curvature_abs


def adaptive_lookahead_bounds(config: FourStateMpcConfig) -> tuple[float, float]:
    """Resolve adaptive gamma lookahead bounds, defaulting to trailer-length ratios."""
    trailer_length = max(float(config.geom.L2), np.finfo(float).eps)
    min_lookahead = config.adaptive_gamma_lookahead_min_m
    if min_lookahead is None:
        min_lookahead = float(config.adaptive_gamma_lookahead_min_L2_ratio) * trailer_length
    max_lookahead = config.adaptive_gamma_lookahead_max_m
    if max_lookahead is None:
        max_lookahead = float(config.adaptive_gamma_lookahead_max_L2_ratio) * trailer_length
    min_lookahead = max(float(min_lookahead), np.finfo(float).eps)
    max_lookahead = max(float(max_lookahead), np.finfo(float).eps)
    if max_lookahead < min_lookahead:
        raise ValueError("adaptive gamma max lookahead must be greater than or equal to min lookahead")
    return min_lookahead, max_lookahead


def adaptive_curvature_window_m(config: FourStateMpcConfig, nominal_lookahead: float) -> float:
    """Resolve the path arc used to sense upcoming curvature."""
    if config.adaptive_gamma_curvature_window_m is not None:
        return max(float(config.adaptive_gamma_curvature_window_m), np.finfo(float).eps)
    trailer_window = min(0.5 * max(float(config.geom.L2), 0.0), 6.0)
    return max(float(nominal_lookahead), trailer_window, np.finfo(float).eps)


def lookahead_abs_curvature(s_seg, kappa_seg, i0_local: int, progress_sign: float, window_m: float) -> float:
    """Return representative absolute curvature over the upcoming path arc."""
    s_seg = np.asarray(s_seg, dtype=float)
    kappa_seg = np.asarray(kappa_seg, dtype=float)
    s0 = float(s_seg[i0_local])
    if progress_sign >= 0.0:
        mask = (s_seg >= s0) & (s_seg <= s0 + window_m)
    else:
        mask = (s_seg <= s0) & (s_seg >= s0 - window_m)
    kappa_window = np.abs(kappa_seg[mask])
    kappa_window = kappa_window[np.isfinite(kappa_window)]
    if kappa_window.size == 0:
        current = abs(float(kappa_seg[i0_local]))
        return current if np.isfinite(current) else 0.0
    return float(np.max(kappa_window))


def segment_index_heading(x_seg, y_seg, i_local: int):
    """Recover path tangent heading near a segment index."""
    if i_local < len(x_seg) - 1:
        dx = x_seg[i_local + 1] - x_seg[i_local]
        dy = y_seg[i_local + 1] - y_seg[i_local]
    else:
        dx = x_seg[i_local] - x_seg[i_local - 1]
        dy = y_seg[i_local] - y_seg[i_local - 1]
    return float(np.arctan2(dy, dx))
