"""Matched pose/input preview and nonlinear rollout for articulated tracking."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .models import (
    continuous_A_matrix,
    continuous_B_matrix,
    continuous_dynamics,
    signed_hitch_offset,
)
from .qp_solver import build_time_varying_prediction_matrices


def planned_tracking_reference(state, ref, path, label, fallback_speed, config):
    """Sample all references at matching truck stations on the active segment.

    Path positions describe the trailer axle, but velocity is signed truck
    speed. Reconstruct the truck axle before advancing station. Recover the
    physical steering feedforward from truck yaw per signed truck distance.
    The preview restarts at the measured path projection each cycle; it does
    not advance a wall-clock trajectory while the vehicle is stopped.
    """
    indices = np.flatnonzero(path.label == label)
    local = int(np.flatnonzero(indices == ref.i0)[0])
    theta = np.unwrap(path.theta[indices])
    theta += 2 * np.pi * np.round((float(state[2]) - theta[local]) / (2 * np.pi))
    gamma = np.clip(np.unwrap(path.gamma[indices]), -config.gamma_max_rad, config.gamma_max_rad)
    truck_yaw = theta + gamma
    truck_x = (path.x[indices] + config.geom.L2 * np.cos(theta)
               + config.geom.L1c * np.cos(truck_yaw))
    truck_y = (path.y[indices] + config.geom.L2 * np.sin(theta)
               + config.geom.L1c * np.sin(truck_yaw))
    station = np.r_[0.0, np.cumsum(np.hypot(np.diff(truck_x), np.diff(truck_y)))]
    if np.any(np.diff(station) <= 0) or not np.all(np.isfinite(station)):
        raise ValueError("Planned tracking needs distinct finite truck axle samples.")
    if indices.size > 1:
        curvature = np.gradient(truck_yaw, station) * path.direction[indices]
        steering = np.clip(np.arctan(config.geom.L1 * curvature), config.umin, config.umax)
    else:
        steering = np.zeros(1)
    speed = (path.velocity[indices] if path.velocity is not None
             else np.full(indices.size, fallback_speed))
    stations = np.empty(config.N + 1)
    stations[0] = station[local]
    for stage in range(config.N):
        planned_speed = abs(float(np.interp(stations[stage], station, speed)))
        stations[stage + 1] = min(stations[stage] + planned_speed * config.Ts, station[-1])
    states = np.array([
        np.interp(stations, station, values)
        for values in (path.x[indices], path.y[indices], theta, gamma)
    ]).T
    inputs = np.array([
        np.interp(stations[:-1], station, values) for values in (steering, speed)
    ])
    # Report the nearest input-reference sample for diagnostics.
    reference_indices = indices[np.argmin(np.abs(station[:, None] - stations[:-1]), axis=0)]
    return replace(ref, X_des=states[1:, 0], Y_des=states[1:, 1],
                   theta_des=states[1:, 2], gamma_des=states[1:, 3]), inputs, reference_indices


def rollout_prediction(state, reference_inputs, previous_input, lower, upper, config):
    """Linearize each stage along a nonlinear rollout with feasible inputs.

    Using the planned signed motion for the nominal future inputs preserves
    steering authority when measured speed is zero. Bounds and input-rate
    limits remain exactly those used by the QP; the executed command remains
    the optimizer's decision, including zero speed when it is appropriate.
    """
    nominal_input = np.clip(np.asarray(previous_input, dtype=float), lower, upper)
    nominal_state = np.asarray(state, dtype=float).copy()
    state_history = [nominal_state.copy()]
    input_history, As, Bs, Ws = [], [], [], []
    hitch = signed_hitch_offset(config.geom)
    rate_lower = np.array([config.delta_umin, config.V1_rate_min])
    rate_upper = np.array([config.delta_umax, config.V1_rate_max])
    for desired in reference_inputs.T:
        target = np.clip(desired, lower, upper)
        nominal_input = nominal_input + np.clip(target - nominal_input, rate_lower, rate_upper)
        delta, speed = nominal_input
        A = continuous_A_matrix(config.geom.L1, hitch, config.geom.L2, delta,
                                nominal_state[2], nominal_state[3], speed)
        B_delta = continuous_B_matrix(config.geom.L1, hitch, config.geom.L2, delta,
                                      nominal_state[2], nominal_state[3], speed).reshape(4)
        B = np.column_stack([B_delta, continuous_dynamics(nominal_state, delta, 1.0, config)])
        derivative = continuous_dynamics(nominal_state, delta, speed, config)
        # Euler discretization matches the nonlinear controller prediction.
        # Keep nominal angles continuous; wrap angle differences, not this rollout.
        As.append(np.eye(4) + config.Ts * A)
        Bs.append(config.Ts * B)
        Ws.append(config.Ts * (derivative - A @ nominal_state - B @ nominal_input))
        nominal_state = nominal_state + config.Ts * derivative
        state_history.append(nominal_state.copy())
        input_history.append(nominal_input.copy())
    matrices = build_time_varying_prediction_matrices(np.array(As), np.array(Bs), np.array(Ws))
    return matrices, np.array(state_history), np.array(input_history).T
