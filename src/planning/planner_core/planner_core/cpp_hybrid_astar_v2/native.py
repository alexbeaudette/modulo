"""Dedicated ctypes binding for the C++ Hybrid A* V2 native ABI."""

from __future__ import annotations

import ctypes as c
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from planner_core.common import trailer_rear_axle_position
from planner_core.common.parking_goal import PARKING_ORIENTATION_POLICY_NOMINAL
from planner_core.cpp_hybrid_astar_v1.native import (
    API_VERSION,
    AwttPlanRequest,
    AwttPlanRequestV2 as _V1AwttPlanRequestV2,
    AwttPlanResult,
    AwttPlanResultV2 as _V1AwttPlanResultV2,
    _COUNTERS,
)


class AwttPlanRequestV2(c.Structure):
    """V2 request; new fields are append-only relative to the V1 ABI."""

    _fields_ = [
        *_V1AwttPlanRequestV2._fields_,
        ("maximum_steering_change_per_metre", c.c_double),
        ("steering_bin_width_rad", c.c_double),
        ("adaptive_steering_selection", c.c_int),
        ("adaptive_steering_grid_rad", c.c_double),
        ("adaptive_steering_local_steps", c.c_int),
        ("steering_target_count", c.c_int),
        ("steering_targets_rad", c.POINTER(c.c_double)),
    ]


class AwttPlanResultV2(c.Structure):
    """V2 result; diagnostics are appended after the V1 size handshake."""

    _fields_ = [
        *_V1AwttPlanResultV2._fields_,
        ("duplicate_rate_saturated_actions", c.c_uint64),
        ("maximum_observed_steering_change_per_metre", c.c_double),
    ]


API_VERSION_V3 = 3


class AwttCandidateV3(c.Structure):
    _fields_ = [
        ("struct_size", c.c_uint32),
        ("api_version", c.c_uint32),
        ("candidate_id", c.c_uint64),
        ("processed_expansions", c.c_uint64),
        ("x", c.c_double),
        ("y", c.c_double),
        ("yaw", c.c_double),
        ("trailer_yaw", c.c_double),
        ("incoming_steering_rad", c.c_double),
        ("incoming_direction", c.c_int),
        ("gate_status", c.c_int),
        ("gate_distance_m", c.c_double),
        ("remaining_ms", c.c_double),
    ]


class AwttCandidateSuffixV3(c.Structure):
    _fields_ = [
        ("struct_size", c.c_uint32),
        ("api_version", c.c_uint32),
        ("control_capacity", c.c_int),
        ("control_count", c.c_int),
        ("controls", c.POINTER(c.c_double)),
        ("family_id", c.c_int),
        ("variant_id", c.c_int),
        ("seed_id", c.c_int),
    ]


AwttCandidateCallbackV3 = c.CFUNCTYPE(
    c.c_int,
    c.POINTER(AwttCandidateV3),
    c.POINTER(AwttCandidateSuffixV3),
    c.c_void_p,
)


class AwttPlanRequestV3(c.Structure):
    _fields_ = [
        ("struct_size", c.c_uint32),
        ("api_version", c.c_uint32),
        ("base", AwttPlanRequestV2),
        ("direct_goal_gate_enabled", c.c_int),
        ("direct_goal_dijkstra_distance_m", c.c_double),
        ("direct_goal_gate_clearance_radius_m", c.c_double),
        ("candidate_min_expansion_interval", c.c_uint64),
        ("candidate_fallback_expansion_interval", c.c_uint64),
        ("candidate_max_attempts", c.c_uint64),
        ("candidate_attempt_time_limit_ms", c.c_double),
        ("candidate_total_time_limit_ms", c.c_double),
        ("ordinary_search_reserve_ms", c.c_double),
        ("callback_control_capacity", c.c_int),
        ("candidate_callback", AwttCandidateCallbackV3),
        ("candidate_user_data", c.c_void_p),
        ("guidance_pose_count", c.c_int),
        ("guidance_poses", c.POINTER(c.c_double)),
        ("guidance_yaw_weight_m", c.c_double),
        ("guidance_heuristic_weight", c.c_double),
        ("first_motion_direction", c.c_int),
        ("parking_trailer_yaw_either_polarity", c.c_int),
        ("traversal_cost_count", c.c_int),
        ("traversal_cost", c.POINTER(c.c_float)),
        ("clearance_gap_m", c.c_double),
        ("clearance_gap_weight", c.c_double),
        ("guidance_turn_radius_m", c.c_double),
        ("guidance_cell_m", c.c_double),
    ]


class AwttPlanResultV3(c.Structure):
    _fields_ = [
        ("struct_size", c.c_uint32),
        ("api_version", c.c_uint32),
        ("base", AwttPlanResultV2),
        ("gate_queries", c.c_uint64),
        ("gate_reachable", c.c_uint64),
        ("gate_unreachable", c.c_uint64),
        ("gate_unavailable", c.c_uint64),
        ("gate_outside", c.c_uint64),
        ("gate_goal_blocked", c.c_uint64),
        ("candidate_callbacks", c.c_uint64),
        ("candidate_callback_rejected", c.c_uint64),
        ("candidate_callback_errors", c.c_uint64),
        ("candidate_suffix_invalid", c.c_uint64),
        ("candidate_suffix_accepted", c.c_uint64),
    ]


@dataclass(frozen=True)
class NativeCandidate:
    candidate_id: int
    processed_expansions: int
    state: tuple[float, float, float, float, bool]
    incoming_steering: float
    incoming_direction: int
    gate_status: int
    gate_distance_m: float | None
    remaining_seconds: float


@dataclass(frozen=True)
class NativeSuffix:
    controls: tuple[tuple[float, float], ...]
    family_id: int = 0
    variant_id: int = 0
    seed_id: int = 0


@dataclass(frozen=True)
class NativePlan:
    success: bool
    message: str
    states: tuple[tuple[float, float, float, float, bool], ...]
    controls: tuple[tuple[float, float], ...]
    elapsed_seconds: float
    counters: dict[str, int]
    final_replay_valid: bool
    steering_rate_evaluated: bool
    minimum_switch_distance_evaluated: bool
    retained_branch_label: str
    maximum_observed_steering_change_per_metre: float


def _library_path(explicit=None):
    if explicit:
        candidates = [Path(explicit)]
    elif os.environ.get("AWTT_V2_PLANNER_LIBRARY"):
        candidates = [Path(os.environ["AWTT_V2_PLANNER_LIBRARY"])]
    else:
        names = (
            "autoware_truck_trailer_planner.dll",
            "libautoware_truck_trailer_planner.so",
            "libautoware_truck_trailer_planner.dylib",
        )
        root = Path(__file__).resolve().parents[4]
        build = root / "src/cpp_hybrid_astar_v2/cpp_autoware_planner/build"
        candidates = [build / "Release" / name for name in names]
        candidates += [build / name for name in names]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "cpp_hybrid_astar_v2 was selected but its native fallback library was not found; "
        "build src/cpp_hybrid_astar_v2/cpp_autoware_planner and pass library_path "
        "or set AWTT_V2_PLANNER_LIBRARY"
    )


class NativePlanner:
    def __init__(self, library_path=None):
        path = _library_path(library_path)
        self.path = path
        self.library = c.CDLL(str(path))
        self.learning_trace_cap = 0
        self.last_learning_trace = None
        self._learning_active = False
        try:
            self.plan_v2 = self.library.awtt_plan_v2
            self.free_v2 = self.library.awtt_free_result_v2
        except AttributeError as exc:
            raise RuntimeError(
                f"native library {path} lacks required awtt_plan_v2 ABI; rebuild this checkout"
            ) from exc
        self.plan_v2.argtypes = [
            c.POINTER(AwttPlanRequestV2), c.POINTER(AwttPlanResultV2)
        ]
        self.plan_v2.restype = c.c_int
        self.free_v2.argtypes = [c.POINTER(AwttPlanResultV2)]

        self.plan_v3 = getattr(self.library, "awtt_plan_v3", None)
        self.free_v3 = getattr(self.library, "awtt_free_result_v3", None)
        if self.plan_v3 is not None and self.free_v3 is not None:
            self.plan_v3.argtypes = [
                c.POINTER(AwttPlanRequestV3), c.POINTER(AwttPlanResultV3)
            ]
            self.plan_v3.restype = c.c_int
            self.free_v3.argtypes = [c.POINTER(AwttPlanResultV3)]

    def plan(
        self,
        request,
        goal,
        config,
        initial_steering: float,
        *,
        candidate_callback=None,
        guidance_poses=(),
        guidance_yaw_weight_m=0.0,
        guidance_heuristic_weight=1.0,
        first_motion_direction=0,
        traversal_cost=None,
        clearance_gap_m=0.0,
        clearance_gap_weight=0.0,
        guidance_turn_radius_m=0.0,
        guidance_cell_m=1.0,
    ) -> NativePlan:
        """Plan natively; ``guidance_poses`` rows are (x, y, yaw, cost_to_goal_m).

        ``first_motion_direction`` (+1/-1, 0 = unrestricted) fixes the gear of
        the first motion of every accepted path. Guidance and the first-motion
        constraint use the V3 ABI, which is also selected, with no callback,
        when only these options are requested. ``guidance_turn_radius_m`` > 0
        makes the guidance a (cell, heading) route field with arcs of that
        radius on a ``guidance_cell_m`` grid.
        """
        if first_motion_direction not in (-1, 0, 1):
            raise ValueError("first_motion_direction must be -1, 0 or +1")
        if not self._learning_active:
            self.last_learning_trace = None
        for name, value in (
            ("guidance_turn_radius_m", guidance_turn_radius_m),
            ("guidance_cell_m", guidance_cell_m),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        v2_config = config
        config = v2_config.fallback
        grid, geometry = request.collision_checker.grid, request.geometry
        if (
            not math.isfinite(initial_steering)
            or abs(initial_steering) > config.maximum_steering_rad + 1.0e-12
        ):
            raise ValueError("initial steering exceeds configured steering limit")
        if not config.connectors.connector_first:
            raise ValueError("connector_first=False is unsupported by the native V2 ABI")
        if config.costs.path_weight != 1.0:
            raise ValueError("path_weight is fixed at 1.0 by the native V2 ABI")

        data = (c.c_byte * len(grid.data))(*grid.data)
        actions = config.primitives.resolved_steering_angles(
            config.maximum_steering_rad
        )
        action_array = (c.c_double * len(actions))(*actions)
        base = AwttPlanRequest(
            grid.width, grid.height, grid.resolution, grid.origin_x, grid.origin_y,
            grid.origin_yaw, data, request.start.x1, request.start.y1,
            request.start.psi1, request.start.psi2, goal.nominal_state.x1,
            goal.nominal_state.y1, goal.nominal_state.psi1,
            goal.nominal_state.psi2, geometry.truck_wheelbase,
            geometry.truck_width, geometry.truck_front_overhang,
            geometry.truck_rear_overhang, geometry.trailer_wheelbase,
            geometry.trailer_width, geometry.trailer_front_overhang,
            geometry.trailer_rear_overhang, geometry.hitch_offset,
            geometry.collision_margin, config.discretization.xy_resolution_m,
            config.discretization.tractor_yaw_bins,
            config.discretization.trailer_yaw_bins,
            config.budgets.wall_time_seconds * 1000.0,
            config.propagation.fixed_edge_length_m, (len(actions) - 1) // 2,
            config.maximum_steering_rad, int(config.primitives.enable_reverse),
            0, config.maximum_articulation_rad,
            config.collision.body_sample_resolution_m,
            config.collision.obstacle_threshold, 1, 1,
            int(config.connectors.two_stage_reeds_shepp), 1, 0, 0.0,
            config.connectors.shot_distance_m, config.connectors.shot_step_m,
            config.connectors.shot_interval_expansions, goal.position_tolerance,
            goal.position_tolerance, goal.truck_yaw_tolerance,
            getattr(goal, "maximum_abs_trailer_yaw_error", None)
            or goal.trailer_yaw_tolerance,
            config.costs.heuristic_weight, config.costs.steering_weight,
            config.costs.reverse_weight, 0, 0.0,
            config.costs.steering_change_weight,
            config.costs.direction_switch_penalty,
            config.costs.articulation_weight,
        )
        p = config.propagation
        parking_origin_x, parking_origin_y = trailer_rear_axle_position(
            goal.nominal_state, geometry
        )
        envelope = goal.envelope
        trailer_yaw_tolerance = getattr(
            goal, "maximum_abs_trailer_yaw_error", None
        )
        dynamics = v2_config.steering_dynamics
        native_request = AwttPlanRequestV2(
            c.sizeof(AwttPlanRequestV2), API_VERSION, base, initial_steering,
            -1 if request.start.reverse else 1,
            # A goal may expose a native direction (0 = any arrival gear).
            getattr(goal, "native_goal_direction", goal.requested_arrival_direction),
            config.budgets.maximum_expansions, p.resolution_m, int(p.adaptive),
            p.far_edge_length_m, p.middle_edge_length_m, p.near_edge_length_m,
            p.far_distance_m, p.near_distance_m,
            p.clearance_shorten_threshold_m,
            p.articulation_shorten_threshold_rad,
            int(config.discretization.direction_aware_dominance),
            int(config.connectors.reeds_shepp_cache),
            int(config.connectors.rs_prefilter_enabled),
            config.connectors.shot_step_m,
            int(config.collision.cascade_enabled),
            int(config.final_replay_required), 0, 1, parking_origin_x,
            parking_origin_y, goal.parking_yaw, envelope.minimum_longitudinal,
            envelope.maximum_longitudinal, envelope.minimum_lateral,
            envelope.maximum_lateral,
            int(goal.parking_orientation_policy == PARKING_ORIENTATION_POLICY_NOMINAL),
            goal.maximum_abs_articulation,
            int(trailer_yaw_tolerance is not None),
            float(trailer_yaw_tolerance or 0.0), goal.maximum_abs_steering,
            int(config.primitives.enable_forward),
            int(config.connectors.physical_straight_shot),
            config.diagnostics.maximum_trace_records,
            int(config.costs.articulated_heuristic_guidance),
            config.costs.trailer_position_heuristic_weight,
            config.costs.truck_yaw_heuristic_weight,
            config.costs.trailer_yaw_heuristic_weight,
            config.costs.terminal_direction_heuristic_weight,
            int(config.primitives.near_goal_refinement_enabled),
            config.primitives.near_goal_refinement_distance_m,
            config.primitives.near_goal_turning_steps,
            int(config.connectors.multi_radius_reeds_shepp),
            dynamics.maximum_steering_change_per_metre,
            dynamics.steering_bin_width_rad,
            int(dynamics.adaptive_steering_selection),
            dynamics.adaptive_steering_grid_rad,
            dynamics.adaptive_steering_local_steps,
            len(actions),
            action_array,
        )
        either_polarity_yaw = bool(getattr(goal, "native_trailer_yaw_either_polarity", False))
        cost_array = None
        if traversal_cost is not None:
            import numpy as np

            cost_array = np.ascontiguousarray(traversal_cost, dtype=np.float32).ravel()
            if cost_array.size != grid.width * grid.height:
                raise ValueError("traversal_cost must have one value per grid cell")
            if not np.all(np.isfinite(cost_array)) or np.any(cost_array < 0.0):
                raise ValueError("traversal_cost must be finite and nonnegative")
        soft_gap = clearance_gap_m > 0.0 and clearance_gap_weight > 0.0
        using_v3 = (
            bool(self.learning_trace_cap)
            or candidate_callback is not None
            or bool(guidance_poses)
            or first_motion_direction != 0
            or either_polarity_yaw
            or cost_array is not None
            or soft_gap
        )
        callback_error: list[BaseException] = []
        callback_handle = None
        capturing = False
        if using_v3:
            if self.plan_v3 is None or self.free_v3 is None:
                raise RuntimeError(
                    f"native library {self.path} lacks required awtt_plan_v3 ABI; "
                    "rebuild this checkout"
                )
            local = v2_config.local_connectors

            def bridge(candidate_pointer, suffix_pointer, _user_data):
                try:
                    value = candidate_pointer.contents
                    candidate = NativeCandidate(
                        int(value.candidate_id),
                        int(value.processed_expansions),
                        (
                            float(value.x),
                            float(value.y),
                            float(value.yaw),
                            float(value.trailer_yaw),
                            value.incoming_direction < 0,
                        ),
                        float(value.incoming_steering_rad),
                        int(value.incoming_direction),
                        int(value.gate_status),
                        (
                            float(value.gate_distance_m)
                            if int(value.gate_status) == 0
                            else None
                        ),
                        max(0.0, float(value.remaining_ms) / 1000.0),
                    )
                    proposed = candidate_callback(candidate)
                    if proposed is None:
                        return 0
                    if not isinstance(proposed, NativeSuffix):
                        proposed = NativeSuffix(tuple(proposed))
                    suffix = suffix_pointer.contents
                    if len(proposed.controls) > suffix.control_capacity:
                        return -2
                    for index, (distance, steering) in enumerate(proposed.controls):
                        suffix.controls[2 * index] = float(distance)
                        suffix.controls[2 * index + 1] = float(steering)
                    suffix.control_count = len(proposed.controls)
                    suffix.family_id = int(proposed.family_id)
                    suffix.variant_id = int(proposed.variant_id)
                    suffix.seed_id = int(proposed.seed_id)
                    return 1
                except BaseException as error:  # never unwind through the C ABI
                    callback_error.append(error)
                    return -1

            callback_handle = (
                AwttCandidateCallbackV3(bridge)
                if candidate_callback is not None
                else AwttCandidateCallbackV3()
            )
            guidance = tuple(
                float(value) for row in guidance_poses for value in row
            )
            if len(guidance) != 4 * len(guidance_poses):
                raise ValueError("guidance poses must be (x, y, yaw, cost_to_goal_m) rows")
            guidance_array = (c.c_double * max(1, len(guidance)))(*guidance)
            request_v3 = AwttPlanRequestV3(
                c.sizeof(AwttPlanRequestV3),
                API_VERSION_V3,
                native_request,
                int(local.enabled and candidate_callback is not None),
                local.direct_goal_dijkstra_distance_m,
                local.clearance_radius_m,
                local.min_processed_expansion_interval,
                local.fallback_processed_expansion_interval,
                local.max_attempts,
                1000.0 * local.per_attempt_seconds,
                1000.0 * local.cumulative_seconds,
                1000.0 * local.reserved_search_seconds,
                local.callback_control_capacity,
                callback_handle,
                None,
                len(guidance_poses),
                guidance_array,
                float(guidance_yaw_weight_m),
                float(guidance_heuristic_weight),
                int(first_motion_direction),
                int(either_polarity_yaw),
                0 if cost_array is None else int(cost_array.size),
                (
                    c.POINTER(c.c_float)()
                    if cost_array is None
                    else cost_array.ctypes.data_as(c.POINTER(c.c_float))
                ),
                float(clearance_gap_m) if soft_gap else 0.0,
                float(clearance_gap_weight) if soft_gap else 0.0,
                float(guidance_turn_radius_m) if guidance_poses else 0.0,
                float(guidance_cell_m),
            )
            result = AwttPlanResultV3(c.sizeof(AwttPlanResultV3), API_VERSION_V3)
            if self.learning_trace_cap and not self._learning_active:
                capturing = True
                capture = getattr(self.library, "awtt_plan_v3_with_trace", None)
                free_trace = getattr(self.library, "awtt_free_trace", None)
                if capture is None or free_trace is None:
                    raise RuntimeError("learning capture requires rebuilt native trace ABI")
                capture.argtypes = [c.POINTER(AwttPlanRequestV3), c.POINTER(AwttPlanResultV3), c.c_uint64, c.POINTER(c.c_void_p)]
                capture.restype = c.c_int
                free_trace.argtypes = [c.c_void_p]
                payload = c.c_void_p()
                self._learning_active = True
                self.last_learning_trace = None
                try:
                    status = capture(c.byref(request_v3), c.byref(result), self.learning_trace_cap, c.byref(payload))
                    self.last_learning_trace = json.loads(c.string_at(payload).decode()) if payload.value else None
                finally:
                    if payload.value:
                        free_trace(payload)
                    self._learning_active = False
            else:
                status = self.plan_v3(c.byref(request_v3), c.byref(result))
            core = result.base
        else:
            result = AwttPlanResultV2(c.sizeof(AwttPlanResultV2), API_VERSION)
            status = self.plan_v2(c.byref(native_request), c.byref(result))
            core = result
        try:
            expected_size = c.sizeof(AwttPlanResultV3 if using_v3 else AwttPlanResultV2)
            expected_version = API_VERSION_V3 if using_v3 else API_VERSION
            if result.struct_size != expected_size:
                raise RuntimeError(
                    "native ABI struct-size mismatch: "
                    f"{result.struct_size} != {expected_size}; "
                    "rebuild the native Release library"
                )
            if result.api_version != expected_version:
                raise RuntimeError(
                    f"native ABI version mismatch: {result.api_version}"
                )
            if core.consumed_request_struct_size != c.sizeof(AwttPlanRequestV2):
                raise RuntimeError(
                    "native ABI request-size mismatch: "
                    f"{core.consumed_request_struct_size} != {c.sizeof(AwttPlanRequestV2)}; "
                    "rebuild the native Release library"
                )
            message = (
                core.base.message.decode("utf-8", "replace")
                if core.base.message else ""
            )
            if status != 0:
                if callback_error:
                    raise RuntimeError("candidate callback failed") from callback_error[0]
                symbol = "awtt_plan_v3" if using_v3 else "awtt_plan_v2"
                raise RuntimeError(f"{symbol} returned {status}: {message}")
            states = tuple(
                tuple(core.base.states[5 * i + j] for j in range(4))
                + (bool(core.base.states[5 * i + 4]),)
                for i in range(core.base.state_count)
            )
            controls = tuple(
                (core.controls[2 * i], core.controls[2 * i + 1])
                for i in range(core.control_count)
            )
            if capturing and self.last_learning_trace is not None:
                self.last_learning_trace["native_states"] = states
                self.last_learning_trace["native_controls"] = controls
            label = (
                core.retained_branch_label.decode("utf-8", "replace")
                if core.retained_branch_label else ""
            )
            counters = {
                name: int(getattr(core, name)) for name in _COUNTERS
            }
            counters["duplicate_rate_saturated_actions"] = int(
                core.duplicate_rate_saturated_actions
            )
            if using_v3:
                for name, _field_type in AwttPlanResultV3._fields_[3:]:
                    counters[name] = int(getattr(result, name))
            return NativePlan(
                bool(core.base.success), message, states, controls,
                core.base.elapsed_sec, counters,
                bool(core.final_replay_valid),
                bool(core.steering_rate_evaluated),
                bool(core.minimum_switch_distance_evaluated), label,
                float(core.maximum_observed_steering_change_per_metre),
            )
        finally:
            if using_v3:
                self.free_v3(c.byref(result))
            else:
                self.free_v2(c.byref(result))


__all__ = [
    "API_VERSION", "API_VERSION_V3", "AwttCandidateV3",
    "AwttCandidateSuffixV3", "AwttPlanRequestV2", "AwttPlanRequestV3",
    "AwttPlanResultV2", "AwttPlanResultV3", "NativeCandidate", "NativePlan",
    "NativePlanner", "NativeSuffix",
]
