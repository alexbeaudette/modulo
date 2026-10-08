"""Strict ctypes binding for ``awtt_plan_v2``.

The legacy symbol is intentionally not used: it lacks physical controls,
reliable work counters, and explicit validation capability flags.
"""

from __future__ import annotations

import ctypes as c
import math
import os
from dataclasses import dataclass
from planner_core.common import trailer_rear_axle_position
from planner_core.common.parking_goal import PARKING_ORIENTATION_POLICY_NOMINAL
from pathlib import Path

from .config import CppHybridAStarV1Config

API_VERSION = 2


class AwttPlanRequest(c.Structure):
    _fields_ = [
        ("width", c.c_int), ("height", c.c_int), ("resolution", c.c_double),
        ("origin_x", c.c_double), ("origin_y", c.c_double), ("origin_yaw", c.c_double),
        ("data", c.POINTER(c.c_byte)),
        ("start_x", c.c_double), ("start_y", c.c_double), ("start_yaw", c.c_double),
        ("start_trailer_yaw", c.c_double), ("goal_x", c.c_double), ("goal_y", c.c_double),
        ("goal_yaw", c.c_double), ("goal_trailer_yaw", c.c_double),
        ("tractor_wheel_base", c.c_double), ("tractor_width", c.c_double),
        ("tractor_front_overhang", c.c_double), ("tractor_rear_overhang", c.c_double),
        ("trailer_wheel_base", c.c_double), ("trailer_width", c.c_double),
        ("trailer_front_overhang", c.c_double), ("trailer_rear_overhang", c.c_double),
        ("tractor_base2hinge", c.c_double), ("collision_margin", c.c_double),
        ("xy_resolution", c.c_double), ("theta_size", c.c_int), ("trailer_theta_size", c.c_int),
        ("time_limit_ms", c.c_double), ("step_length", c.c_double), ("turning_steps", c.c_int),
        ("max_steering_angle_rad", c.c_double), ("use_back", c.c_int),
        ("only_behind_solutions", c.c_int), ("max_articulation_angle", c.c_double),
        ("body_sample_resolution", c.c_double), ("obstacle_threshold", c.c_int),
        ("use_constrained_heuristic", c.c_int), ("use_unconstrained_heuristic", c.c_int),
        ("use_reeds_shepp_shot", c.c_int), ("use_hybrid_astar_fallback", c.c_int),
        ("require_reverse_rs_when_goal_behind", c.c_int),
        ("min_reverse_ratio_for_rs_shot", c.c_double), ("reeds_shepp_shot_distance", c.c_double),
        ("reeds_shepp_shot_step", c.c_double), ("reeds_shepp_shot_interval", c.c_int),
        ("lateral_goal_range", c.c_double), ("longitudinal_goal_range", c.c_double),
        ("angle_goal_range", c.c_double), ("trailer_angle_goal_range", c.c_double),
        ("distance_heuristic_weight", c.c_double), ("curve_weight", c.c_double),
        ("reverse_weight", c.c_double), ("prefer_reverse_when_goal_behind", c.c_int),
        ("forward_penalty_when_goal_behind", c.c_double),
        ("steering_change_weight", c.c_double), ("direction_change_weight", c.c_double),
        ("trailer_yaw_weight", c.c_double),
    ]


class AwttPlanResult(c.Structure):
    _fields_ = [
        ("success", c.c_int), ("expanded", c.c_int), ("elapsed_sec", c.c_double),
        ("state_count", c.c_int), ("action_count", c.c_int),
        ("debug_expanded_count", c.c_int), ("debug_edge_count", c.c_int),
        ("states", c.POINTER(c.c_double)), ("actions", c.POINTER(c.c_double)),
        ("debug_expanded", c.POINTER(c.c_double)), ("debug_edges", c.POINTER(c.c_double)),
        ("message", c.c_char_p),
    ]


class AwttPlanRequestV2(c.Structure):
    _fields_ = [
        ("struct_size", c.c_uint32), ("api_version", c.c_uint32), ("base", AwttPlanRequest),
        ("start_steering_rad", c.c_double), ("start_direction", c.c_int),
        ("goal_direction", c.c_int), ("max_expansions", c.c_uint64),
        ("propagation_resolution_m", c.c_double), ("adaptive_primitives", c.c_int),
        ("primitive_far_length_m", c.c_double), ("primitive_medium_length_m", c.c_double),
        ("primitive_near_length_m", c.c_double), ("primitive_far_distance_m", c.c_double),
        ("primitive_near_distance_m", c.c_double), ("adaptive_clearance_threshold_m", c.c_double),
        ("adaptive_articulation_threshold_rad", c.c_double),
        ("direction_aware_dominance", c.c_int), ("rs_heuristic_cache", c.c_int),
        ("rs_prefilter_enabled", c.c_int), ("rs_prefilter_resolution_m", c.c_double),
        ("collision_cascade", c.c_int), ("final_replay_required", c.c_int),
        ("automatic_restart", c.c_int),
        ("goal_region_enabled", c.c_int), ("parking_origin_x", c.c_double),
        ("parking_origin_y", c.c_double), ("parking_yaw", c.c_double),
        ("parking_min_longitudinal", c.c_double), ("parking_max_longitudinal", c.c_double),
        ("parking_min_lateral", c.c_double), ("parking_max_lateral", c.c_double),
        ("parking_nominal_orientation", c.c_int),
        ("parking_max_abs_articulation", c.c_double),
        ("parking_require_trailer_yaw", c.c_int),
        ("parking_trailer_yaw_tolerance", c.c_double),
        ("parking_max_abs_steering", c.c_double),
        ("use_forward", c.c_int),
        ("use_straight_shot", c.c_int),
        ("debug_record_cap", c.c_uint64),
        ("use_articulated_heuristic_guidance", c.c_int),
        ("trailer_position_heuristic_weight", c.c_double),
        ("truck_yaw_heuristic_weight", c.c_double),
        ("trailer_goal_yaw_heuristic_weight", c.c_double),
        ("terminal_direction_heuristic_weight", c.c_double),
        ("near_goal_steering_refinement", c.c_int),
        ("near_goal_refinement_distance_m", c.c_double),
        ("near_goal_turning_steps", c.c_int),
        ("multi_radius_rs_connectors", c.c_int),
    ]


_COUNTERS = ("queue_pops", "stale_pops", "processed_expansions", "generated_actions", "valid_successors", "admitted_nodes", "peak_open_size", "straight_attempts", "rs_generated", "rs_screened_out", "rs_screen_passes", "rs_screen_uncertain", "rs_full_replays", "rs_rejected", "rs_cache_queries", "rs_cache_hits", "rs_cache_misses", "collision_queries", "collision_broad_phase_queries", "collision_broad_phase_hits", "collision_broad_phase_misses", "collision_broad_phase_circle_queries", "exact_footprint_checks", "exact_collisions")


class AwttPlanResultV2(c.Structure):
    _fields_ = [
        ("struct_size", c.c_uint32), ("api_version", c.c_uint32), ("base", AwttPlanResult),
        ("control_count", c.c_int), ("controls", c.POINTER(c.c_double)),
        *((name, c.c_uint64) for name in _COUNTERS),
        ("final_replay_valid", c.c_int), ("steering_rate_evaluated", c.c_int),
        ("minimum_switch_distance_evaluated", c.c_int),
        ("retained_branch_label", c.c_char_p),
        ("consumed_request_struct_size", c.c_uint32),
    ]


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


def _library_path(explicit=None) -> Path:
    if explicit:
        candidates = [Path(explicit)]
    elif os.environ.get("AWTT_PLANNER_LIBRARY"):
        candidates = [Path(os.environ["AWTT_PLANNER_LIBRARY"])]
    else:
        names = ("autoware_truck_trailer_planner.dll", "libautoware_truck_trailer_planner.so", "libautoware_truck_trailer_planner.dylib", "awtt_planner.dll", "libawtt_planner.so", "libawtt_planner.dylib")
        root = Path(__file__).resolve().parents[4]
        candidates = [root / "src/cpp_hybrid_astar_v1/cpp_autoware_planner/build/Release" / n for n in names]
        candidates += [root / "src/cpp_hybrid_astar_v1/cpp_autoware_planner/build" / n for n in names]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "cpp_hybrid_astar_v1 was selected but its native library was not found; "
        "build the Release target and pass library_path or set AWTT_PLANNER_LIBRARY"
    )


class NativePlanner:
    def __init__(self, library_path=None):
        path = _library_path(library_path)
        self.path = path
        self.library = c.CDLL(str(path))
        try:
            self.plan_v2 = self.library.awtt_plan_v2
            self.free_v2 = self.library.awtt_free_result_v2
        except AttributeError as exc:
            raise RuntimeError(
                f"native library {path} lacks required awtt_plan_v2 ABI; rebuild this checkout"
            ) from exc
        self.plan_v2.argtypes = [c.POINTER(AwttPlanRequestV2), c.POINTER(AwttPlanResultV2)]
        self.plan_v2.restype = c.c_int
        self.free_v2.argtypes = [c.POINTER(AwttPlanResultV2)]

    def plan(self, request, goal, config: CppHybridAStarV1Config, initial_steering: float) -> NativePlan:
        grid, geometry = request.collision_checker.grid, request.geometry
        if not math.isfinite(initial_steering) or abs(initial_steering) > config.maximum_steering_rad + 1e-12:
            raise ValueError("initial steering exceeds configured steering limit")
        if not config.connectors.connector_first:
            raise ValueError("connector_first=False is unsupported by the native V2 ABI")
        if config.costs.path_weight != 1.0:
            raise ValueError("path_weight is fixed at 1.0 by the native V2 ABI")

        data = (c.c_byte * len(grid.data))(*grid.data)
        actions = config.primitives.resolved_steering_angles(config.maximum_steering_rad)
        base = AwttPlanRequest(
            grid.width, grid.height, grid.resolution, grid.origin_x, grid.origin_y, grid.origin_yaw, data,
            request.start.x1, request.start.y1, request.start.psi1, request.start.psi2,
            goal.nominal_state.x1, goal.nominal_state.y1, goal.nominal_state.psi1, goal.nominal_state.psi2,
            geometry.truck_wheelbase, geometry.truck_width, geometry.truck_front_overhang,
            geometry.truck_rear_overhang, geometry.trailer_wheelbase, geometry.trailer_width,
            geometry.trailer_front_overhang, geometry.trailer_rear_overhang, geometry.hitch_offset,
            geometry.collision_margin, config.discretization.xy_resolution_m,
            config.discretization.tractor_yaw_bins, config.discretization.trailer_yaw_bins,
            config.budgets.wall_time_seconds * 1000.0, config.propagation.fixed_edge_length_m,
            (len(actions) - 1) // 2, config.maximum_steering_rad,
            int(config.primitives.enable_reverse), 0, config.maximum_articulation_rad,
            config.collision.body_sample_resolution_m, config.collision.obstacle_threshold,
            1, 1, int(config.connectors.two_stage_reeds_shepp), 1, 0, 0.0,
            config.connectors.shot_distance_m, config.connectors.shot_step_m,
            config.connectors.shot_interval_expansions, goal.position_tolerance, goal.position_tolerance,
            goal.truck_yaw_tolerance,
            getattr(goal, "maximum_abs_trailer_yaw_error", None) or goal.trailer_yaw_tolerance,
            config.costs.heuristic_weight, config.costs.steering_weight, config.costs.reverse_weight,
            0, 0.0, config.costs.steering_change_weight, config.costs.direction_switch_penalty,
            config.costs.articulation_weight,
        )
        p = config.propagation
        parking_origin_x, parking_origin_y = trailer_rear_axle_position(goal.nominal_state, geometry)
        envelope = goal.envelope
        trailer_yaw_tolerance = getattr(goal, "maximum_abs_trailer_yaw_error", None)
        native_request = AwttPlanRequestV2(
            c.sizeof(AwttPlanRequestV2), API_VERSION, base, initial_steering,
            -1 if request.start.reverse else 1, goal.requested_arrival_direction,
            config.budgets.maximum_expansions, p.resolution_m, int(p.adaptive),
            p.far_edge_length_m, p.middle_edge_length_m, p.near_edge_length_m,
            p.far_distance_m, p.near_distance_m, p.clearance_shorten_threshold_m,
            p.articulation_shorten_threshold_rad, int(config.discretization.direction_aware_dominance),
            int(config.connectors.reeds_shepp_cache), int(config.connectors.rs_prefilter_enabled),
            config.connectors.shot_step_m, int(config.collision.cascade_enabled),
            int(config.final_replay_required), 0,
            1, parking_origin_x, parking_origin_y, goal.parking_yaw,
            envelope.minimum_longitudinal, envelope.maximum_longitudinal,
            envelope.minimum_lateral, envelope.maximum_lateral,
            int(goal.parking_orientation_policy == PARKING_ORIENTATION_POLICY_NOMINAL),
            goal.maximum_abs_articulation, int(trailer_yaw_tolerance is not None),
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
        )
        result = AwttPlanResultV2(c.sizeof(AwttPlanResultV2), API_VERSION)
        status = self.plan_v2(c.byref(native_request), c.byref(result))
        try:
            if result.struct_size != c.sizeof(AwttPlanResultV2):
                raise RuntimeError(
                    "native ABI struct-size mismatch: "
                    f"{result.struct_size} != {c.sizeof(AwttPlanResultV2)}; "
                    "rebuild the native Release library"
                )
            if result.api_version != API_VERSION:
                raise RuntimeError(f"native ABI version mismatch: {result.api_version}")
            if result.consumed_request_struct_size != c.sizeof(AwttPlanRequestV2):
                raise RuntimeError(
                    "native ABI request-size mismatch: "
                    f"{result.consumed_request_struct_size} != {c.sizeof(AwttPlanRequestV2)}; "
                    "rebuild the native Release library"
                )
            message = result.base.message.decode("utf-8", "replace") if result.base.message else ""
            if status != 0:
                raise RuntimeError(f"awtt_plan_v2 returned {status}: {message}")
            states = tuple(tuple(result.base.states[5*i+j] for j in range(4)) + (bool(result.base.states[5*i+4]),) for i in range(result.base.state_count))
            controls = tuple((result.controls[2*i], result.controls[2*i+1]) for i in range(result.control_count))
            label = result.retained_branch_label.decode("utf-8", "replace") if result.retained_branch_label else ""
            return NativePlan(bool(result.base.success), message, states, controls, result.base.elapsed_sec, {name: int(getattr(result, name)) for name in _COUNTERS}, bool(result.final_replay_valid), bool(result.steering_rate_evaluated), bool(result.minimum_switch_distance_evaluated), label)
        finally:
            self.free_v2(c.byref(result))


__all__ = ["API_VERSION", "AwttPlanRequestV2", "AwttPlanResultV2", "NativePlan", "NativePlanner"]
