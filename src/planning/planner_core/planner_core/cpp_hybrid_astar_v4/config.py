"""Configuration for the goal-side entry-pose gated C++ Hybrid A* V4."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from planner_core.cpp_hybrid_astar_v2.config import (
    CppHybridAStarV2Config,
    LocalConnectorConfig,
)


# Cheapest first. r_s_3 (a single reverse leg of three steering sections,
# i.e. a reverse S-curve) is V4-only; the other ids are the V2 variants.
VARIANT_PRIORITY = ("r_straight_1", "r_s_3", "fr_3x3", "rfr_2x2x3", "frfr_2x2x2x3")
V2_VARIANT_IDS = ("r_straight_1", "fr_3x3", "rfr_2x2x3", "frfr_2x2x2x3")


def _positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class ExitLibraryConfig:
    """Forward goal-out legs driven from the parked pose before search.

    Lengths are multiples of the trailer wheelbase so both vehicle profiles
    receive a comparable library. A reversed goal-out leg is exactly the final
    reverse leg of a manoeuvre, so every valid exit is a geometric entry pose.
    """

    single_lengths_wheelbases: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    single_steering_deg: tuple[float, ...] = (0.0, 7.5, -7.5, 15.0, -15.0, 30.0, -30.0)
    straight_lengths_wheelbases: tuple[float, ...] = (0.4, 0.8, 1.2)
    turn_lengths_wheelbases: tuple[float, ...] = (0.4, 0.8)
    turn_steering_deg: tuple[float, ...] = (15.0, -15.0, 30.0, -30.0)
    final_lengths_wheelbases: tuple[float, ...] = (0.3, 0.7)
    # Final steering as a fraction of the turn steering (0 straightens out,
    # -1.0 is a full counter-turn).
    final_steering_fractions: tuple[float, ...] = (0.0, 0.5, -0.5, -1.0)
    # S-exits, both sides: turn out of the bay, run straight at that angle,
    # counter-turn back along the aisle. This is the shape of the reverse
    # S-curve kernels certified by the parallel escape experiment (run_03),
    # whose angled middle run carries the rig 4-9 m sideways into the aisle.
    s_turn_lengths_wheelbases: tuple[float, ...] = (0.25, 0.5)
    s_turn_steering_deg: tuple[float, ...] = (20.0, 30.0)
    s_straight_lengths_wheelbases: tuple[float, ...] = (0.5, 1.0, 1.75)
    s_counter_lengths_wheelbases: tuple[float, ...] = (0.25, 0.5)
    s_counter_steering_deg: tuple[float, ...] = (20.0, 30.0)
    # Turn-out exits, both sides: straight out of the bay, turn by a heading
    # change (the truck's arc length follows from its own wheelbase and the
    # steering), then straight so the trailer lines up. Reversed, this is the
    # "drive past the bay, then reverse in" leg for bays facing an aisle.
    out_straight_lengths_wheelbases: tuple[float, ...] = (0.4, 0.8, 1.2)
    out_turn_heading_deg: tuple[float, ...] = (45.0, 70.0, 90.0)
    out_turn_steering_deg: tuple[float, ...] = (20.0, 30.0)
    # Up to two trailer wheelbases, so a long trailer can end the exit
    # aligned in the aisle past the bay (a shorter straight leaves it still
    # swung by 20-30 deg, a pose the search never reaches).
    out_final_lengths_wheelbases: tuple[float, ...] = (0.5, 1.0, 2.0)
    check_step_m: float = 0.5
    maximum_end_articulation_rad: float = math.radians(35.0)

    def __post_init__(self) -> None:
        for name in (
            "single_lengths_wheelbases", "single_steering_deg",
            "straight_lengths_wheelbases", "turn_lengths_wheelbases",
            "turn_steering_deg", "final_lengths_wheelbases",
            "final_steering_fractions",
        ):
            if not getattr(self, name):
                raise ValueError(f"{name} must not be empty")
        for name in (
            "single_lengths_wheelbases", "straight_lengths_wheelbases",
            "turn_lengths_wheelbases", "final_lengths_wheelbases",
            "s_turn_lengths_wheelbases", "s_counter_lengths_wheelbases",
            "s_straight_lengths_wheelbases", "out_straight_lengths_wheelbases",
            "out_turn_heading_deg", "out_turn_steering_deg", "out_final_lengths_wheelbases",
        ):
            for value in getattr(self, name):
                _positive(name, value)
        _positive("check_step_m", self.check_step_m)
        _positive("maximum_end_articulation_rad", self.maximum_end_articulation_rad)


DISTANCE_UNITS = ("m", "trailer_wheelbase")


@dataclass(frozen=True)
class VariantGateConfig:
    """Pose window, expressed in the exit (cusp) pose frame, for one variant.

    ``along`` is the candidate truck-axle offset along the exit truck heading,
    so negative values mean the candidate is behind the exit pose. Lateral
    limits grow with longitudinal distance by ``lateral_per_along``. Distance
    fields are in ``distance_unit``: metres, or multiples of the trailer
    wheelbase so one window suits both vehicle profiles. ``articulation_rad``
    bounds the candidate/exit articulation difference for a variant without a
    prefix (the candidate must sit on the exit) and the candidate's absolute
    articulation otherwise.
    """

    minimum_along: float
    maximum_along: float
    lateral: float
    lateral_per_along: float
    truck_yaw_rad: float
    articulation_rad: float
    maximum_distance: float
    distance_unit: str = "m"

    def __post_init__(self) -> None:
        if self.distance_unit not in DISTANCE_UNITS:
            raise ValueError(f"distance_unit must be one of {DISTANCE_UNITS}")
        if self.minimum_along > self.maximum_along:
            raise ValueError("minimum_along must not exceed maximum_along")
        for name in (
            "lateral", "truck_yaw_rad", "articulation_rad", "maximum_distance",
        ):
            _positive(name, getattr(self, name))
        if not math.isfinite(self.lateral_per_along) or self.lateral_per_along < 0.0:
            raise ValueError("lateral_per_along must be finite and nonnegative")

    def scale(self, trailer_wheelbase: float) -> float:
        return trailer_wheelbase if self.distance_unit == "trailer_wheelbase" else 1.0


def _default_gates() -> dict[str, VariantGateConfig]:
    return {
        # Candidate must already sit on a single-arc exit pose.
        "r_straight_1": VariantGateConfig(
            -1.5, 1.5, 0.5, 0.0, math.radians(5.0), math.radians(5.0), 2.0,
        ),
        # Reverse S-curve: no prefix, but six parameters, so the solver can
        # absorb a larger candidate/exit offset than a single arc.
        "r_s_3": VariantGateConfig(
            -6.0, 6.0, 2.5, 0.0, math.radians(15.0), math.radians(20.0), 7.0,
        ),
        # Candidate drives forward onto the cusp: behind it, on its line.
        "fr_3x3": VariantGateConfig(
            -2.5, -0.25, 0.2, 0.35, math.radians(45.0), math.radians(30.0), 2.5,
            "trailer_wheelbase",
        ),
        # Multi-leg repairs are only for states already close to the exit.
        "rfr_2x2x3": VariantGateConfig(
            -1.0, 1.0, 0.75, 0.0, math.radians(75.0), math.radians(40.0), 1.0,
            "trailer_wheelbase",
        ),
        "frfr_2x2x2x3": VariantGateConfig(
            -1.25, 1.25, 1.0, 0.0, math.radians(100.0), math.radians(45.0), 1.25,
            "trailer_wheelbase",
        ),
    }


@dataclass(frozen=True)
class EntryGateConfig:
    exits: ExitLibraryConfig = field(default_factory=ExitLibraryConfig)
    gates: dict[str, VariantGateConfig] = field(default_factory=_default_gates)
    variant_priority: tuple[str, ...] = VARIANT_PRIORITY
    # Solver-only budget; cheap gate rejections are not charged to it.
    solver_cumulative_seconds: float = 5.0
    seeds_per_attempt: int = 3
    maximum_attempts_per_exit: int = 2
    # Budget spreading: at most one attempt per variant per search region, and
    # a per-variant cap so one loose window cannot consume the whole budget.
    region_cell_m: float = 3.0
    region_yaw_rad: float = math.radians(15.0)
    maximum_attempts_per_variant: int = 4
    # Multi-leg manoeuvres (FR, RFR, FRFR) may use at most this share of the
    # solver budget, so failing multi-leg solves early in the search cannot
    # starve a direct reverse found later (drive past, then reverse in).
    multi_leg_budget_fraction: float = 0.6
    # Goal-side escapes (native search out of the bay to staging poses) and
    # tail-latch connectors onto their final forward legs.
    escape_enabled: bool = False
    escape_targets: int = 4
    escape_seconds: float = 4.0
    escape_total_seconds: float = 12.0
    # Each staging pose becomes a band along its heading, from
    # escape_band_behind_wheelbases behind it to escape_band_ahead_wheelbases
    # ahead (nominal pose at the far end, pulled back if blocked), with lane
    # guidance along the band. A small box around the pose made every escape a
    # precision-arrival problem that timed out.
    escape_band_behind_wheelbases: float = 1.0
    escape_band_ahead_wheelbases: float = 2.0
    escape_target_longitudinal_m: float = 2.0
    escape_target_lateral_m: float = 2.5
    escape_target_alignment_deg: float = 35.0
    escape_guidance_spacing_m: float = 2.0
    latch_spacing_m: float = 2.0
    latch_minimum_leg_m: float = 4.0
    latch_points_per_escape: int = 8
    latch_maximum_behind_wheelbases: float = 3.0
    latch_minimum_behind_wheelbases: float = 0.4
    latch_lateral_m: float = 1.0
    latch_lateral_per_along: float = 0.3
    latch_yaw_deg: float = 45.0
    latch_articulation_deg: float = 30.0
    latch_seam_tolerance: float = 0.2
    latch_attempts_per_point: int = 2
    latch_points_per_attempt: int = 2
    # Multi-leg variant choice and prefix seeds from the truck's Reeds-Shepp
    # path to each candidate exit (turning radius from rs_steering_deg).
    rs_seeds: bool = True
    rs_steering_deg: float = 25.0
    rs_exits_per_variant: int = 6
    rs_maximum_length_wheelbases: float = 5.0
    # Upper bound on every manoeuvre section length, in trailer wheelbases.
    # The V2 bounds allow map-sized sections, which let the solver return
    # detours (e.g. a 35 m forward run and a 65 m reverse back to the bay);
    # manoeuvres should be local, the search does the travelling.
    maximum_section_wheelbases: float = 2.0
    # The residual integrates the exact validation-step steering schedule with
    # coarse averaged-curvature RK4 steps; seeds whose scaled seam residual
    # exceeds seam_tolerance are abandoned before reconstruction.
    residual_integration_step_m: float = 0.25
    seam_tolerance: float = 0.5
    prescreen_seeds: bool = True
    # A replay that misses the parking goal is a failed seed, not a solution.
    require_terminal_goal: bool = True
    # Native search guidance towards goal-side entry poses: exit poses (direct
    # reverse, multi-leg cusps) and collision-free pre-cusp poses this many
    # trailer wheelbases behind each 3-section cusp on its line (FR approach).
    # Soft native search costs (V3 fields; off for V1-V3): extra cost per metre
    # through unoccupied parking spots other than the target (the search
    # should use them only for the final manoeuvre, which the connectors
    # solve without this cost), and a clearance gap cost that keeps the body
    # away from obstacles when there is room. The guidance field is weighted
    # by the same cell costs, so it routes along open aisle space.
    # 5 m per metre: crossing a block of bays costs more than driving round
    # it along the aisles (2 m/m still let a 30 m cut through bays beat a
    # 78 m aisle detour).
    empty_spot_cost_per_metre: float = 5.0
    clearance_gap_m: float = 0.75
    clearance_gap_weight: float = 1.5
    # Accept either facing and either final gear in the target bay (for
    # parallel bays, where neither matters). The mission goal is wrapped in a
    # V4-only goal; exits are also driven out of the mirrored parked pose.
    flexible_goal: bool = False
    guidance_enabled: bool = True
    # Guidance route field: forward-driving cost-to-go over (cell, heading)
    # with arcs of this radius (trailer wheelbases; never below the truck's
    # own minimum radius) on a guidance_cell_m grid. It routes the rig so it
    # arrives at a guidance pose with that pose's heading, e.g. past a bay and
    # then back into it. 0 selects the per-heading grid fields, which only
    # penalise heading mismatch.
    guidance_turn_radius_wheelbases: float = 1.3
    guidance_cell_m: float = 1.0
    guidance_yaw_weight_m: float = 5.0
    # Weighted-A* inflation of the guidance heuristic (1.0 = plain A*).
    guidance_heuristic_weight: float = 2.5
    guidance_pre_cusp_wheelbases: tuple[float, ...] = (0.5, 1.0)
    # Exit/cusp endpoints guide the search only when nearly aligned (a rig
    # driving forward arrives with little articulation); swung cusps are
    # still guided to through their pre-cusp poses.
    guidance_maximum_entry_articulation_rad: float = math.radians(20.0)
    # The route field takes any number of poses at no extra cost; keep the
    # long, aligned exits of long trailers (sorted last by cost).
    guidance_max_poses: int = 400
    # Guide only towards poses a rig can reach driving forward from open
    # space: the rig shifted back by these many trailer wheelbases must be
    # collision-free and outside the goal envelope and empty spots.
    guidance_require_open_approach: bool = True
    guidance_approach_wheelbases: tuple[float, ...] = (0.5, 1.0)
    guidance_dedup_cell_m: float = 1.0
    guidance_dedup_yaw_rad: float = math.radians(10.0)
    # Scales for ranking exits by candidate/exit pose mismatch.
    rank_position_scale_m: float = 5.0
    rank_yaw_scale_rad: float = math.radians(15.0)

    def __post_init__(self) -> None:
        if not self.variant_priority:
            raise ValueError("variant_priority must not be empty")
        unknown = set(self.variant_priority) - set(VARIANT_PRIORITY)
        if unknown:
            raise ValueError(f"unknown variant ids: {sorted(unknown)}")
        missing = set(self.variant_priority) - set(self.gates)
        if missing:
            raise ValueError(f"missing gate windows for: {sorted(missing)}")
        for name in (
            "solver_cumulative_seconds", "region_cell_m", "region_yaw_rad",
            "maximum_section_wheelbases", "rs_steering_deg", "escape_seconds",
            "escape_band_behind_wheelbases", "escape_band_ahead_wheelbases",
            "escape_guidance_spacing_m",
            "escape_total_seconds", "escape_target_longitudinal_m", "escape_target_lateral_m",
            "escape_target_alignment_deg", "latch_spacing_m", "latch_minimum_leg_m",
            "latch_maximum_behind_wheelbases", "latch_minimum_behind_wheelbases",
            "latch_lateral_m", "latch_yaw_deg", "latch_articulation_deg", "latch_seam_tolerance",
            "rs_maximum_length_wheelbases",
            "residual_integration_step_m", "seam_tolerance",
            "rank_position_scale_m", "rank_yaw_scale_rad",
            "guidance_yaw_weight_m", "guidance_heuristic_weight",
            "guidance_maximum_entry_articulation_rad", "multi_leg_budget_fraction",
            "clearance_gap_m", "guidance_cell_m",
            "guidance_dedup_cell_m",
            "guidance_dedup_yaw_rad",
        ):
            _positive(name, getattr(self, name))
        if self.multi_leg_budget_fraction > 1.0:
            raise ValueError("multi_leg_budget_fraction must not exceed 1")
        for value in self.guidance_pre_cusp_wheelbases:
            _positive("guidance_pre_cusp_wheelbases", value)
        for name in (
            "empty_spot_cost_per_metre", "clearance_gap_weight", "guidance_turn_radius_wheelbases",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in (
            "seeds_per_attempt", "maximum_attempts_per_exit",
            "maximum_attempts_per_variant", "guidance_max_poses", "rs_exits_per_variant",
            "escape_targets", "latch_points_per_escape", "latch_attempts_per_point",
            "latch_points_per_attempt",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for value in self.guidance_approach_wheelbases:
            _positive("guidance_approach_wheelbases", value)
        for name in (
            "prescreen_seeds", "require_terminal_goal", "guidance_enabled",
            "flexible_goal", "guidance_require_open_approach", "rs_seeds", "escape_enabled",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")


def v4_native_callback_config(
    *,
    callback_seconds: float = 8.0,
    per_attempt_seconds: float = 2.2,
    reserved_search_seconds: float = 6.0,
) -> LocalConnectorConfig:
    """Native V3 callback settings that defer every decision to the V4 gate.

    Candidates are offered every few expansions wherever the goal is grid
    reachable; the native attempt cap is effectively removed because cheap gate
    rejections also count as native attempts. ``callback_seconds`` bounds all
    callback time, including gate evaluation, not just solver time.
    """

    return LocalConnectorConfig(
        enabled=True,
        direct_goal_dijkstra_distance_m=1000.0,
        min_processed_expansion_interval=10,
        max_attempts=1_000_000,
        per_attempt_seconds=per_attempt_seconds,
        cumulative_seconds=callback_seconds,
        reserved_search_seconds=reserved_search_seconds,
        round_robin_variant_ids=V2_VARIANT_IDS,
    )


@dataclass(frozen=True)
class CppHybridAStarV4Config(CppHybridAStarV2Config):
    """V3 native search plus goal-side entry-pose connector gating."""

    local_connectors: LocalConnectorConfig = field(
        default_factory=lambda: v4_native_callback_config()
    )
    entry_gate: EntryGateConfig = field(default_factory=EntryGateConfig)
    # Authoritative replay holds each applied control's steering, matching the
    # native search's propagation, so a native-accepted path is replayed as
    # searched (still checked at validation_step_m). The ramped replay drifted
    # ~0.1 m from native on long paths, rejecting valid native paths.
    applied_controls_hold: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.local_connectors.enabled:
            raise ValueError("cpp_hybrid_astar_v4 requires local connectors")
        if (
            self.entry_gate.solver_cumulative_seconds
            > self.local_connectors.cumulative_seconds
        ):
            raise ValueError(
                "entry_gate.solver_cumulative_seconds must fit within the native "
                "local_connectors.cumulative_seconds callback budget"
            )


__all__ = [
    "CppHybridAStarV4Config", "EntryGateConfig", "ExitLibraryConfig",
    "V2_VARIANT_IDS", "VARIANT_PRIORITY", "VariantGateConfig",
    "v4_native_callback_config",
]
