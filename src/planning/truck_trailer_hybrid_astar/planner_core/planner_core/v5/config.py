"""One explicit configuration for every V5 mission stage.

Physical limits come from one ``V4ReplayParameters`` instance (``replay``);
the lane search, fallback search, direct connector, refinement and final
replay all read the same steering, steering-rate and articulation values.
Numerical defaults reuse existing repository values where they exist:

- steering 30 deg, 0.35 rad/m, 20 deg/s stationary rate: ``V4ReplayParameters``
- articulation 68.75 deg: repository default hard limit
- adaptive 2/1/0.5 m primitives: ``ArticulatedStateSpaceParameters``
- 1.0 m/s reference speed: ``truck_trailer_planner/config/planner.yaml``
- 0.5 m/s^2 acceleration: ``cpp_hybrid_astar_v2.config.TimingConfig``
- exit templates: ``cpp_hybrid_astar_v4.config.ExitLibraryConfig`` ranges
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from planner_core.articulated_state_space import ArticulatedStateSpaceParameters
from planner_core.v4.planner import V4ReplayParameters

FAMILY_GEARS = {"F": 1, "R": -1}


def _positive(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


def _nonnegative(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _count(name: str, value: int, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class V5StageToggles:
    """Which mission stages run, and the combined planning budget."""

    enable_lane_stage: bool = True
    enable_direct_connector: bool = True
    enable_hybrid_astar_fallback: bool = True
    enable_steering_refinement: bool = True
    enable_time_parameterization: bool = True
    # V4 policy for map-labelled parallel bays: either facing and arrival gear.
    flexible_parallel_parking: bool = True
    # Parallel bays use V4's proven continuous Hybrid A* + expanded-state
    # connector policy.  The ordinary V5 lane/direct split is intentionally
    # bypassed because it can only invoke the connector at one tight handoff.
    enable_v4_parallel_policy: bool = True
    parallel_maximum_expansions: int = 200_000
    # "coupled_then_staged" (default since 2026-10-05) stops the coupled V4
    # policy after ``parallel_coupled_seconds`` (its budget split unchanged)
    # and, if it has not succeeded, plans the parallel bay like any other bay
    # with the remaining budget: forward lane to the approach region, then a
    # direct connector, using the approach's parallel S-exit templates.  From
    # distant starts the coupled search alone times out with the long trailer.
    # "coupled" reproduces the earlier behaviour.
    parallel_policy: str = "coupled_then_staged"
    parallel_coupled_seconds: float = 40.0
    # When the lane stage cannot reach the approach region, the parking
    # stages may plan from the original start ("plan_from_start") or the
    # mission fails ("fail"). The choice is recorded in diagnostics.
    lane_failure_policy: str = "plan_from_start"
    # Start recovery (``v5/recovery.py``) when the forward lane cannot get
    # going from the start: "aisles" (both gears, every space blocked),
    # "aisles_then_empty_spaces" (default since 2026-10-05: empty spaces only
    # if the aisle-only search fails; occupied spaces always blocked) or
    # "off" (the earlier behaviour).
    start_recovery: str = "aisles_then_empty_spaces"
    start_recovery_seconds: float = 10.0
    start_recovery_maximum_expansions: int = 4000
    total_seconds: float = 90.0
    # Parking stages (direct connector, Hybrid A*) may enter parking spaces
    # only within this many rig lengths of the target space, where the final
    # manoeuvre swings; farther spaces are blocked as in transit, so a
    # parking manoeuvre cannot cross unrelated bay rows. None disables it.
    final_manoeuvre_radius_rig_lengths: float | None = 1.5

    def __post_init__(self) -> None:
        if self.lane_failure_policy not in {"plan_from_start", "fail"}:
            raise ValueError("lane_failure_policy must be 'plan_from_start' or 'fail'")
        if self.parallel_policy not in {"coupled", "coupled_then_staged"}:
            raise ValueError("parallel_policy must be 'coupled' or 'coupled_then_staged'")
        if self.start_recovery not in {"off", "aisles", "aisles_then_empty_spaces"}:
            raise ValueError("start_recovery must be 'off', 'aisles' or 'aisles_then_empty_spaces'")
        _positive("start_recovery_seconds", self.start_recovery_seconds)
        _count("start_recovery_maximum_expansions", self.start_recovery_maximum_expansions)
        _positive("total_seconds", self.total_seconds)
        _positive("parallel_coupled_seconds", self.parallel_coupled_seconds)
        _count("parallel_maximum_expansions", self.parallel_maximum_expansions)
        if self.final_manoeuvre_radius_rig_lengths is not None:
            _nonnegative("final_manoeuvre_radius_rig_lengths", self.final_manoeuvre_radius_rig_lengths)


@dataclass(frozen=True)
class V5ApproachConfig:
    """Target-bay approach region built from goal-out exits.

    Every exit is a forward (for reverse arrival) leg driven out of the
    parked pose with the authoritative model. Reversed, it is a valid final
    leg into the bay, so its endpoint is a setup state from which the rig
    can enter the bay. Lengths are multiples of the trailer wheelbase.
    """

    straight_lengths_wheelbases: tuple[float, ...] = (0.75, 1.25, 1.75, 2.5)
    out_straight_lengths_wheelbases: tuple[float, ...] = (0.4, 0.8, 1.2)
    out_turn_heading_deg: tuple[float, ...] = (45.0, 70.0, 90.0)
    out_turn_steering_deg: tuple[float, ...] = (20.0, 30.0)
    out_final_lengths_wheelbases: tuple[float, ...] = (0.5, 1.0, 2.0)
    s_turn_lengths_wheelbases: tuple[float, ...] = (0.25, 0.5)
    s_turn_steering_deg: tuple[float, ...] = (20.0, 30.0)
    s_straight_lengths_wheelbases: tuple[float, ...] = (0.5, 1.0, 1.75)
    s_counter_lengths_wheelbases: tuple[float, ...] = (0.25, 0.5)
    s_counter_steering_deg: tuple[float, ...] = (20.0, 30.0)
    # S-exit counter-turns used only by the staged parallel attempt
    # (``stages.parallel_policy``).  Longer, gentler counter-turns let a long
    # trailer's exit end aligned with the aisle, so "drive past along the
    # aisle, then reverse in" is represented by an approach setup.
    parallel_s_counter_lengths_wheelbases: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5)
    parallel_s_counter_steering_deg: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0)
    rollout_step_m: float = 0.1
    maximum_setup_articulation_rad: float = math.radians(20.0)
    # The rig backed off along its heading by these distances must also be
    # transit-valid, so a forward-driving rig can actually arrive there.
    open_approach_wheelbases: tuple[float, ...] = (0.5, 1.0)
    maximum_setup_poses: int = 48
    # Setups are ranked by end articulation in these buckets, then length.
    setup_articulation_bucket_rad: float = math.radians(10.0)
    setup_deduplication_position_m: float = 1.0
    setup_deduplication_yaw_rad: float = math.radians(10.0)
    # Membership: trailer rear-axle pose in the setup's trailer frame, plus an
    # absolute articulation bound (the trailer pose is what the reverse-in
    # manoeuvre needs; the direct connector absorbs the articulation offset).
    # ``backoff_wheelbases`` extends the box backwards along the setup's
    # validated straight approach, so the handoff may also lie before the
    # setup and the FR family drives past (the imported cross-side staging
    # hands off in the aisle before the bay in the same way).
    backoff_wheelbases: float = 1.0
    longitudinal_tolerance_m: float = 3.0
    lateral_tolerance_m: float = 1.5
    trailer_yaw_tolerance_rad: float = math.radians(10.0)
    maximum_articulation_rad: float = math.radians(20.0)

    def __post_init__(self) -> None:
        for name in (
            "rollout_step_m", "maximum_setup_articulation_rad", "setup_deduplication_position_m",
            "setup_articulation_bucket_rad",
            "setup_deduplication_yaw_rad", "longitudinal_tolerance_m", "lateral_tolerance_m",
            "trailer_yaw_tolerance_rad", "maximum_articulation_rad",
        ):
            _positive(name, getattr(self, name))
        _count("maximum_setup_poses", self.maximum_setup_poses)
        _nonnegative("backoff_wheelbases", self.backoff_wheelbases)
        if self.backoff_wheelbases > max(self.open_approach_wheelbases, default=0.0):
            raise ValueError("backoff_wheelbases may not exceed the validated open-approach distance")


def _default_lane_steering_targets() -> tuple[float, ...]:
    return tuple(math.radians(value) for value in (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0))


@dataclass(frozen=True)
class V5LaneConfig:
    """Forward circulation driving from the start to the approach region."""

    forward_only: bool = True
    # Hard transit restriction: every parking space except the one holding
    # the start is blocked for the lane search (target included, since the
    # approach region lies outside it).
    restrict_to_circulation: bool = True
    block_target_bay: bool = True
    primitive_lengths: tuple[float, float, float] = (2.0, 1.0, 0.5)
    # Route distance-to-go thresholds for the far/middle/near primitive.
    primitive_distance_thresholds: tuple[float, float] = (20.0, 10.0)
    clearance_threshold_m: float = 3.0
    articulation_threshold_rad: float = math.radians(30.0)
    turn_steering_threshold_rad: float = math.radians(15.0)
    steering_targets: tuple[float, ...] = field(default_factory=_default_lane_steering_targets)
    propagation_resolution: float = 0.1
    # Closed-set yaw bins no coarser than the approach yaw tolerance, so
    # dominance cannot prune the in-tolerance state of a bin.
    yaw_bin_width_rad: float = math.radians(7.5)
    heuristic_weight: float = 2.5
    # Edge cost per radian of steering change (shared-search default 0.2).
    steering_change_weight: float = 0.2
    time_limit_seconds: float = 30.0
    maximum_expansions: int = 20_000
    # Heading-aware forward route field for the trailer rear axle (the
    # canonical point and the approach-region reference): cost-to-go
    # heuristic and displayed lane route. The truck turning radius is
    # ``route_turn_radius_wheelbases`` trailer wheelbases; the lattice uses
    # the corresponding steady-state trailer-axle radius.
    route_cell_m: float = 1.0
    route_heading_bins: int = 32
    route_turn_radius_wheelbases: float = 1.3
    route_straight_cells: int = 3
    route_clearance_m: float = 0.5
    # Arcs cost this factor times their length (prefer straight aisle runs).
    route_turn_cost_factor: float = 1.25
    # Route cost added at each setup per radian of its end articulation, in
    # trailer wheelbases: swung setups are harder for a forward rig to hit.
    route_setup_articulation_cost_wheelbases: float = 3.0
    # Near the approach region the heuristic adds the trailer-frame pose
    # error to the nearest setup (metres; yaw terms scaled by the wheelbase).
    alignment_weight: float = 1.0
    alignment_range_m: float = 25.0
    alignment_heading_window_rad: float = math.radians(45.0)

    def __post_init__(self) -> None:
        if len(self.primitive_lengths) != 3 or not all(value > 0 for value in self.primitive_lengths):
            raise ValueError("primitive_lengths must hold three positive lengths")
        if not self.primitive_lengths[0] >= self.primitive_lengths[1] >= self.primitive_lengths[2]:
            raise ValueError("primitive_lengths must be ordered far >= middle >= near")
        if len(self.primitive_distance_thresholds) != 2 or not (
            self.primitive_distance_thresholds[0] > self.primitive_distance_thresholds[1] > 0.0
        ):
            raise ValueError("primitive_distance_thresholds must be ordered far > near > 0")
        for name in (
            "clearance_threshold_m", "articulation_threshold_rad", "turn_steering_threshold_rad",
            "propagation_resolution", "yaw_bin_width_rad", "heuristic_weight", "time_limit_seconds", "route_cell_m",
            "route_turn_radius_wheelbases",
        ):
            _positive(name, getattr(self, name))
        _nonnegative("route_clearance_m", self.route_clearance_m)
        _nonnegative("route_setup_articulation_cost_wheelbases", self.route_setup_articulation_cost_wheelbases)
        if not math.isfinite(self.route_turn_cost_factor) or self.route_turn_cost_factor < 1.0:
            raise ValueError("route_turn_cost_factor must be finite and >= 1")
        _nonnegative("alignment_weight", self.alignment_weight)
        _positive("alignment_range_m", self.alignment_range_m)
        _positive("alignment_heading_window_rad", self.alignment_heading_window_rad)
        _nonnegative("steering_change_weight", self.steering_change_weight)
        _count("maximum_expansions", self.maximum_expansions)
        _count("route_heading_bins", self.route_heading_bins, 4)
        _count("route_straight_cells", self.route_straight_cells)
        if not self.steering_targets:
            raise ValueError("lane steering_targets must not be empty")


@dataclass(frozen=True)
class V5DirectConnectorConfig:
    """Direct goal-out shooting under one shared budget.

    Production defaults use only R and FR.  Longer alternating families remain
    available when explicitly configured for research, but are not selected
    automatically because they can turn a reachable setup into redundant
    shuffling.
    """

    families: tuple[str, ...] = ("R", "FR")
    # Searched afterwards, with a fresh evaluation budget, only if ``families``
    # found no valid manoeuvre (e.g. ("RFR", "FRF")). The last
    # ``longer_families_seconds`` of the time budget are kept for them.
    longer_families: tuple[str, ...] = ()
    longer_families_seconds: float = 0.0
    sections_per_phase: int = 3
    # "stop" (default): the imported model, constant steering per section
    # with a stop and steer-in-place at every section change. "ramp":
    # rate-limited steering within a phase, stops only at gear changes (fewer
    # stops, but fewer direct solutions on the yard missions; docs/V5.md).
    section_steering: str = "stop"
    time_budget_seconds: float = 20.0
    maximum_total_evaluations: int = 8000
    maximum_evaluations_per_solve: int = 160
    deterministic_seed_count: int = 30
    gaussian_sample_count: int = 12
    gaussian_length_sigma_fraction: float = 0.2
    gaussian_length_sigma_minimum_m: float = 0.5
    gaussian_steering_sigma_rad: float = math.radians(4.0)
    random_candidate_count: int = 8
    random_seed: int = 0
    use_seed_cache: bool = True
    # Steering angles [deg] of the Reeds-Shepp prefixes in the exit seeds
    # (each clipped to the steering limit; seeds of the angles take turns).
    exit_rs_steering_deg: tuple[float, ...] = (25.0,)
    # Imported bounds: at least 1/3 m per section (1 m per gear phase).
    minimum_section_length_m: float = 1.0 / 3.0
    maximum_section_length_wheelbases: float = 3.0
    first_section_maximum_length_m: float = 60.0
    residual_step_m: float = 0.5
    reconstruction_step_m: float = 0.1
    # Exact-integration polish (reconstruction partition) after the seam closes.
    polish_maximum_evaluations: int = 12
    samples_per_section: int = 4
    position_residual_weight: float = 10.0
    yaw_residual_weight: float = 100.0
    clearance_residual_weight: float = 5.0
    # Imported weak total-distance preference: w * sqrt(sum of lengths).
    length_residual_weight: float = 0.1
    desired_clearance_m: float = 0.35
    articulation_residual_weight: float = 50.0
    articulation_soft_margin_rad: float = math.radians(2.0)
    seam_position_tolerance_m: float = 0.5
    seam_yaw_tolerance_rad: float = math.radians(5.0)
    # With families ordered by simplicity (R, then FR), accept the first valid
    # candidate instead of spending another long nonlinear solve on variants
    # with the same gear count.
    max_valid_candidates: int = 1
    # After the first valid candidate, spend at most this long on better ones.
    quality_search_seconds: float = 2.0
    distance_close_tolerance_m: float = 5.0
    # Optional contract on top of the collision margin; 0 disables it.
    minimum_clearance_m: float = 0.0

    def __post_init__(self) -> None:
        if not self.families:
            raise ValueError("at least one manoeuvre family is required")
        for family in (*self.families, *self.longer_families):
            if not family or any(char not in FAMILY_GEARS for char in family):
                raise ValueError(f"family {family!r} must be a string of F/R gear phases")
            if any(left == right for left, right in zip(family, family[1:])):
                raise ValueError(f"family {family!r} repeats a gear; phases must alternate")
        if any(len(set(names)) != len(names) for names in (self.families, self.longer_families)):
            raise ValueError("families must be unique")
        if self.section_steering not in {"ramp", "stop"}:
            raise ValueError("section_steering must be 'ramp' or 'stop'")
        if not self.exit_rs_steering_deg or not all(0.0 < value < 90.0 for value in self.exit_rs_steering_deg):
            raise ValueError("exit_rs_steering_deg must hold angles in (0, 90) degrees")
        for name in (
            "time_budget_seconds", "gaussian_length_sigma_fraction", "gaussian_length_sigma_minimum_m",
            "gaussian_steering_sigma_rad", "minimum_section_length_m", "maximum_section_length_wheelbases",
            "first_section_maximum_length_m", "residual_step_m", "reconstruction_step_m",
            "position_residual_weight", "yaw_residual_weight", "seam_position_tolerance_m",
            "seam_yaw_tolerance_rad",
        ):
            _positive(name, getattr(self, name))
        for name in (
            "clearance_residual_weight", "length_residual_weight", "desired_clearance_m",
            "articulation_residual_weight", "longer_families_seconds",
            "articulation_soft_margin_rad", "distance_close_tolerance_m", "minimum_clearance_m",
            "quality_search_seconds",
        ):
            _nonnegative(name, getattr(self, name))
        for name in ("sections_per_phase", "maximum_total_evaluations", "maximum_evaluations_per_solve",
                     "samples_per_section", "max_valid_candidates"):
            _count(name, getattr(self, name))
        for name in ("deterministic_seed_count", "gaussian_sample_count", "random_candidate_count", "random_seed",
                     "polish_maximum_evaluations"):
            _count(name, getattr(self, name), 0)


def _default_fallback_search() -> ArticulatedStateSpaceParameters:
    return ArticulatedStateSpaceParameters(
        steering_action_policy="adaptive_coarse_local",
        maximum_articulation=math.radians(68.75),
        propagation_resolution=0.1,
        use_reeds_shepp_analytic_expansion=True,
        time_limit_seconds=40.0,
        maximum_expansions=30_000,
        collect_winning_ancestry_audit=False,
    )


@dataclass(frozen=True)
class V5FallbackConfig:
    """Shared articulated Hybrid A* used when no direct manoeuvre is valid."""

    search: ArticulatedStateSpaceParameters = field(default_factory=_default_fallback_search)
    enable_straightshot: bool = True
    straightshot_maximum_distance_m: float = 40.0
    straightshot_maximum_heading_error_rad: float = math.radians(5.0)
    # Restart once from the replay-valid best retained branch, if the first
    # search ends without a solution and budget remains (V1-style restart).
    restart_enabled: bool = True
    minimum_restart_seconds: float = 2.0

    def __post_init__(self) -> None:
        if not isinstance(self.search, ArticulatedStateSpaceParameters):
            raise TypeError("fallback.search must be ArticulatedStateSpaceParameters")
        _positive("straightshot_maximum_distance_m", self.straightshot_maximum_distance_m)
        _positive("straightshot_maximum_heading_error_rad", self.straightshot_maximum_heading_error_rad)
        _nonnegative("minimum_restart_seconds", self.minimum_restart_seconds)


@dataclass(frozen=True)
class V5RefinementConfig:
    """Continuous-steering refinement; every refinement is replay-validated."""

    remove_stop_and_steer: bool = True
    # Moving-average windows tried in order until one replays (imported
    # continuous-lane cascade: 2, 1, 0.5, 0.25 m).
    smoothing_windows_m: tuple[float, ...] = (2.0, 1.0, 0.5, 0.25)
    smoothing_passes: int = 1
    refine_lane_segment: bool = True
    # Parking segments are refined too: each stop-and-steer is replaced by a
    # moving ramp only if the replay and parking contract still pass, so tight
    # manoeuvres keep their validated stops.
    refine_parking_segments: bool = True

    def __post_init__(self) -> None:
        if not self.smoothing_windows_m or any(
            not math.isfinite(value) or value <= 0.0 for value in self.smoothing_windows_m
        ):
            raise ValueError("smoothing_windows_m must hold finite positive windows")
        _count("smoothing_passes", self.smoothing_passes, 0)


@dataclass(frozen=True)
class V5TimingConfig:
    """Reference speed profile limits (a timing law, not a search dimension)."""

    maximum_forward_speed_mps: float = 1.0
    maximum_reverse_speed_mps: float = 1.0
    maximum_acceleration_mps2: float = 0.5
    maximum_deceleration_mps2: float = 0.5
    maximum_steering_rate_radps: float = math.radians(20.0)
    # ``None`` disables the lateral limit.
    maximum_lateral_acceleration_mps2: float | None = 1.0

    def __post_init__(self) -> None:
        for name in (
            "maximum_forward_speed_mps", "maximum_reverse_speed_mps", "maximum_acceleration_mps2",
            "maximum_deceleration_mps2", "maximum_steering_rate_radps",
        ):
            _positive(name, getattr(self, name))
        if self.maximum_lateral_acceleration_mps2 is not None:
            _positive("maximum_lateral_acceleration_mps2", self.maximum_lateral_acceleration_mps2)


def _default_replay() -> V4ReplayParameters:
    return V4ReplayParameters(dense_replay_resolution=0.1)


@dataclass(frozen=True)
class V5Config:
    """Complete V5 configuration; every stage shares ``replay`` limits."""

    stages: V5StageToggles = field(default_factory=V5StageToggles)
    approach: V5ApproachConfig = field(default_factory=V5ApproachConfig)
    lane: V5LaneConfig = field(default_factory=V5LaneConfig)
    direct: V5DirectConnectorConfig = field(default_factory=V5DirectConnectorConfig)
    fallback: V5FallbackConfig = field(default_factory=V5FallbackConfig)
    refinement: V5RefinementConfig = field(default_factory=V5RefinementConfig)
    timing: V5TimingConfig = field(default_factory=V5TimingConfig)
    replay: V4ReplayParameters = field(default_factory=_default_replay)

    def __post_init__(self) -> None:
        for name, kind in (
            ("stages", V5StageToggles), ("approach", V5ApproachConfig), ("lane", V5LaneConfig),
            ("direct", V5DirectConnectorConfig), ("fallback", V5FallbackConfig),
            ("refinement", V5RefinementConfig), ("timing", V5TimingConfig),
            ("replay", V4ReplayParameters),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"{name} must be {kind.__name__}")
        replay = self.replay
        for name in (
            "maximum_steering", "maximum_steering_change_per_metre", "stationary_steering_rate",
            "maximum_articulation", "minimum_direction_switch_distance", "dense_replay_resolution",
            "replay_tolerance",
        ):
            _positive(f"replay.{name}", getattr(replay, name))
        if replay.maximum_steering >= math.pi / 2 or replay.maximum_articulation >= math.pi:
            raise ValueError("steering/articulation limits are outside the physical angular domain")
        search = self.fallback.search
        for name in (
            "maximum_steering", "maximum_articulation", "maximum_steering_change_per_metre",
            "minimum_direction_switch_distance", "stationary_steering_rate",
        ):
            if not math.isclose(getattr(replay, name), getattr(search, name), rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"replay and fallback.search {name} must match")
        # Every stage emits intervals no longer than the replay resolution,
        # so replay reproduces stage states exactly (one substep per interval).
        for name, value in (
            ("fallback.search.propagation_resolution", search.propagation_resolution),
            ("lane.propagation_resolution", self.lane.propagation_resolution),
            ("direct.reconstruction_step_m", self.direct.reconstruction_step_m),
            ("approach.rollout_step_m", self.approach.rollout_step_m),
        ):
            if value > replay.dense_replay_resolution + 1e-12:
                raise ValueError(f"{name} must not exceed replay.dense_replay_resolution")
        if any(abs(target) > replay.maximum_steering + 1e-12 for target in self.lane.steering_targets):
            raise ValueError("lane steering targets exceed the steering limit")
        if not math.isclose(
            self.timing.maximum_steering_rate_radps, replay.stationary_steering_rate, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("timing steering rate must equal replay.stationary_steering_rate")

    def with_articulation_limit(self, limit: float) -> "V5Config":
        """Return a copy whose replay and fallback use ``limit`` radians."""

        return replace(
            self,
            replay=replace(self.replay, maximum_articulation=limit),
            fallback=replace(self.fallback, search=replace(self.fallback.search, maximum_articulation=limit)),
        )

    def to_dict(self) -> dict:
        from dataclasses import asdict

        return asdict(self)


def config_for_mode(mode: str, base: V5Config | None = None) -> V5Config:
    """Named, explicit stage selections used by runners and benchmarks."""

    base = base or V5Config()
    stages = {
        "full": dict(enable_lane_stage=True, enable_direct_connector=True, enable_hybrid_astar_fallback=True),
        "direct_only": dict(enable_lane_stage=False, enable_direct_connector=True, enable_hybrid_astar_fallback=False),
        "direct_fallback": dict(enable_lane_stage=False, enable_direct_connector=True, enable_hybrid_astar_fallback=True),
        "lane_direct": dict(enable_lane_stage=True, enable_direct_connector=True, enable_hybrid_astar_fallback=False),
        "lane_fallback": dict(enable_lane_stage=True, enable_direct_connector=False, enable_hybrid_astar_fallback=True),
        "fallback_only": dict(enable_lane_stage=False, enable_direct_connector=False, enable_hybrid_astar_fallback=True),
    }
    if mode not in stages:
        raise ValueError(f"unknown V5 mode {mode!r}; expected one of {sorted(stages)}")
    return replace(base, stages=replace(base.stages, **stages[mode]))


V5_MODES = ("full", "direct_only", "direct_fallback", "lane_direct", "lane_fallback", "fallback_only")

__all__ = [
    "FAMILY_GEARS", "V5ApproachConfig", "V5Config", "V5DirectConnectorConfig", "V5FallbackConfig",
    "V5LaneConfig", "V5RefinementConfig", "V5StageToggles", "V5TimingConfig", "V5_MODES", "config_for_mode",
]
