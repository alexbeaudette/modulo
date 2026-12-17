"""Run the vendored V5 yard planner for this robot (ROS-independent).

``planner_core.v5`` (vendored in ``src/planning/truck_trailer_hybrid_astar/planner_core``; local changes are
listed in its VENDORED.md) is the planner. This module only adapts this robot and an AgileX lanelet2 map to
it, and turns the result into the reference the truck-trailer MPC tracks. Two
differences from the research setup V5 was developed for are handled here:

1. **Hitch behind the rear axle.** This robot hitches ``L1c = 0.28 m`` BEHIND
   the truck rear axle (``config/core/vehicle.yaml``, positive
   rearward). planner_core's kinematics and footprints use a signed hitch
   offset (positive forward), so the robot is ``hitch_offset = -L1c``.
   ``PlannerGeometry`` only accepts a forward hitch; ``SignedHitchGeometry``
   keeps every other check and also accepts a rear hitch.

2. **Size.** V5's metre-valued defaults (primitive lengths, approach boxes,
   clearance thresholds, route lattice, ...) are tuned for an 8 m trailer
   wheelbase. Instead of re-tuning them, V5 plans in a uniformly scaled copy
   of the world: every length (map, poses, vehicle, goal margins, grid) is
   divided by ``s = L2 / reference_trailer_wheelbase_m``. Kinematics,
   collision checks and the parking contract are invariant under uniform
   scaling, so the scaled plan maps back exactly by multiplying lengths by
   ``s``. Angles and times are unchanged; speeds and accelerations scale by
   ``s``. ``verify_real_world`` re-checks the returned plan in real units.

Physical limits that are this robot's, not V5's, are set explicitly: the
steering limit (the MPC's ``umax``), speed/acceleration (the MPC's ``V1``
bounds), and body dimensions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from planner_core.common import (
    CollisionConfig,
    GridMap,
    OccupancyGridCollisionChecker,
    PlannerGeometry,
    PlannerState,
    articulated_footprint_rectangles,
    propagate_steering,
    trailer_rear_axle_position,
    wrap_to_pi,
)
from planner_core.v4.mission import DirectedParkingGoalRegion
from planner_core.v5 import AnyGearGoalRegion, CirculationMap, ParkingSpace, SeedCache, V5Config, V5MissionPlanner

from .lanelet2_map import LaneletYardMap, RasterGrid, rasterize

# V5's metre-valued defaults were tuned for this trailer wheelbase (the
# Truck_Trailer_Planner_Controller canonical L2).
V5_REFERENCE_TRAILER_WHEELBASE_M = 8.0

# arrival_direction parameter values: the goal's final gear (0 = either).
ARRIVAL_DIRECTIONS = {"any": 0, "forward": 1, "reverse": -1}


@dataclass(frozen=True)
class SignedHitchGeometry(PlannerGeometry):
    """``PlannerGeometry`` that also accepts a hitch behind the truck rear axle.

    planner_core places the hitch at ``truck_rear_axle + hitch_offset * heading``
    in every kinematic, footprint and replay formula, so a negative offset is
    a rear hitch. Only the constructor check rejects it; everything else is
    validated exactly as ``PlannerGeometry`` does.
    """

    def __post_init__(self) -> None:
        offset = self.hitch_offset
        if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(offset) \
                or offset == 0.0:
            raise ValueError("hitch_offset must be finite and nonzero")
        PlannerGeometry(**{**asdict(self), "hitch_offset": abs(offset)})


@dataclass(frozen=True)
class RobotGeometry:
    """Real robot geometry in the MPC's conventions (metres)."""

    truck_wheelbase: float = 0.65           # L1
    hitch_behind_rear_axle: float = 0.28    # L1c, positive REARWARD (MPC convention)
    trailer_wheelbase: float = 2.82         # L2, hitch -> trailer rear axle
    truck_width: float = 0.74
    truck_front_overhang: float = 0.30      # front axle -> front bumper
    truck_rear_overhang: float = 0.15       # rear axle -> rear bumper
    trailer_width: float = 0.62
    trailer_front_overhang: float = 0.395    # hitch -> trailer front face
    trailer_rear_overhang: float = 0.46     # trailer rear axle -> rear face
    collision_margin: float = 0.10

    def planner_geometry(self, scale: float = 1.0) -> SignedHitchGeometry:
        """planner_core geometry, every length divided by ``scale``."""

        return SignedHitchGeometry(
            truck_wheelbase=self.truck_wheelbase / scale,
            hitch_offset=-self.hitch_behind_rear_axle / scale,
            trailer_wheelbase=self.trailer_wheelbase / scale,
            truck_width=self.truck_width / scale,
            truck_front_overhang=self.truck_front_overhang / scale,
            truck_rear_overhang=self.truck_rear_overhang / scale,
            trailer_width=self.trailer_width / scale,
            trailer_front_overhang=self.trailer_front_overhang / scale,
            trailer_rear_overhang=self.trailer_rear_overhang / scale,
            collision_margin=self.collision_margin / scale,
        )


@dataclass(frozen=True)
class V5RobotSettings:
    """Robot limits and planner settings, in REAL units (m, m/s, rad, s)."""

    maximum_steering_rad: float = math.radians(21.0)        # Dec 2 measured cap with headroom
    maximum_articulation_rad: float = math.radians(80.0)    # trailer physical bound
    maximum_forward_speed_mps: float = 0.3                  # MPC V1 bound is 0.5
    maximum_reverse_speed_mps: float = 0.3
    maximum_acceleration_mps2: float = 0.25                 # MPC V1 rate bound is 0.5
    maximum_deceleration_mps2: float = 0.25
    maximum_lateral_acceleration_mps2: float | None = 0.35
    # Published reference speed floor (except at each segment's final stop).
    minimum_reference_speed_mps: float = 0.1
    grid_resolution_m: float = 0.05
    map_padding_m: float = 1.0
    body_sample_resolution_m: float = 0.05
    arrival_direction: int = 0                              # final gear: 0 either, +1 forward, -1 reverse
    goal_front_margin_m: float = 0.15
    goal_rear_margin_m: float = 0.15
    goal_left_margin_m: float = 0.10
    goal_right_margin_m: float = 0.10
    goal_maximum_trailer_yaw_error_rad: float = math.radians(3.0)
    goal_maximum_articulation_rad: float = math.radians(8.0)
    total_seconds: float = 180.0
    random_seed: int = 0
    # V5 direct-connector section steering: "stop" (V5 default: steer in place
    # between sections) or "ramp" (rate-limited steering while moving).
    direct_section_steering: str = "stop"
    reference_trailer_wheelbase_m: float = V5_REFERENCE_TRAILER_WHEELBASE_M
    occupied_space_ids: tuple[str, ...] = field(default_factory=tuple)
    # V5 search tuning (lab T junction, 2026-10-21; see v5_planner.param.yaml).
    lane_stage: bool = False
    direct_time_budget_s: float = 80.0
    direct_clearance_samples: int = 12
    direct_rollout_step_m: float = 0.35
    direct_seed_steering_deg: tuple[float, ...] = (21.0, 15.0)
    direct_three_gear_s: float = 60.0
    direct_evaluations: int = 20000
    fallback_time_budget_s: float = 150.0
    fallback_expansions: int = 500000

    def __post_init__(self) -> None:
        if not math.isfinite(self.fallback_time_budget_s) or self.fallback_time_budget_s <= 0:
            raise ValueError("fallback_time_budget_s must be finite and positive")
        if type(self.fallback_expansions) is not int or self.fallback_expansions < 1:
            raise ValueError("fallback_expansions must be a positive integer")
        if self.arrival_direction not in (-1, 0, 1):
            raise ValueError("arrival_direction must be 0 (any), +1 (forward) or -1 (reverse)")
        if not 0.0 < self.maximum_steering_rad < math.pi / 2:
            raise ValueError("maximum_steering_rad must be in (0, pi/2)")
        if self.direct_section_steering not in {"stop", "ramp"}:
            raise ValueError("direct_section_steering must be 'stop' or 'ramp'")


@dataclass(frozen=True)
class StartState:
    """Measured start: truck rear-axle pose, hitch angle, steering (real units)."""

    x: float
    y: float
    yaw: float
    hitch_angle: float = 0.0   # psi_truck - psi_trailer (TrailerState convention)
    steering: float = 0.0
    # Gear of the motion that ended here (a replan after a reverse segment).
    # V5 counts a gear change from it, and a start already inside the goal
    # region only counts as parked if it arrived in the goal's gear (when the
    # goal fixes one).
    arrived_in_reverse: bool = False


@dataclass(frozen=True)
class GoalPose:
    """Parked trailer REAR-AXLE pose (the canonical V5 goal point), real units."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class ReferenceSample:
    """Field order matches ``reference_publisher.ReferencePoint``."""

    truck_x: float
    truck_y: float
    truck_yaw: float
    trailer_x: float
    trailer_y: float
    trailer_yaw: float
    velocity_mps: float


@dataclass(frozen=True)
class RobotPlan:
    success: bool
    failure_reason: str
    solved_by: str
    runtime_seconds: float
    target_space_id: str | None
    arrival_direction: int                    # final gear of the plan; requested one (0 = any) if none
    states: tuple[PlannerState, ...]          # REAL units
    directions: tuple[int, ...]               # per state: gear of the interval into it (V5 timing)
    velocity_mps: tuple[float, ...]           # per state, signed V5 timing, REAL units
    segments: tuple[tuple[ReferenceSample, ...], ...]  # single-gear MPC references (empty on failure)
    result: object                            # V5PlanResult in SCALED units
    real_world_check: str = ""

    @property
    def already_at_goal(self) -> bool:
        """V5 found the start already inside the goal region: nothing to drive."""

        return self.success and not self.segments

    def summary(self) -> str:
        if not self.success:
            return f"V5 failed after {self.runtime_seconds:.1f} s: {self.failure_reason}"
        if self.already_at_goal:
            return "V5: the vehicle is already inside the goal region"
        length = sum(math.hypot(b.trailer_x - a.trailer_x, b.trailer_y - a.trailer_y)
                     for segment in self.segments for a, b in zip(segment, segment[1:]))
        gears = "".join("F" if segment[0].velocity_mps > 0 else "R" for segment in self.segments)
        return (f"V5 solved by {self.solved_by} in {self.runtime_seconds:.1f} s: "
                f"{len(self.segments)} segment(s) {gears}, trailer path {length:.2f} m, "
                f"target bay {self.target_space_id or 'none'}")


# Robot/V5 parameters as they appear in config/v5_planner.param.yaml (angles in
# degrees there), with their defaults. Shared by the node and the offline tool.
PARAMETER_DEFAULTS = {
    "l1": 0.65, "l1c": 0.28, "l2": RobotGeometry.trailer_wheelbase,
    "truck_width": 0.74, "truck_front_overhang": 0.30, "truck_rear_overhang": 0.15,
    "trailer_width": 0.62, "trailer_front_overhang": 0.395, "trailer_rear_overhang": RobotGeometry.trailer_rear_overhang,
    "collision_margin": 0.10,
    "maximum_steering_deg": 21.0, "maximum_articulation_deg": 80.0,
    "maximum_forward_speed_mps": 0.3, "maximum_reverse_speed_mps": 0.3,
    "maximum_acceleration_mps2": 0.25, "maximum_deceleration_mps2": 0.25,
    "maximum_lateral_acceleration_mps2": 0.35, "minimum_reference_speed_mps": 0.1,
    "grid_resolution_m": 0.05, "body_sample_resolution_m": 0.05,
    "arrival_direction": "any",
    "goal_front_margin_m": 0.15, "goal_rear_margin_m": 0.15,
    "goal_left_margin_m": 0.10, "goal_right_margin_m": 0.10,
    "goal_maximum_trailer_yaw_error_deg": 3.0, "goal_maximum_articulation_deg": 8.0,
    "total_seconds": 180.0, "random_seed": 0, "direct_section_steering": "stop",
    "reference_trailer_wheelbase_m": V5_REFERENCE_TRAILER_WHEELBASE_M,
    "occupied_parking_spaces": [""],
    "lane_stage": False, "direct_time_budget_s": 80.0, "direct_clearance_samples": 12,
    "direct_rollout_step_m": 0.35, "direct_seed_steering_deg": [21.0, 15.0],
    "direct_three_gear_s": 60.0, "direct_evaluations": 20000,
    "fallback_time_budget_s": 150.0, "fallback_expansions": 500000,
}


def robot_from_parameters(params) -> tuple[RobotGeometry, V5RobotSettings]:
    """``RobotGeometry`` and ``V5RobotSettings`` from parameter-file values."""

    p = {**PARAMETER_DEFAULTS, **dict(params)}
    arrival = str(p["arrival_direction"]).strip().lower()
    if arrival not in ARRIVAL_DIRECTIONS:
        raise ValueError("arrival_direction must be 'any', 'forward' or 'reverse'")
    lateral = float(p["maximum_lateral_acceleration_mps2"])
    robot = RobotGeometry(
        truck_wheelbase=float(p["l1"]), hitch_behind_rear_axle=float(p["l1c"]), trailer_wheelbase=float(p["l2"]),
        truck_width=float(p["truck_width"]), truck_front_overhang=float(p["truck_front_overhang"]),
        truck_rear_overhang=float(p["truck_rear_overhang"]), trailer_width=float(p["trailer_width"]),
        trailer_front_overhang=float(p["trailer_front_overhang"]),
        trailer_rear_overhang=float(p["trailer_rear_overhang"]), collision_margin=float(p["collision_margin"]),
    )
    settings = V5RobotSettings(
        maximum_steering_rad=math.radians(float(p["maximum_steering_deg"])),
        maximum_articulation_rad=math.radians(float(p["maximum_articulation_deg"])),
        maximum_forward_speed_mps=float(p["maximum_forward_speed_mps"]),
        maximum_reverse_speed_mps=float(p["maximum_reverse_speed_mps"]),
        maximum_acceleration_mps2=float(p["maximum_acceleration_mps2"]),
        maximum_deceleration_mps2=float(p["maximum_deceleration_mps2"]),
        maximum_lateral_acceleration_mps2=lateral if lateral > 0.0 else None,
        minimum_reference_speed_mps=float(p["minimum_reference_speed_mps"]),
        grid_resolution_m=float(p["grid_resolution_m"]),
        body_sample_resolution_m=float(p["body_sample_resolution_m"]),
        arrival_direction=ARRIVAL_DIRECTIONS[arrival],
        goal_front_margin_m=float(p["goal_front_margin_m"]),
        goal_rear_margin_m=float(p["goal_rear_margin_m"]),
        goal_left_margin_m=float(p["goal_left_margin_m"]),
        goal_right_margin_m=float(p["goal_right_margin_m"]),
        goal_maximum_trailer_yaw_error_rad=math.radians(float(p["goal_maximum_trailer_yaw_error_deg"])),
        goal_maximum_articulation_rad=math.radians(float(p["goal_maximum_articulation_deg"])),
        total_seconds=float(p["total_seconds"]),
        random_seed=int(p["random_seed"]),
        direct_section_steering=str(p["direct_section_steering"]),
        reference_trailer_wheelbase_m=float(p["reference_trailer_wheelbase_m"]),
        occupied_space_ids=tuple(str(v) for v in p["occupied_parking_spaces"] if str(v)),
        lane_stage=bool(p["lane_stage"]),
        direct_time_budget_s=float(p["direct_time_budget_s"]),
        direct_clearance_samples=int(p["direct_clearance_samples"]),
        direct_rollout_step_m=float(p["direct_rollout_step_m"]),
        direct_seed_steering_deg=tuple(float(v) for v in p["direct_seed_steering_deg"]),
        direct_three_gear_s=float(p["direct_three_gear_s"]),
        direct_evaluations=int(p["direct_evaluations"]),
        fallback_time_budget_s=float(p["fallback_time_budget_s"]),
        fallback_expansions=p["fallback_expansions"],
    )
    return robot, settings


def scale_factor(robot: RobotGeometry, settings: V5RobotSettings) -> float:
    return robot.trailer_wheelbase / settings.reference_trailer_wheelbase_m


def _clip_degrees(values, limit_deg: float) -> tuple[float, ...]:
    return tuple(sorted({min(float(value), limit_deg) for value in values}))


def _clip_radians(values, limit: float) -> tuple[float, ...]:
    return tuple(sorted({max(-limit, min(limit, float(value))) for value in values}))


def robot_v5_config(settings: V5RobotSettings, scale: float, base: V5Config | None = None) -> V5Config:
    """V5 defaults with this robot's physical limits, expressed in scaled units.

    Physical limits change: steering limit (and the steering values of
    guidance templates/targets clipped to it), articulation limit, speed and
    acceleration, the time budget and the seed. So do the search settings in
    ``V5RobotSettings`` (lane stage, direct-connector budget, clearance
    samples, rollout step, seed steering, three-gear manoeuvres). Every other
    V5 value keeps its default, which the uniform scaling maps onto this
    robot's size.

    One V5 stage is switched off: the coupled V4 parallel-bay policy
    (``stages.enable_v4_parallel_policy``). Its native search has fixed
    steering primitives up to 30 deg and refuses a lower steering limit (25 deg
    here); it also needs a compiled library. Parallel bays therefore use V5's
    staged lane/direct/fallback path, still with the flexible facing/gear
    parallel goal (``stages.flexible_parallel_parking``).
    """

    base = base or V5Config()
    steer = float(settings.maximum_steering_rad)
    steer_deg = math.degrees(steer)
    articulation = min(float(settings.maximum_articulation_rad), base.replay.maximum_articulation)
    replay = replace(base.replay, maximum_steering=steer, maximum_articulation=articulation)
    search = replace(base.fallback.search, maximum_steering=steer, maximum_articulation=articulation,
                     time_limit_seconds=settings.fallback_time_budget_s,
                     maximum_expansions=settings.fallback_expansions,
                     steering_targets=_clip_radians(base.fallback.search.steering_targets, steer))
    approach = replace(
        base.approach,
        out_turn_steering_deg=_clip_degrees(base.approach.out_turn_steering_deg, steer_deg),
        s_turn_steering_deg=_clip_degrees(base.approach.s_turn_steering_deg, steer_deg),
        s_counter_steering_deg=_clip_degrees(base.approach.s_counter_steering_deg, steer_deg),
        parallel_s_counter_steering_deg=_clip_degrees(base.approach.parallel_s_counter_steering_deg, steer_deg),
    )
    lane = replace(base.lane, steering_targets=_clip_radians(base.lane.steering_targets, steer))
    lateral = settings.maximum_lateral_acceleration_mps2
    timing = replace(
        base.timing,
        maximum_forward_speed_mps=settings.maximum_forward_speed_mps / scale,
        maximum_reverse_speed_mps=settings.maximum_reverse_speed_mps / scale,
        maximum_acceleration_mps2=settings.maximum_acceleration_mps2 / scale,
        maximum_deceleration_mps2=settings.maximum_deceleration_mps2 / scale,
        maximum_lateral_acceleration_mps2=None if lateral is None else lateral / scale,
    )
    return replace(
        base,
        stages=replace(base.stages, total_seconds=float(settings.total_seconds), enable_v4_parallel_policy=False,
                       enable_lane_stage=bool(settings.lane_stage)),
        approach=approach,
        lane=lane,
        direct=replace(base.direct, random_seed=int(settings.random_seed),
                       section_steering=settings.direct_section_steering,
                       time_budget_seconds=float(settings.direct_time_budget_s),
                       samples_per_section=int(settings.direct_clearance_samples),
                       residual_step_m=float(settings.direct_rollout_step_m) / scale,
                       exit_rs_steering_deg=tuple(settings.direct_seed_steering_deg),
                       maximum_total_evaluations=int(settings.direct_evaluations),
                       longer_families=("RFR", "FRF") if settings.direct_three_gear_s > 0.0 else (),
                       longer_families_seconds=max(0.0, float(settings.direct_three_gear_s))),
        fallback=replace(base.fallback, search=search),
        timing=timing,
        replay=replay,
    )


def _grid_map(raster: RasterGrid, scale: float) -> GridMap:
    """Same cells as ``raster``; origin and resolution divided by ``scale``."""

    return GridMap(raster.width, raster.height, raster.resolution / scale, raster.origin_x / scale,
                   raster.origin_y / scale, 0.0, tuple(int(value) for value in raster.data.ravel()))


def _scale_state(state: PlannerState, factor: float) -> PlannerState:
    return PlannerState(state.x1 * factor, state.y1 * factor, state.psi1, state.psi2, state.reverse)


def _scale_polygon(polygon, factor: float):
    return tuple((x * factor, y * factor) for x, y in polygon)


class RobotV5Planner:
    """One map, one robot: plans V5 missions and returns MPC references."""

    def __init__(self, yard_map: LaneletYardMap, robot: RobotGeometry | None = None,
                 settings: V5RobotSettings | None = None, configuration: V5Config | None = None):
        self.yard_map = yard_map
        self.robot = robot or RobotGeometry()
        self.settings = settings or V5RobotSettings()
        self.scale = scale_factor(self.robot, self.settings)
        s = self.scale
        self.real_geometry = self.robot.planner_geometry(1.0)
        self.geometry = self.robot.planner_geometry(s)
        self.raster = rasterize(yard_map, self.settings.grid_resolution_m, padding=self.settings.map_padding_m,
                                occupied_space_ids=self.settings.occupied_space_ids)
        self.configuration = configuration or robot_v5_config(self.settings, s)
        collision = CollisionConfig(
            body_sample_resolution=self.settings.body_sample_resolution_m / s,
            obstacle_threshold=50,
            max_abs_gamma=self.configuration.replay.maximum_articulation,
        )
        self.checker = OccupancyGridCollisionChecker(_grid_map(self.raster, s), collision)
        self.real_checker = OccupancyGridCollisionChecker(
            _grid_map(self.raster, 1.0),
            replace(collision, body_sample_resolution=self.settings.body_sample_resolution_m,
                    max_abs_gamma=self.settings.maximum_articulation_rad),
        )
        self.spaces = tuple(
            ParkingSpace(space.space_id, _scale_polygon(space.polygon, 1.0 / s),
                         space.parking_type if space.parking_type in ("parallel", "test") else "")
            for space in yard_map.parking_spaces
        )
        self.seed_cache = SeedCache()

    # ------------------------------------------------------------ geometry

    def start_state(self, start: StartState) -> PlannerState:
        """Real-unit articulated state from truck pose + hitch angle."""

        return PlannerState(float(start.x), float(start.y), wrap_to_pi(start.yaw),
                            wrap_to_pi(start.yaw - start.hitch_angle), bool(start.arrived_in_reverse))

    def goal_state(self, goal: GoalPose, arrival_direction: int) -> PlannerState:
        """Real-unit aligned parked state whose trailer rear axle is ``goal``."""

        g = self.real_geometry
        yaw = wrap_to_pi(goal.yaw)
        reach = g.trailer_wheelbase - g.hitch_offset   # trailer axle -> truck axle when aligned
        return PlannerState(goal.x + reach * math.cos(yaw), goal.y + reach * math.sin(yaw), yaw, yaw,
                            arrival_direction == -1)

    def target_space(self, goal: GoalPose):
        g = self.real_geometry
        centre = 0.5 * (g.trailer_wheelbase + g.trailer_front_overhang - g.trailer_rear_overhang)
        probe = (goal.x + centre * math.cos(goal.yaw), goal.y + centre * math.sin(goal.yaw))
        return self.yard_map.space_containing(*probe) or self.yard_map.space_containing(goal.x, goal.y)

    # ------------------------------------------------------------ planning

    def _articulation_limit(self, start: PlannerState) -> float:
        # Keep V5's planning margin unless the rig already exceeds it.
        nominal = self.configuration.replay.maximum_articulation
        return min(self.settings.maximum_articulation_rad, max(nominal, abs(start.gamma)))

    def plan(self, start: StartState, goal: GoalPose, *, cancel_requested=None,
             verify_real_world: bool = True) -> RobotPlan:
        s = self.scale
        settings = self.settings
        space = self.target_space(goal)
        arrival = settings.arrival_direction
        if space is not None:
            arrival = space.arrival_for_heading(goal.yaw, arrival)
        steering = max(-settings.maximum_steering_rad, min(settings.maximum_steering_rad, float(start.steering)))
        start_scaled = _scale_state(self.start_state(start), 1.0 / s)
        # Either gear: V5 searches both; the requested one only goes first.
        requested = arrival or -1
        nominal_scaled = _scale_state(self.goal_state(goal, requested), 1.0 / s)
        region = (AnyGearGoalRegion if arrival == 0 else DirectedParkingGoalRegion)(
            nominal_scaled, self.geometry, requested,
            front_margin=settings.goal_front_margin_m / s,
            rear_margin=settings.goal_rear_margin_m / s,
            left_margin=settings.goal_left_margin_m / s,
            right_margin=settings.goal_right_margin_m / s,
            maximum_abs_articulation=settings.goal_maximum_articulation_rad,
            maximum_abs_steering=settings.maximum_steering_rad,
            parking_orientation_policy="nominal_polarity",
            maximum_abs_trailer_yaw_error=settings.goal_maximum_trailer_yaw_error_rad,
        )
        target_id = None if space is None else space.space_id
        # Only the target tape marking matters for circulation. Occupancy stays in the raster.
        spaces = tuple(s for s in self.spaces if s.family != "test" or s.space_id == target_id)
        circulation = CirculationMap(spaces, target_id)
        configuration, checker = self.configuration, self.checker
        limit = self._articulation_limit(start_scaled)
        if limit != configuration.replay.maximum_articulation:
            configuration = configuration.with_articulation_limit(limit)
            checker = OccupancyGridCollisionChecker(checker.grid, replace(checker.config, max_abs_gamma=limit))
        planner = V5MissionPlanner(self.geometry, checker, configuration=configuration,
                                   circulation=circulation, seed_cache=self.seed_cache)
        result = planner.plan(start_scaled, region, initial_steering=steering,
                              initial_distance_since_switch=None, cancel_requested=cancel_requested)
        if not result.success or result.trajectory is None:
            return RobotPlan(False, result.failure_reason or "no_trajectory", result.solved_by,
                             result.runtime_seconds, target_id, arrival, (), (), (), (), result)

        trajectory = result.trajectory
        if trajectory.directions:
            arrival = trajectory.directions[-1]
        states = tuple(_scale_state(state, s) for state in trajectory.states)
        if result.solved_by == "preflight":
            return RobotPlan(True, "", result.solved_by, result.runtime_seconds, target_id, arrival, states,
                             (), (), (), result)
        timed = result.timed_reference
        if timed is not None and len(timed.velocity) == len(states):
            velocity = tuple(float(value) * s for value in timed.velocity)
            directions = tuple(int(value) for value in timed.direction)
        else:
            directions = (trajectory.directions[0], *trajectory.directions) if trajectory.directions else (1,)
            velocity = tuple(direction * settings.maximum_forward_speed_mps for direction in directions)
        check = self.verify_real_world(states) if verify_real_world else ""
        if check:
            return RobotPlan(False, f"real_world_check_failed:{check}", result.solved_by, result.runtime_seconds,
                             target_id, arrival, states, directions, velocity, (), result, check)
        segments = build_segments(
            states, directions, velocity, self.real_geometry,
            minimum_speed_mps=settings.minimum_reference_speed_mps,
            maximum_speed_mps=max(settings.maximum_forward_speed_mps, settings.maximum_reverse_speed_mps),
        )
        if not segments:
            return RobotPlan(False, "reference_too_short", result.solved_by, result.runtime_seconds, target_id,
                             arrival, states, directions, velocity, (), result)
        return RobotPlan(True, "", result.solved_by, result.runtime_seconds, target_id, arrival, states,
                         directions, velocity, segments, result)

    def verify_real_world(self, states) -> str:
        """Independent real-unit check of the mapped-back plan (empty if fine)."""

        for index, state in enumerate(states):
            if index == 0:
                limit = self._articulation_limit(state) + 1e-9
            if abs(state.gamma) > limit:
                return f"articulation_exceeded_at_{index}"
            reason = self.real_checker.state_invalid_reason(state, self.real_geometry)
            if reason:
                return f"{reason}_at_{index}"
        return ""


def build_segments(states, directions, velocity, geometry, *, minimum_speed_mps: float,
                   maximum_speed_mps: float, minimum_step_m: float = 1.0e-4):
    """Split a real-unit plan into single-gear MPC reference segments.

    The truck-trailer MPC finds its active point by a nearest-sample search over
    the whole published path, so a reverse leg that runs back past the
    forward leg can capture the projection early. Like AgileX's freespace
    planner, the plan is therefore published one gear segment at a time; each
    segment ends at the cusp (or goal) where the next one starts.

    * Samples whose trailer rear axles coincide (steer-in-place intervals) are
      merged: the controller needs strictly increasing trailer station.
    * Speeds are signed by the segment's gear. V5's timed speed is kept but
      floored at ``minimum_speed_mps`` on every sample except the segment end,
      which is 0: the MPC does not start from a reference that is 0 at the
      vehicle, and it brings the vehicle to rest at the zero end sample.
      Steer-in-place stops inside a segment become slow drive-throughs.
    """

    kept: list[int] = []
    trailer: list[tuple[float, float]] = []
    for index, state in enumerate(states):
        point = trailer_rear_axle_position(state, geometry)
        if trailer and math.hypot(point[0] - trailer[-1][0], point[1] - trailer[-1][1]) <= minimum_step_m:
            continue
        kept.append(index)
        trailer.append(point)
    if len(kept) < 2:
        return ()
    # Gear of the motion that ENDS at kept sample j (j >= 1): the interval into
    # it moved, so V5's incoming direction of that state is the gear.
    gear_into = [0] + [int(directions[index]) for index in kept[1:]]
    segments: list[tuple[ReferenceSample, ...]] = []
    begin = 0
    for j in range(1, len(kept) + 1):
        if j < len(kept) and gear_into[j] == gear_into[begin + 1]:
            continue
        end = j - 1                     # last sample reached with this gear
        gear = gear_into[begin + 1]
        segment = []
        for k in range(begin, end + 1):
            state = states[kept[k]]
            if k == end:
                speed = 0.0
            else:
                speed = gear * min(maximum_speed_mps, max(minimum_speed_mps, abs(float(velocity[kept[k]]))))
            segment.append(ReferenceSample(state.x1, state.y1, state.psi1, trailer[k][0], trailer[k][1],
                                           state.psi2, speed))
        segments.append(tuple(segment))
        begin = end
    return tuple(segments)


# The controller stops within 0.03 m of a segment end (measured along the
# path); this is the planner's slack for "reached the end along the path".
END_REACHED_ALONG_PATH_M = 0.10


@dataclass(frozen=True)
class SegmentProgress:
    """Trailer rear axle relative to one published segment (metres)."""

    to_end_m: float         # straight line to the segment's last trailer point
    to_start_m: float       # straight line to its first trailer point
    along_to_end_m: float   # still to travel along the end tangent; < 0 past the end

    def at_end(self, arrival_tolerance_m: float) -> bool:
        """Stopped at this segment's end: near it, or level with it along the path.

        Closer to the end than to the start, so a segment shorter than the
        tolerance is still driven first.
        """

        if self.to_end_m >= self.to_start_m:
            return False
        return self.to_end_m <= arrival_tolerance_m or self.along_to_end_m <= END_REACHED_ALONG_PATH_M


def segment_progress(segment, x: float, y: float, tangent_chord_m: float = 0.05) -> SegmentProgress:
    """``SegmentProgress`` of trailer rear axle ``(x, y)`` on ``segment``."""

    first, end = segment[0], segment[-1]
    # Sample order is travel order in either gear: the chord back from the
    # end points along the direction of travel.
    dx = dy = 0.0
    for sample in reversed(segment[:-1]):
        dx, dy = end.trailer_x - sample.trailer_x, end.trailer_y - sample.trailer_y
        if math.hypot(dx, dy) >= tangent_chord_m:
            break
    chord = math.hypot(dx, dy)
    to_end = math.hypot(end.trailer_x - x, end.trailer_y - y)
    along = to_end if chord <= 0.0 else ((end.trailer_x - x) * dx + (end.trailer_y - y) * dy) / chord
    return SegmentProgress(to_end, math.hypot(first.trailer_x - x, first.trailer_y - y), along)


def _polyline_distance(points, x: float, y: float) -> float:
    """Shortest distance from ``(x, y)`` to the polyline through ``points``."""

    xy = np.asarray(points, dtype=float)
    start, step = xy[:-1], np.diff(xy, axis=0)
    squared = np.maximum((step ** 2).sum(axis=1), 1e-12)
    t = np.clip(((x - start[:, 0]) * step[:, 0] + (y - start[:, 1]) * step[:, 1]) / squared, 0.0, 1.0)
    return float(np.min(np.hypot(start[:, 0] + t * step[:, 0] - x, start[:, 1] + t * step[:, 1] - y)))


def path_deviation(segment, trailer_x: float, trailer_y: float) -> float:
    """Distance [m] of the trailer rear axle (what the controller tracks) from its path in ``segment``."""

    return _polyline_distance([(s.trailer_x, s.trailer_y) for s in segment], trailer_x, trailer_y)


def predicted_states(state: PlannerState, steering: float, travel: float, geometry,
                     step: float = 0.05) -> list[PlannerState]:
    """``state`` and the states every ``step`` along ``travel`` metres (signed) at constant ``steering``."""

    count = int(math.ceil(abs(travel) / step))
    states = [state]
    for _ in range(count):
        states.append(propagate_steering(states[-1], steering, travel / count, geometry))
    return states


def footprint_point_counts(state: PlannerState, geometry, points_xy: np.ndarray) -> tuple[int, int]:
    """Points inside the truck and the trailer outline, ``geometry.collision_margin`` included."""

    counts = []
    for body in articulated_footprint_rectangles(state, geometry):
        cosine, sine = math.cos(body.yaw), math.sin(body.yaw)
        dx, dy = points_xy[:, 0] - body.origin_x, points_xy[:, 1] - body.origin_y
        along, across = dx * cosine + dy * sine, -dx * sine + dy * cosine
        counts.append(int(np.count_nonzero((along <= body.front) & (along >= -body.rear)
                                           & (np.abs(across) <= 0.5 * body.width))))
    return counts[0], counts[1]


def collisions_ahead(states, geometry, checker=None, points_xy: np.ndarray | None = None,
                     min_points: int = 3) -> dict[str, tuple[float, str]]:
    """First predicted collision per source, as ``{source: (travel to it [m], "truck" or "trailer")}``.

    ``"map"``: an outline (``geometry.collision_margin`` included) touches occupied
    or out-of-bounds cells of ``checker``. ``"lidar"``: at least ``min_points`` of
    ``points_xy`` lie inside one. The hitch angle is not limited here.
    """

    sources = {"map"} if checker is not None else set()
    if points_xy is not None and len(points_xy):
        sources.add("lidar")
    found: dict[str, tuple[float, str]] = {}
    travelled = 0.0
    for index, state in enumerate(states):
        if len(found) == len(sources):
            break
        if index:
            travelled += math.hypot(state.x1 - states[index - 1].x1, state.y1 - states[index - 1].y1)
        if "map" in sources and "map" not in found:
            reason = checker.state_map_collision_reason(state, geometry)
            if reason:
                found["map"] = (travelled, "trailer" if reason.startswith("trailer") else "truck")
        if "lidar" in sources and "lidar" not in found:
            truck, trailer = footprint_point_counts(state, geometry, points_xy)
            if max(truck, trailer) >= min_points:
                found["lidar"] = (travelled, "truck" if truck >= trailer else "trailer")
    return found


def stop_reference(segment, trailer_x: float, trailer_y: float, samples: int = 6) -> tuple[ReferenceSample, ...]:
    """The last few samples of ``segment`` up to the trailer's nearest one, ending at speed 0.

    The controller holds stopped at the end of a reference (stop_at_path_end),
    so publishing this stops the vehicle where it is, in the segment's gear.
    """

    nearest = min(range(len(segment)),
                  key=lambda index: math.hypot(segment[index].trailer_x - trailer_x,
                                               segment[index].trailer_y - trailer_y))
    end = max(nearest, 1)
    piece = segment[max(0, end + 1 - samples):end + 1]
    return (*piece[:-1], replace(piece[-1], velocity_mps=0.0))


def goal_error(goal: GoalPose, trailer_x: float, trailer_y: float, trailer_yaw: float) -> tuple[float, float]:
    """(position error [m], absolute heading error [rad]) of the trailer rear axle."""

    return math.hypot(trailer_x - goal.x, trailer_y - goal.y), abs(wrap_to_pi(trailer_yaw - goal.yaw))


def stopped_action(progress: SegmentProgress, *, last_segment: bool, arrival_tolerance_m: float,
                   stalled: bool, goal_within_tolerance: bool) -> str:
    """What the planner does once the vehicle has stopped on a segment.

    ``"advance"``        at an intermediate segment end: publish the next segment
    ``"goal_reached"``   at the final segment end, within the goal tolerance
    ``"goal_missed"``    at the final segment end, outside the goal tolerance
    ``"segment_missed"`` level with an intermediate end, but further than
                         ``arrival_tolerance_m`` from it (lateral miss)
    ``"stalled"``        stopped short of the end for too long
    ``"wait"``           stopped short of the end (the controller may still move)
    """

    if not progress.at_end(arrival_tolerance_m):
        return "stalled" if stalled else "wait"
    if last_segment:
        return "goal_reached" if goal_within_tolerance else "goal_missed"
    return "advance" if progress.to_end_m <= arrival_tolerance_m else "segment_missed"


def occupancy_grid_payload(raster: RasterGrid) -> dict:
    """Fields for a ``nav_msgs/OccupancyGrid`` (row-major, origin bottom-left)."""

    return {
        "width": raster.width, "height": raster.height, "resolution": raster.resolution,
        "origin_x": raster.origin_x, "origin_y": raster.origin_y,
        "data": np.asarray(raster.data, dtype=np.int8).ravel().tolist(),
    }


__all__ = [
    "PARAMETER_DEFAULTS", "GoalPose", "ReferenceSample", "RobotGeometry", "RobotPlan", "RobotV5Planner",
    "SegmentProgress", "SignedHitchGeometry", "StartState", "V5RobotSettings", "V5_REFERENCE_TRAILER_WHEELBASE_M",
    "build_segments", "collisions_ahead", "footprint_point_counts", "goal_error", "occupancy_grid_payload",
    "path_deviation", "predicted_states", "robot_from_parameters", "robot_v5_config", "scale_factor",
    "segment_progress", "stop_reference", "stopped_action",
]
