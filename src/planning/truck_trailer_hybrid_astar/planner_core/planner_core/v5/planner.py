"""V5 yard mission planner: circulation -> direct manoeuvre -> Hybrid A*.

Mission orchestration only; every stage lives in its own module::

    start --(lane: forward, bays blocked, adaptive primitives)--> handoff
          --(direct R/FR goal-out shooting)-------------------> goal
            or, if no valid direct manoeuvre within budget,
          --(shared articulated Hybrid A* fallback)-----------> goal
    stitch (exact boundaries) -> steering refinement -> timing
    -> authoritative final replay of the whole mission from the start

If the lane stage cannot reach the approach region, the configured
``lane_failure_policy`` either plans the parking stages from the original
start or fails; the choice is recorded. Success requires the final replay.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

from planner_core.common import OccupancyGridCollisionChecker, ParkingGoalRegion, PlannerGeometry, PlannerState
from planner_core.full_mission_repair.types import MissionTrajectory

from .approach import ApproachRegion, build_approach_region
from .circulation import CirculationMap, LaneStageResult, TransitMap, build_transit_checker, run_lane_stage
from .config import V5Config
from .fallback import FallbackResult, run_fallback
from .goals import apply_parking_policy
from .manoeuvre_search import DirectSearchResult, DirectVerdict, search_direct_manoeuvres
from .mission import StageSegment, StitchedMission, StitchingError, distance_since_switch, stitch
from .parallel import is_parallel_target, run_parallel_policy
from .recovery import RECOVERABLE_LANE_FAILURES, run_start_recovery
from .seeds import SeedCache
from .steering_refinement import RefinementReport, refine_segment
from .trajectory_timing import TimedReference, time_parameterize
from .validation import FinalReplay, final_mission_replay, replay_control_segment


@dataclass(frozen=True)
class ParkingStart:
    """Complete articulated state handed from the lane stage to parking."""

    state: PlannerState
    steering: float
    direction: int
    distance_since_switch: float | None
    source: str  # "lane_handoff" | "mission_start"


@dataclass(frozen=True)
class V5PlanResult:
    success: bool
    failure_reason: str
    trajectory: MissionTrajectory | None
    stitched: StitchedMission | None
    final_replay: FinalReplay | None
    timed_reference: TimedReference | None
    approach_region: ApproachRegion | None
    transit: TransitMap | None
    lane: LaneStageResult | None
    lane_refinement: RefinementReport | None
    parking_start: ParkingStart | None
    direct: DirectSearchResult | None
    fallback: FallbackResult | None
    parking_refinement: RefinementReport | None
    parallel: object | None
    solved_by: str
    runtime_seconds: float
    stage_seconds: dict = field(default_factory=dict)
    random_seed: int = 0
    lane_failure_policy_applied: bool = False
    planner_version: str = "v5"
    # Parking map: spaces beyond the target neighbourhood blocked for the
    # parking stages (None when unrestricted).
    parking_map: TransitMap | None = None
    # Failed staged attempt made after the coupled parallel policy failed
    # (``stages.parallel_policy == "coupled_then_staged"``), else None.
    parallel_staged: "V5PlanResult | None" = None
    # Start recovery attempt (``stages.start_recovery``), else None.
    start_recovery: object | None = None

    @property
    def validation(self):
        return None if self.final_replay is None else self.final_replay.validation

    @property
    def terminal(self):
        return None if self.final_replay is None else self.final_replay.terminal

    @property
    def interval_labels(self) -> tuple[str, ...]:
        return () if self.stitched is None else self.stitched.interval_labels


def validate_direct_manoeuvre(manoeuvre, *, start, initial_distance_since_switch, goal,
                              geometry, checker, direct_config, limits, cancel_requested=None):
    """Authoritative direct-candidate contract shared by live V5 and saved replay."""
    if cancel_requested is not None and cancel_requested():
        return DirectVerdict(False, "cancelled")
    replay = replay_control_segment(start, manoeuvre.trajectory, geometry, checker, limits,
                                    initial_distance_since_switch=initial_distance_since_switch)
    if replay is None:
        return DirectVerdict(False, "minimum_switch_distance_not_met")
    if not replay.valid:
        return DirectVerdict(False, replay.conflict.reason if replay.conflict else "replay_failed", replay)
    trajectory = manoeuvre.trajectory
    terminal = goal.evaluate(
        replay.states[-1], steering=trajectory.steering[-1], arrival_direction=trajectory.directions[-1],
        stopped=True, collision_checker=checker,
    )
    if not terminal.parking_region_reached:
        return DirectVerdict(False, "terminal:" + ",".join(terminal.rejection_reasons), replay, terminal)
    contract = direct_config.minimum_clearance_m
    if contract > 0.0 and (replay.minimum_clearance is None or replay.minimum_clearance < contract):
        return DirectVerdict(False, "minimum_clearance_contract_failed", replay, terminal)
    return DirectVerdict(True, "", replay, terminal, replay.minimum_clearance)


class V5MissionPlanner:
    """Explicitly selected V5 research backend (does not replace V3/V4)."""

    def __init__(self, geometry, collision_checker, *, configuration: V5Config | None = None,
                 circulation: CirculationMap | None = None, seed_cache: SeedCache | None = None):
        if not isinstance(geometry, PlannerGeometry):
            raise TypeError("geometry must be PlannerGeometry")
        if not isinstance(collision_checker, OccupancyGridCollisionChecker):
            raise TypeError("collision_checker must be OccupancyGridCollisionChecker")
        if configuration is None:
            configuration = V5Config().with_articulation_limit(collision_checker.config.max_abs_gamma)
        if not isinstance(configuration, V5Config):
            raise TypeError("configuration must be V5Config")
        if not math.isclose(collision_checker.config.max_abs_gamma, configuration.replay.maximum_articulation,
                            rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("collision checker articulation limit must match V5 configuration")
        if circulation is not None and not isinstance(circulation, CirculationMap):
            raise TypeError("circulation must be CirculationMap")
        self.geometry = geometry
        self.collision_checker = collision_checker
        self.configuration = configuration
        self.circulation = circulation
        self.seed_cache = seed_cache if seed_cache is not None else SeedCache()

    def _final_manoeuvre_radius(self) -> float | None:
        """Target-neighbourhood radius in metres from the rig length."""

        factor = self.configuration.stages.final_manoeuvre_radius_rig_lengths
        if factor is None:
            return None
        g = self.geometry
        rig_length = (g.truck_wheelbase + g.truck_front_overhang + g.trailer_wheelbase - g.hitch_offset
                      + g.trailer_rear_overhang)
        return factor * rig_length

    def _replay(self, start, trajectory, checker, distance):
        return replay_control_segment(start, trajectory, self.geometry, checker, self.configuration.replay,
                                      initial_distance_since_switch=distance)

    def plan(self, start, goal, *, initial_steering: float = 0.0, initial_distance_since_switch: float | None = None,
             cancel_requested=None, progress_callback=None, profiling_enabled: bool = False,
             learning_recorder=None, seed_orderer=None) -> V5PlanResult:
        del profiling_enabled
        begun = time.perf_counter()
        config = self.configuration
        limits = config.replay
        geometry, checker = self.geometry, self.collision_checker
        if not isinstance(start, PlannerState):
            raise TypeError("start must be PlannerState")
        if not isinstance(goal, ParkingGoalRegion):
            raise TypeError("goal must be ParkingGoalRegion")
        requested_goal = goal
        goal = apply_parking_policy(goal, self.circulation, config.stages.flexible_parallel_parking)
        if goal.geometry != geometry:
            raise ValueError("parking goal geometry must match planner geometry")
        for state in (start, goal.nominal_state):
            if not all(math.isfinite(value) for value in (state.x1, state.y1, state.psi1, state.psi2)):
                raise ValueError("start and nominal goal must be finite")
        if not math.isfinite(initial_steering) or abs(initial_steering) > limits.maximum_steering:
            raise ValueError("initial steering exceeds configured limit")
        if initial_distance_since_switch is not None and (
            not math.isfinite(initial_distance_since_switch) or initial_distance_since_switch < 0.0
        ):
            raise ValueError("initial distance since switch must be finite and nonnegative")
        stages = config.stages
        deadline = begun + stages.total_seconds
        start_direction = -1 if start.reverse else 1
        timings: dict[str, float] = {}
        record = dict(
            stitched=None, final_replay=None, timed_reference=None, approach_region=None, transit=None,
            lane=None, lane_refinement=None, parking_start=None, direct=None, fallback=None,
            parking_refinement=None, parallel=None, lane_failure_policy_applied=False, parking_map=None,
            parallel_staged=None, start_recovery=None,
        )
        direct_entered = False
        if learning_recorder is not None:
            learning_recorder.emit(
                "mission_context", start=start, initial_steering=initial_steering,
                initial_distance_since_switch=initial_distance_since_switch, geometry=geometry, goal=goal,
                configuration=config, original_checker=checker, circulation=self.circulation,
                requested_goal=requested_goal,
            )

        def cancelled() -> bool:
            return cancel_requested is not None and cancel_requested()

        def finish(success, reason, solved_by, trajectory=None):
            if learning_recorder is not None:
                if not direct_entered:
                    learning_recorder.emit("direct_skipped", reason=solved_by or reason or "direct_disabled",
                                           stage="parallel_v4" if solved_by == "parallel_v4" else "mission")
                learning_recorder.emit(
                    "mission_outcome", success=bool(success), reason=reason, solved_by=solved_by,
                    final_replay_valid=bool(record["final_replay"] is not None and record["final_replay"].valid),
                    lane_failure_policy_applied=record["lane_failure_policy_applied"],
                )
            return V5PlanResult(
                success, reason, trajectory if success else None, record["stitched"], record["final_replay"],
                record["timed_reference"], record["approach_region"], record["transit"], record["lane"],
                record["lane_refinement"], record["parking_start"], record["direct"], record["fallback"],
                record["parking_refinement"], record["parallel"], solved_by,
                time.perf_counter() - begun, dict(timings),
                config.direct.random_seed, record["lane_failure_policy_applied"], "v5", record["parking_map"],
                record["parallel_staged"], record["start_recovery"],
            )

        invalid = checker.state_invalid_reason(start, geometry)
        if invalid:
            return finish(False, f"invalid_start: {invalid}", "")
        if goal.evaluate(start, steering=initial_steering, arrival_direction=start_direction, stopped=True,
                         collision_checker=checker).parking_region_reached:
            empty = MissionTrajectory((start,), (), (), (), float(initial_steering), ())
            return self._complete(start, goal, [StageSegment("preflight", "preflight", empty, start_direction)],
                                  start_direction, initial_distance_since_switch, record, timings, finish, "preflight")

        # Parallel parking needs the V4 search/connector coupling: the final
        # manoeuvre is attempted from promising expanded states while the
        # route search continues.  Running V5's lane and direct stages one
        # after another loses those states and was the root cause of M4/M5.
        parallel_enabled = (
            stages.enable_v4_parallel_policy
            and stages.enable_lane_stage
            and stages.enable_direct_connector
            and stages.enable_hybrid_astar_fallback
            and is_parallel_target(self.circulation)
        )
        if parallel_enabled and not cancelled():
            # Learning capture records one direct opportunity per mission, so a
            # captured or seed-ordered parallel mission keeps the coupled-only policy.
            then_staged = (stages.parallel_policy == "coupled_then_staged"
                           and learning_recorder is None and seed_orderer is None)
            clock = time.perf_counter()
            parallel = run_parallel_policy(
                start, goal, geometry, checker, self.circulation, config,
                initial_steering=initial_steering,
                initial_distance_since_switch=initial_distance_since_switch,
                remaining_seconds=max(0.1, deadline - time.perf_counter()),
                cancel_requested=cancel_requested,
                progress_callback=progress_callback,
                # Same budget split as the coupled policy alone; only its wall limit shrinks.
                **({"wall_seconds": stages.parallel_coupled_seconds} if then_staged else {}),
            )
            record["parallel"] = parallel
            timings["parallel_v4"] = time.perf_counter() - clock
            if not parallel.success and then_staged and not cancelled():
                clock = time.perf_counter()
                staged = self._staged_parallel_attempt(
                    start, requested_goal, initial_steering, initial_distance_since_switch, deadline,
                    cancel_requested, progress_callback,
                )
                timings["parallel_staged"] = time.perf_counter() - clock
                if staged is not None and staged.success:
                    return replace(
                        staged, solved_by=f"parallel_staged:{staged.solved_by}", parallel=parallel,
                        runtime_seconds=time.perf_counter() - begun,
                        stage_seconds={**timings, **staged.stage_seconds},
                    )
                record["parallel_staged"] = staged
                staged_reason = staged.failure_reason if staged is not None else "no_time_left"
                return finish(False, f"parallel_v4_failed:{parallel.failure_reason};staged:{staged_reason}",
                              "parallel_v4")
            if not parallel.success:
                return finish(False, f"parallel_v4_failed:{parallel.failure_reason}", "parallel_v4")
            # Rebuild the stored states with V5's authoritative replay.  The
            # native V4 trajectory carries states integrated in a different
            # partition, which accumulates a few nanometres of harmless drift
            # over a 200+ m path and would trip V5's exact state comparison.
            replay = replay_control_segment(
                start, parallel.trajectory, geometry, checker, limits,
                initial_distance_since_switch=initial_distance_since_switch,
                compare_states=False,
            )
            if replay is None or not replay.valid:
                reason = "minimum_switch_distance_not_met" if replay is None else replay.conflict.reason
                return finish(False, f"parallel_v4_replay_failed:{reason}", "parallel_v4")
            trajectory = replace(parallel.trajectory, states=tuple(replay.states))
            record["parking_start"] = ParkingStart(
                start, float(initial_steering), start_direction,
                initial_distance_since_switch, "mission_start",
            )
            segment = StageSegment("parallel", "parallel_v4", trajectory, start_direction)
            return self._complete(
                start, goal, [segment], start_direction, initial_distance_since_switch,
                record, timings, finish, "parallel_v4",
            )

        # Transit map and approach region (map geometry only).
        clock = time.perf_counter()
        use_lane = stages.enable_lane_stage
        if use_lane and config.lane.restrict_to_circulation:
            transit = build_transit_checker(checker, self.circulation, start, geometry,
                                            block_target=config.lane.block_target_bay)
        else:
            transit = TransitMap(checker, (), (), 0.0)
        record["transit"] = transit
        # Parking stages see every space except the target neighbourhood as
        # blocked, so no parking manoeuvre crosses unrelated bay rows.
        parking_checker = checker
        radius = self._final_manoeuvre_radius()
        if radius is not None and self.circulation is not None:
            parking_map = build_transit_checker(checker, self.circulation, start, geometry, block_target=False,
                                                exempt_radius_m=radius)
            record["parking_map"] = parking_map
            parking_checker = parking_map.checker
        region = None
        if use_lane or stages.enable_direct_connector:
            region = build_approach_region(goal, geometry, parking_checker, transit.checker, config.approach, limits,
                                           section_steering=config.direct.section_steering)
        record["approach_region"] = region
        timings["approach_region"] = time.perf_counter() - clock
        if learning_recorder is not None:
            learning_recorder.emit("stage_maps", transit_checker=transit.checker, parking_checker=parking_checker)

        segments: list[StageSegment] = []
        parking = ParkingStart(start, float(initial_steering), start_direction, initial_distance_since_switch,
                               "mission_start")
        if use_lane and not cancelled():
            # The lane normally starts at the mission start; after a start
            # recovery it starts where the recovery manoeuvre ended.
            lane_start, lane_steering, lane_direction = start, float(initial_steering), start_direction
            lane_distance = initial_distance_since_switch
            lane_clock = time.perf_counter()
            lane = run_lane_stage(lane_start, lane_steering, lane_distance, transit.checker, region,
                                  geometry, config.lane, limits, deadline=deadline, cancel_requested=cancel_requested)
            if (not lane.success and stages.start_recovery != "off"
                    and lane.failure_reason in RECOVERABLE_LANE_FAILURES and not cancelled()):
                timings["lane"] = time.perf_counter() - lane_clock
                clock = time.perf_counter()
                recovery = run_start_recovery(
                    start, initial_steering, initial_distance_since_switch, checker, transit.checker, region,
                    geometry, config.lane, limits,
                    allow_empty_spaces=stages.start_recovery == "aisles_then_empty_spaces",
                    deadline=deadline, time_limit_seconds=stages.start_recovery_seconds,
                    maximum_expansions=stages.start_recovery_maximum_expansions,
                    cancel_requested=cancel_requested,
                )
                record["start_recovery"] = recovery
                timings["start_recovery"] = time.perf_counter() - clock
                recovery_checker = transit.checker if recovery.tier == "aisles" else checker
                if recovery.success:
                    replay = self._replay(start, recovery.trajectory, recovery_checker, initial_distance_since_switch)
                    if replay is not None and replay.valid:
                        recovery_segment = StageSegment("recovery", "start_recovery", recovery.trajectory,
                                                        start_direction)
                        lane_start, lane_steering = recovery_segment.end_state, recovery_segment.end_steering
                        lane_direction = recovery_segment.end_direction
                        lane_distance = distance_since_switch(
                            recovery.trajectory, start_direction, initial_distance_since_switch,
                            limits.minimum_direction_switch_distance,
                        )
                        clock = time.perf_counter()
                        lane = run_lane_stage(lane_start, lane_steering, lane_distance, transit.checker, region,
                                              geometry, config.lane, limits, deadline=deadline,
                                              cancel_requested=cancel_requested)
                        timings["lane_after_recovery"] = time.perf_counter() - clock
                        if lane.success:
                            segments.append(recovery_segment)
            if lane.success:
                replay = self._replay(lane_start, lane.trajectory, transit.checker, lane_distance)
                if replay is None or not replay.valid:
                    lane = replace(lane, success=False, trajectory=None,
                                   failure_reason="lane_replay_failed" if replay is None else
                                   f"lane_replay_failed:{replay.conflict.reason}")
                    segments.clear()
            record["lane"] = lane
            timings.setdefault("lane", time.perf_counter() - lane_clock)
            if lane.success:
                trajectory = lane.trajectory
                if stages.enable_steering_refinement and config.refinement.refine_lane_segment and trajectory.steering:
                    clock = time.perf_counter()

                    def accept_lane(candidate):
                        result = self._replay(lane_start, candidate, transit.checker, lane_distance)
                        if result is None or not result.valid:
                            return False, "replay" if result is None else result.conflict.reason
                        if not region.contains(candidate.states[-1]):
                            return False, "handoff_left_approach_region"
                        return True, ""

                    trajectory, record["lane_refinement"] = refine_segment(
                        trajectory, lane_direction, geometry, limits, config.refinement, accept_lane,
                    )
                    timings["lane_refinement"] = time.perf_counter() - clock
                    if trajectory is not lane.trajectory:
                        record["lane"] = lane = replace(
                            lane, trajectory=trajectory, match=region.match(trajectory.states[-1]),
                            search_trajectory=lane.trajectory,
                        )
                segment = StageSegment("lane", "lane", trajectory, lane_direction)
                segments.append(segment)
                parking = ParkingStart(
                    segment.end_state, segment.end_steering, segment.end_direction,
                    distance_since_switch(trajectory, lane_direction, lane_distance,
                                          limits.minimum_direction_switch_distance),
                    "lane_handoff",
                )
            elif stages.lane_failure_policy == "fail":
                return finish(False, f"lane_stage_failed:{lane.failure_reason}", "")
            else:
                record["lane_failure_policy_applied"] = True
        record["parking_start"] = parking
        if cancelled():
            return finish(False, "cancelled", "")

        parking_segment = None
        solved_by = ""
        if stages.enable_direct_connector:
            clock = time.perf_counter()
            direct_entered = True

            def validate(manoeuvre) -> DirectVerdict:
                return validate_direct_manoeuvre(
                    manoeuvre, start=parking.state, initial_distance_since_switch=parking.distance_since_switch,
                    goal=goal, geometry=geometry, checker=parking_checker, direct_config=config.direct,
                    limits=limits, cancel_requested=cancel_requested,
                )

            if learning_recorder is not None:
                learning_recorder.emit(
                    "opportunity", opportunity_id="direct:0", stage="direct", source=parking.source,
                    start=parking.state, start_steering=parking.steering, start_direction=parking.direction,
                    initial_distance_since_switch=parking.distance_since_switch, goal=goal, geometry=geometry,
                    checker=parking_checker, direct_config=config.direct, limits=limits,
                    remaining_seconds=max(0.0, min(deadline - time.perf_counter(), config.direct.time_budget_seconds)),
                )

            direct_deadline = min(deadline, time.perf_counter() + config.direct.time_budget_seconds)
            longer_seconds = config.direct.longer_families_seconds if config.direct.longer_families else 0.0
            direct = search_direct_manoeuvres(
                parking.state, parking.steering, parking.direction, goal, geometry, parking_checker, config.direct,
                limits,
                exits=region.direct_exits if region is not None else (),
                seed_cache=self.seed_cache if config.direct.use_seed_cache else None,
                deadline=direct_deadline - longer_seconds,
                validate=validate, cancel_requested=cancel_requested,
                **({"seed_orderer": seed_orderer} if seed_orderer is not None else {}),
                **({"learning_recorder": learning_recorder, "opportunity_id": "direct:0"}
                   if learning_recorder is not None else {}),
            )
            if direct.accepted is None and config.direct.longer_families and not cancelled():
                # Only now: searched together with the shorter families, a
                # longer manoeuvre is often accepted first and adds shuffling.
                direct = search_direct_manoeuvres(
                    parking.state, parking.steering, parking.direction, goal, geometry, parking_checker,
                    replace(config.direct, families=config.direct.longer_families), limits,
                    exits=region.direct_exits if region is not None else (),
                    seed_cache=self.seed_cache if config.direct.use_seed_cache else None,
                    deadline=direct_deadline, validate=validate, cancel_requested=cancel_requested,
                )
            record["direct"] = direct
            timings["direct"] = time.perf_counter() - clock
            if direct.accepted is not None:
                accepted = direct.accepted
                parking_segment = StageSegment("direct", f"direct:{accepted.family}", accepted.manoeuvre.trajectory,
                                               parking.direction)
                solved_by = f"direct:{accepted.family}"
        if cancelled():
            return finish(False, "cancelled", "")
        if parking_segment is None and stages.enable_hybrid_astar_fallback:
            clock = time.perf_counter()
            fallback = run_fallback(
                parking.state, parking.steering, parking.distance_since_switch, goal, geometry, parking_checker,
                config.fallback, limits, deadline=deadline, cancel_requested=cancel_requested,
                progress_callback=progress_callback,
            )
            record["fallback"] = fallback
            timings["fallback"] = time.perf_counter() - clock
            if fallback.success:
                parking_segment = StageSegment("fallback", "fallback", fallback.trajectory, parking.direction)
                solved_by = "fallback_restart" if fallback.restart_success else "fallback"
        if parking_segment is None:
            reasons = []
            if record["lane"] is not None and not record["lane"].success:
                reasons.append(f"lane:{record['lane'].failure_reason}")
            if record["direct"] is not None:
                reasons.append(f"direct:{record['direct'].stop_reason}")
            if record["fallback"] is not None:
                reasons.append(f"fallback:{record['fallback'].failure_reason}")
            if not stages.enable_direct_connector and not stages.enable_hybrid_astar_fallback:
                reasons.append("no_parking_stage_enabled")
            if segments:
                try:
                    record["stitched"] = stitch(segments, start_direction)
                except StitchingError:
                    pass
            return finish(False, "no_parking_solution;" + ";".join(reasons), "")

        if stages.enable_steering_refinement and config.refinement.refine_parking_segments:
            clock = time.perf_counter()

            def accept_parking(candidate):
                result = self._replay(parking.state, candidate, parking_checker, parking.distance_since_switch)
                if result is None or not result.valid:
                    return False, "replay" if result is None else result.conflict.reason
                terminal = goal.evaluate(result.states[-1], steering=candidate.steering[-1],
                                         arrival_direction=candidate.directions[-1], stopped=True,
                                         collision_checker=parking_checker)
                return (True, "") if terminal.parking_region_reached else (False, "terminal")

            refined, record["parking_refinement"] = refine_segment(
                parking_segment.trajectory, parking.direction, geometry, limits, config.refinement, accept_parking,
            )
            parking_segment = replace(parking_segment, trajectory=refined)
            timings["parking_refinement"] = time.perf_counter() - clock
        segments.append(parking_segment)
        prefix = "lane+" if record["lane"] is not None and record["lane"].success else ""
        if segments and segments[0].stage == "recovery":
            prefix = "recovery+" + prefix
        result = self._complete(start, goal, segments, start_direction, initial_distance_since_switch, record,
                                timings, finish, prefix + solved_by)
        if result.success and record["direct"] is not None and record["direct"].accepted is not None:
            accepted = record["direct"].accepted
            self.seed_cache.add(accepted.family, accepted.manoeuvre.parameters)
        return result

    def _staged_parallel_attempt(self, start, goal, initial_steering, initial_distance_since_switch, deadline,
                                 cancel_requested, progress_callback) -> V5PlanResult | None:
        """Plan a parallel bay with the ordinary lane + direct stages in the remaining budget.

        Uses the approach's parallel S-exit templates.  It runs only after the
        coupled V4 policy failed, so the Hybrid A* fallback and planning from
        the start after a lane failure are not repeated here.  The returned
        result carries its own authoritative final replay.
        """

        config = self.configuration
        stages = config.stages
        budget = deadline - time.perf_counter()
        if budget <= 0.0:
            return None
        approach = replace(
            config.approach,
            s_counter_lengths_wheelbases=config.approach.parallel_s_counter_lengths_wheelbases,
            s_counter_steering_deg=config.approach.parallel_s_counter_steering_deg,
        )
        staged_config = replace(
            config, approach=approach,
            stages=replace(
                stages, enable_v4_parallel_policy=False, enable_hybrid_astar_fallback=False,
                lane_failure_policy="fail", total_seconds=budget, parallel_policy="coupled",
            ),
        )
        planner = V5MissionPlanner(self.geometry, self.collision_checker, configuration=staged_config,
                                   circulation=self.circulation, seed_cache=self.seed_cache)
        return planner.plan(start, goal, initial_steering=initial_steering,
                            initial_distance_since_switch=initial_distance_since_switch,
                            cancel_requested=cancel_requested, progress_callback=progress_callback)

    def _complete(self, start, goal, segments, start_direction, initial_distance, record, timings, finish, solved_by):
        config = self.configuration
        clock = time.perf_counter()
        try:
            stitched = stitch(segments, start_direction)
        except StitchingError as error:
            return finish(False, f"stitching_failed:{error}", solved_by)
        record["stitched"] = stitched
        timed = None
        if config.stages.enable_time_parameterization:
            timed = time_parameterize(stitched.trajectory, self.geometry, config.timing,
                                      start_direction=start_direction, interval_labels=stitched.interval_labels)
        record["timed_reference"] = timed
        # A start-recovery prefix may use empty spaces; the transit and parking
        # restrictions apply from its end (the whole mission is still replayed).
        restricted_from = segments[0].interval_count if segments[0].stage == "recovery" else 0
        final = final_mission_replay(
            start, stitched, goal, self.geometry, self.collision_checker, config.replay,
            restricted_from_interval=restricted_from,
            initial_distance_since_switch=initial_distance, timed_reference=timed,
            timing=config.timing if timed is not None else None,
            minimum_clearance_contract=config.direct.minimum_clearance_m,
            transit_checker=(
                record["transit"].checker
                if record["transit"] is not None and record["transit"].blocked_space_ids else None
            ),
            parking_checker=(
                record["parking_map"].checker
                if record["parking_map"] is not None and record["parking_map"].blocked_space_ids else None
            ),
        )
        record["final_replay"] = final
        timings["stitch_timing_replay"] = time.perf_counter() - clock
        if not final.valid:
            return finish(False, f"final_replay_failed:{final.reason}", solved_by)
        return finish(True, "", solved_by, stitched.trajectory)


__all__ = ["ParkingStart", "V5MissionPlanner", "V5PlanResult", "validate_direct_manoeuvre"]
