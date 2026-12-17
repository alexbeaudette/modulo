"""V5 planner adapter: lanelet2 map reading, robot geometry, scaling, references.

ROS-independent; run with ``python3 -m pytest src/planning/truck_trailer_hybrid_astar/planner/test -q`` after
sourcing the workspace (planner and planner_core installed).
"""

import math
import xml.etree.ElementTree as ElementTree
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from planner.lanelet2_map import FREE, OCCUPIED, load_lanelet2_map, parse_lanelet2_osm, rasterize
from planner.v5_adapter import (
    PARAMETER_DEFAULTS,
    GoalPose,
    RobotGeometry,
    RobotV5Planner,
    SignedHitchGeometry,
    ReferenceSample,
    SegmentProgress,
    StartState,
    V5RobotSettings,
    build_segments,
    collisions_ahead,
    footprint_point_counts,
    goal_error,
    path_deviation,
    predicted_states,
    robot_from_parameters,
    robot_v5_config,
    segment_progress,
    stop_reference,
    stopped_action,
)
from planner_core.common import PlannerState, propagate_steering, trailer_rear_axle_position
from planner_core.v4.mission import DirectedParkingGoalRegion
from planner_core.v5 import AnyGearGoalRegion
from planner_core.v5.goals import parking_targets

from yard_fixture import lab_yard_osm

AISLE = 4.5
BAY_DEPTH = 4.2


def _map(**kwargs):
    return parse_lanelet2_osm(ElementTree.fromstring(lab_yard_osm(**kwargs)))


def _cell(raster, x, y):
    return raster.data[int((y - raster.origin_y) / raster.resolution), int((x - raster.origin_x) / raster.resolution)]


def test_lanelet2_parking_spaces_and_tags():
    yard = _map(occupied=("1003",), parallel_bay=True)
    assert len(yard.drivable) == 1
    bays = {space.space_id: space for space in yard.parking_spaces}
    assert len(bays) == 10
    xs, ys = zip(*bays["1001"].polygon)
    assert max(xs) - min(xs) == pytest.approx(1.1)          # width tag
    assert max(ys) - min(ys) == pytest.approx(BAY_DEPTH)    # centreline length
    assert bays["1003"].occupied and not bays["1001"].occupied
    assert bays["2001"].parking_type == "parallel"
    assert yard.space_containing(10.55, AISLE + 1.0).space_id == "1001"


def test_lanelet2_requires_local_coordinates():
    osm = ElementTree.fromstring('<osm><node id="1" lat="0" lon="0"/></osm>')
    with pytest.raises(ValueError, match="local_x"):
        parse_lanelet2_osm(osm)


def test_raster_free_space_bays_and_occupancy():
    raster = rasterize(_map(occupied=("1003",)), 0.05, occupied_space_ids=("1005",))
    assert _cell(raster, 5.0, 2.0) == FREE                       # aisle
    assert _cell(raster, 5.0, AISLE + 1.0) == OCCUPIED           # beside the bays: outside the lot
    assert _cell(raster, 10.55, AISLE + 2.0) == FREE             # empty bay 1001
    assert _cell(raster, 10.0 + 2.5 * 1.1, AISLE + 2.0) == OCCUPIED   # bay 1003 tagged occupied
    assert _cell(raster, 10.0 + 4.5 * 1.1, AISLE + 2.0) == OCCUPIED   # bay 1005 occupied by parameter
    with pytest.raises(ValueError, match="not in the map"):
        rasterize(_map(), 0.05, occupied_space_ids=("999",))


def test_signed_hitch_geometry_accepts_rear_hitch_only_nonzero():
    geometry = RobotGeometry().planner_geometry()
    assert isinstance(geometry, SignedHitchGeometry)
    assert geometry.hitch_offset == pytest.approx(-0.28)
    with pytest.raises(ValueError):
        replace(geometry, hitch_offset=0.0)
    with pytest.raises(ValueError):
        replace(geometry, truck_width=-1.0)


def test_rear_hitch_kinematics_match_rigid_body_model():
    """planner_core propagation with hitch_offset=-L1c is the hitch-behind robot.

    Independent rigid-body truth (the MPC's convention): hitch L1c behind the
    truck rear axle, psi2_dot = (v sin(g) - w L1c cos(g)) / L2.
    """

    robot = RobotGeometry()
    geometry = robot.planner_geometry()
    steering, distance = math.radians(20.0), 1.5
    state = PlannerState(0.0, 0.0, 0.0, math.radians(-10.0), False)
    planned = state
    for _ in range(150):
        planned = propagate_steering(planned, steering, distance / 150, geometry)
    x1, y1, p1, p2 = 0.0, 0.0, 0.0, math.radians(-10.0)
    steps = 200_000
    ds = distance / steps
    for _ in range(steps):
        w = math.tan(steering) / robot.truck_wheelbase
        g = p1 - p2
        p2 += (math.sin(g) - w * robot.hitch_behind_rear_axle * math.cos(g)) / robot.trailer_wheelbase * ds
        x1 += math.cos(p1) * ds
        y1 += math.sin(p1) * ds
        p1 += w * ds
    assert planned.x1 == pytest.approx(x1, abs=1e-4)
    assert planned.y1 == pytest.approx(y1, abs=1e-4)
    assert planned.psi2 == pytest.approx(p2, abs=1e-4)
    x2, y2 = trailer_rear_axle_position(planned, geometry)
    hitch = (planned.x1 - 0.28 * math.cos(planned.psi1), planned.y1 - 0.28 * math.sin(planned.psi1))
    assert math.hypot(x2 - hitch[0], y2 - hitch[1]) == pytest.approx(robot.trailer_wheelbase)


def test_v5_config_uses_robot_limits_in_scaled_units():
    settings = V5RobotSettings()
    scale = 2.75 / 8.0
    config = robot_v5_config(settings, scale)
    assert config.replay.maximum_steering == pytest.approx(math.radians(21.0))
    assert max(abs(v) for v in config.lane.steering_targets) == pytest.approx(math.radians(21.0))
    assert max(abs(v) for v in config.fallback.search.steering_targets) <= math.radians(21.0) + 1e-12
    assert max(config.approach.out_turn_steering_deg) == pytest.approx(21.0)
    assert config.timing.maximum_forward_speed_mps * scale == pytest.approx(0.3)
    assert config.replay.maximum_articulation == pytest.approx(math.radians(68.75))


def test_v5_replans_from_high_articulation_without_relaxing_the_next_plan():
    planner = RobotV5Planner(_map(aisle_width=20., bay_count=0))
    start = StartState(10., 10., 0., math.radians(74.5))
    plan = planner.plan(start, GoalPose(18., 10., 0.))
    assert plan.success, plan.failure_reason
    assert max(abs(state.gamma) for state in plan.states) <= start.hitch_angle + 1e-9
    assert planner.verify_real_world(plan.states) == ""
    assert planner.configuration.replay.maximum_articulation == pytest.approx(math.radians(68.75))
    over = planner.start_state(replace(start, hitch_angle=math.radians(81)))
    assert planner.verify_real_world([over]) == "articulation_exceeded_at_0"


def test_v5_search_settings_reach_the_v5_config():
    scale = 2.75 / 8.0
    config = robot_v5_config(V5RobotSettings(), scale)
    assert config.stages.total_seconds == 180.0
    assert config.fallback.search.time_limit_seconds == 150.0
    assert config.fallback.search.maximum_expansions == 500_000
    assert not config.stages.enable_lane_stage
    assert config.direct.samples_per_section == 12
    assert config.direct.residual_step_m * scale == pytest.approx(0.35)
    assert config.direct.exit_rs_steering_deg == (21.0, 15.0)
    assert config.direct.longer_families == ("RFR", "FRF") and config.direct.longer_families_seconds == 60.0
    assert robot_v5_config(V5RobotSettings(direct_three_gear_s=0.0), scale).direct.longer_families == ()


def test_fallback_search_limits_from_parameters():
    _, settings = robot_from_parameters({"fallback_time_budget_s": 7.5, "fallback_expansions": 12345})
    search = robot_v5_config(settings, 2.82 / 8.0).fallback.search
    assert search.time_limit_seconds == 7.5 and search.maximum_expansions == 12345
    for key, value in (("fallback_time_budget_s", float("nan")), ("fallback_time_budget_s", 0.),
                       ("fallback_expansions", -1), ("fallback_expansions", 1.5)):
        with pytest.raises(ValueError, match=key):
            robot_from_parameters({key: value})


def test_lab_t_map_turn_right_then_reverse_into_the_left_arm():
    """The default map: from the bottom of the T, forward into the right arm, then back into the left one."""

    osm = Path(__file__).resolve().parents[5] / "maps" / "lab_T_map_oct_21" / "lanelet2_map.osm"
    planner = RobotV5Planner(load_lanelet2_map(str(osm)))
    goal = GoalPose(7.0, 6.5, -math.pi / 2)
    plan = planner.plan(StartState(3.2, -0.3, 0.0), goal)
    assert plan.success, plan.failure_reason
    assert "".join("F" if segment[0].velocity_mps > 0 else "R" for segment in plan.segments) == "FR"
    end = plan.segments[-1][-1]
    assert math.hypot(end.trailer_x - goal.x, end.trailer_y - goal.y) < 0.3
    assert planner.verify_real_world(plan.states) == ""


def test_parameter_file_matches_defaults():
    import yaml

    path = Path(__file__).resolve().parents[1] / "config" / "v5_planner.param.yaml"
    values = yaml.safe_load(path.read_text())["/**"]["ros__parameters"]
    assert set(PARAMETER_DEFAULTS) <= set(values)
    assert robot_from_parameters(values) == robot_from_parameters({})


def test_arrival_direction_parameter():
    assert robot_from_parameters({})[1].arrival_direction == 0          # either gear by default
    assert robot_from_parameters({"arrival_direction": "Forward"})[1].arrival_direction == 1
    assert robot_from_parameters({"arrival_direction": "reverse"})[1].arrival_direction == -1
    with pytest.raises(ValueError, match="arrival_direction"):
        robot_from_parameters({"arrival_direction": "backwards"})


def test_any_gear_goal_accepts_either_final_gear():
    planner = RobotV5Planner(_map())
    parked = planner.goal_state(GoalPose(15.0, AISLE / 2, 0.0), -1)
    nominal = replace(parked, x1=parked.x1 / planner.scale, y1=parked.y1 / planner.scale)
    any_gear = AnyGearGoalRegion(nominal, planner.geometry, -1)
    directed = DirectedParkingGoalRegion(nominal, planner.geometry, -1)

    def reached(goal, gear):
        return goal.evaluate(nominal, steering=0.0, arrival_direction=gear, stopped=True,
                             collision_checker=planner.checker).parking_region_reached

    assert reached(any_gear, 1) and reached(any_gear, -1)
    assert reached(directed, -1) and not reached(directed, 1)
    targets = parking_targets(any_gear)
    assert [target.arrival_direction for target in targets] == [-1, 1]      # requested gear first
    assert {target.state for target in targets} == {replace(nominal, reverse=False)}


def _straight(x0, distance, direction, geometry, step=0.1):
    states = []
    for index in range(int(round(distance / step)) + 1):
        states.append(PlannerState(x0 + direction * index * step, 0.0, 0.0, 0.0, direction < 0))
    return states


def test_segments_split_at_gear_changes_and_merge_steer_in_place():
    geometry = RobotGeometry().planner_geometry()
    forward = _straight(0.0, 2.0, 1, geometry)
    reverse = _straight(2.0, 1.0, -1, geometry)[1:]
    states = forward + [forward[-1]] + reverse          # duplicate = steer in place at the cusp
    directions = [1] + [1] * (len(forward) - 1) + [-1] + [-1] * len(reverse)
    velocity = [0.0] + [0.2] * (len(forward) - 2) + [0.0, 0.0] + [-0.2] * (len(reverse) - 1) + [0.0]
    segments = build_segments(states, directions, velocity, geometry, minimum_speed_mps=0.1, maximum_speed_mps=0.3)
    assert len(segments) == 2
    first, second = segments
    assert all(s.velocity_mps > 0 for s in first[:-1]) and first[-1].velocity_mps == 0.0
    assert all(s.velocity_mps < 0 for s in second[:-1]) and second[-1].velocity_mps == 0.0
    assert min(abs(s.velocity_mps) for s in first[:-1]) >= 0.1
    assert (first[-1].trailer_x, first[-1].trailer_y) == (second[0].trailer_x, second[0].trailer_y)
    for segment in segments:
        steps = np.hypot(np.diff([s.trailer_x for s in segment]), np.diff([s.trailer_y for s in segment]))
        assert np.all(steps > 1e-6)


def test_end_to_end_reverse_parking_plan():
    yard = _map()
    planner = RobotV5Planner(yard)
    bay = yard.space("1005")
    centre_x = sum(x for x, _ in bay.polygon) / len(bay.polygon)
    goal = GoalPose(centre_x, AISLE + BAY_DEPTH - 0.1 - 0.51 - 0.05, -math.pi / 2)
    plan = planner.plan(StartState(4.0, AISLE / 2, 0.0), goal)
    assert plan.success, plan.failure_reason
    assert plan.target_space_id == "1005"
    assert plan.segments[-1][0].velocity_mps < 0          # backs into the bay (the only way to face out)
    assert plan.arrival_direction == -1
    end = plan.segments[-1][-1]
    assert math.hypot(end.trailer_x - goal.x, end.trailer_y - goal.y) < 0.3
    assert abs(math.remainder(end.trailer_yaw - goal.yaw, 2 * math.pi)) <= math.radians(3.0) + 1e-9
    assert planner.verify_real_world(plan.states) == ""
    # Scaled plan maps back exactly: the stored V5 states times the scale.
    scaled = plan.result.trajectory.states[-1]
    assert plan.states[-1].x1 == pytest.approx(scaled.x1 * planner.scale)


def test_end_to_end_parallel_bay_plan():
    yard = _map(parallel_bay=True, parallel_bay_span=(12.0, 21.0))
    planner = RobotV5Planner(yard)
    plan = planner.plan(StartState(4.0, AISLE / 2, 0.0), GoalPose(15.0, -0.8, 0.0))
    assert plan.success, plan.failure_reason
    assert plan.target_space_id == "2001"
    end = plan.segments[-1][-1]
    assert yard.space("2001").contains(end.trailer_x, end.trailer_y)
    assert planner.verify_real_world(plan.states) == ""


def test_end_to_end_goal_at_a_dead_end_is_driven_into():
    """Little room past the goal: V5 drives straight in instead of overshooting and backing up."""

    planner = RobotV5Planner(_map())
    robot = planner.robot
    nose = robot.trailer_wheelbase + robot.hitch_behind_rear_axle + robot.truck_wheelbase + robot.truck_front_overhang
    goal = GoalPose(30.0 - 0.3 - nose, AISLE / 2, 0.0)     # truck nose 0.2 m (+ margin) short of the end wall
    plan = planner.plan(StartState(4.0, AISLE / 2, 0.0), goal)
    assert plan.success, plan.failure_reason
    assert plan.arrival_direction == 1 and plan.segments[-1][0].velocity_mps > 0
    end = plan.segments[-1][-1]
    assert math.hypot(end.trailer_x - goal.x, end.trailer_y - goal.y) < 0.3
    assert planner.verify_real_world(plan.states) == ""


def _line_segment(length, direction=1, step=0.05):
    """Trailer points along +x; sample order = travel order (reverse runs -x)."""
    count = int(round(length / step)) + 1
    return tuple(
        ReferenceSample(0.0, 0.0, 0.0, direction * k * step, 0.0, 0.0, 0.0 if k == count - 1 else 0.2 * direction)
        for k in range(count)
    )


def test_segment_progress_is_measured_along_the_end_tangent():
    forward = _line_segment(2.0)
    beside = segment_progress(forward, 1.98, 0.30)       # level with the end, 0.30 m to the side
    assert beside.along_to_end_m == pytest.approx(0.02)
    assert beside.to_end_m == pytest.approx(math.hypot(0.02, 0.30))
    assert segment_progress(forward, 2.10, 0.0).along_to_end_m == pytest.approx(-0.10)   # overshoot
    reverse = _line_segment(2.0, direction=-1)
    assert segment_progress(reverse, -1.5, 0.0).along_to_end_m == pytest.approx(0.5)


def test_stopped_action_advances_finishes_or_replans():
    def action(progress, last=False, stalled=False, goal_ok=True):
        return stopped_action(progress, last_segment=last, arrival_tolerance_m=0.3, stalled=stalled,
                              goal_within_tolerance=goal_ok)

    near_end = SegmentProgress(to_end_m=0.05, to_start_m=2.0, along_to_end_m=0.02)
    level_but_beside = SegmentProgress(to_end_m=0.40, to_start_m=2.0, along_to_end_m=0.01)
    short_of_end = SegmentProgress(to_end_m=1.0, to_start_m=1.0 + 1e-3, along_to_end_m=1.0)
    at_start_of_short_segment = SegmentProgress(to_end_m=0.2, to_start_m=0.0, along_to_end_m=0.2)
    assert action(near_end) == "advance"
    assert action(level_but_beside) == "segment_missed"
    assert action(near_end, last=True) == "goal_reached"
    assert action(near_end, last=True, goal_ok=False) == "goal_missed"
    assert action(level_but_beside, last=True, goal_ok=False) == "goal_missed"
    assert action(short_of_end) == "wait"
    assert action(short_of_end, stalled=True) == "stalled"
    assert action(at_start_of_short_segment) == "wait"


def test_path_deviation_is_the_trailer_offset_from_its_path():
    segment = _line_segment(2.0)
    assert path_deviation(segment, 1.0, -0.4) == pytest.approx(0.4)
    assert path_deviation(segment, 1.03, 0.0) == pytest.approx(0.0)                # between samples
    assert path_deviation(segment, 2.5, 0.0) == pytest.approx(0.5)                 # past the end counts too


def test_collision_look_ahead_finds_the_first_map_and_lidar_hits():
    planner = RobotV5Planner(_map())                  # lot 0..30 m along x, 4.5 m wide
    geometry = planner.real_geometry
    nose = geometry.truck_wheelbase + geometry.truck_front_overhang + geometry.collision_margin
    start = planner.start_state(StartState(30.0 - nose - 0.5, AISLE / 2, 0.0))     # 0.5 m short of the end wall
    ahead = predicted_states(start, 0.0, 1.0, geometry)
    assert len(ahead) == 21 and ahead[-1].x1 == pytest.approx(start.x1 + 1.0)
    behind = predicted_states(start, math.radians(20.0), -0.3, geometry)
    assert behind[-1].x1 < start.x1 and behind[-1].psi1 < 0.0          # reversing with left lock turns right
    hits = collisions_ahead(ahead, geometry, planner.real_checker)
    assert set(hits) == {"map"} and hits["map"][1] == "truck"
    assert 0.45 <= hits["map"][0] <= 0.55                               # the grid is 5 cm
    assert collisions_ahead(ahead[:5], geometry, planner.real_checker) == {}    # 0.2 m ahead: clear
    box = np.array([[start.x1 + nose + 0.3 + dx, AISLE / 2 + dy] for dx in (0.0, 0.02) for dy in (0.0, 0.02)])
    assert footprint_point_counts(start, geometry, box) == (0, 0)
    hits = collisions_ahead(ahead, geometry, None, box)
    assert set(hits) == {"lidar"} and hits["lidar"][1] == "truck" and hits["lidar"][0] == pytest.approx(0.3, abs=0.06)
    assert collisions_ahead(ahead, geometry, None, box, min_points=5) == {}     # 4 points are not enough


def test_stop_reference_ends_at_the_trailer_with_zero_speed():
    reverse = _line_segment(2.0, direction=-1)
    stop = stop_reference(reverse, -1.02, 0.3)
    assert len(stop) >= 2 and stop[-1].velocity_mps == 0.0
    assert all(s.velocity_mps < 0.0 for s in stop[:-1])                           # still the segment's gear
    assert stop[-1].trailer_x == pytest.approx(-1.0)                               # nearest trailer sample
    assert stop_reference(reverse, 0.0, 0.0)[-1].trailer_x == pytest.approx(-0.05)  # at the start: two samples


def test_goal_error_uses_wrapped_trailer_heading():
    position, yaw = goal_error(GoalPose(1.0, 2.0, math.radians(179.0)), 1.3, 2.4, math.radians(-178.0))
    assert position == pytest.approx(0.5)
    assert math.degrees(yaw) == pytest.approx(3.0)


def test_replan_from_inside_the_goal_region_reports_goal_reached():
    yard = _map()
    planner = RobotV5Planner(yard)
    bay = yard.space("1005")
    centre_x = sum(x for x, _ in bay.polygon) / len(bay.polygon)
    goal = GoalPose(centre_x, AISLE + BAY_DEPTH - 0.1 - 0.51 - 0.05, -math.pi / 2)
    parked = planner.goal_state(goal, -1)
    start = StartState(parked.x1 + 0.03, parked.y1, parked.psi1, 0.0, 0.0, arrived_in_reverse=True)
    plan = planner.plan(start, goal)
    assert plan.success and plan.already_at_goal, plan.summary()
    assert plan.segments == ()
    assert "already inside the goal region" in plan.summary()


def test_entry_yaw_constrains_final_gear_in_both_directions():
    root = ElementTree.fromstring(lab_yard_osm())
    bay = root.find("./way[@id='1001']")
    ElementTree.SubElement(bay, "tag", k="entry_yaw_rad", v=str(math.pi / 2))
    space = parse_lanelet2_osm(root).space("1001")
    assert space.arrival_for_heading(math.pi / 2, 0) == 1
    assert space.arrival_for_heading(-math.pi / 2, 0) == -1
    assert _map().space("1001").arrival_for_heading(0., 0) == 0
    ElementTree.SubElement(bay, "tag", k="arrival_direction", v="forward")
    with pytest.raises(ValueError, match="conflicting"):
        parse_lanelet2_osm(root)
