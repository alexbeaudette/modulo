from math import atan2, hypot, pi

import numpy as np
import pytest

from differential_drive.kinematics import Geometry, Simulation, WheelOdometry, integrate, wrap
from differential_planner.grid import FootprintGrid, Grid, load_map
from differential_planner.planner import plan, plan_footprint, round_corners
from differential_controller.controller import Follower, Parameters, collision_free, collision_source
from vehicle_serial.control import physical_to_wire


def test_physical_wheel_conversions_preserve_curvature_under_rpm_limit():
    geometry = Geometry(track_width=.6, wheel_radius=.1)
    left, right = geometry.rpm(.3, 1.)
    assert left == pytest.approx(0.)
    assert right > 0
    assert geometry.twist(left, right) == pytest.approx((.3, 1.))
    limited = geometry.twist(*geometry.rpm(.8, 2., limit=20.))
    assert limited[1] / limited[0] == pytest.approx(2. / .8)
    assert physical_to_wire(-10., 10.) == (10., -10.)
    assert physical_to_wire(10., 20., swap_wheels=False, left_command_sign=-1.) == (-10., 20.)
    assert integrate((0., 0., 0.), 0., pi / 2) == pytest.approx((0., 0., pi / 2))


def test_alternating_encoder_pairs_do_not_invent_stationary_wheel_velocity():
    odom = WheelOdometry()
    for i in range(4):
        odom.update(0., 0., i * .1)
    assert odom.ready
    odom.update(4., 0., .4)
    assert odom.pose == (0., 0., 0.)
    odom.update(4., -4., .5)
    assert odom.pose == pytest.approx((.04, 0., 0.))
    assert odom.velocity == pytest.approx(.2)
    odom.update(8., -4., .6)
    odom.update(8., -8., .7)
    assert odom.pose == pytest.approx((.08, 0., 0.))
    odom.update(0., 0., .8, position_ok=False)
    assert not odom.ready
    assert odom.pose == pytest.approx((.08, 0., 0.))


def test_encoder_resets_and_disconnects_preserve_pose_and_require_new_baseline():
    odom = WheelOdometry(max_wheel_speed=1.)
    for i in range(4):
        odom.update(100., -100., i * .1)
    assert odom.ready
    odom.update(0., 0., .4)
    odom.update(0., 0., .5)
    assert not odom.ready and odom.pose == (0., 0., 0.)
    for i in range(4):
        odom.update(0., 0., .6 + .1 * i)
    assert odom.ready
    odom.update(10., -10., 2.)
    assert not odom.ready
    assert odom.pose == (0., 0., 0.)


def test_footprint_includes_rotation_sweep_wheels_and_offcentre_axle():
    centered = Geometry()
    offset = Geometry(rear_overhang=.15)
    assert offset.radius > centered.radius
    assert Geometry(track_width=1.5).radius > centered.radius
    grid = Grid(np.zeros((60, 60), bool), .1)
    inflated = grid.inflated(centered.radius + .08)
    assert not inflated.free((.2, 3.))
    assert inflated.free((3., 3.))


def narrow_passage():
    blocked = np.ones((40, 100), bool)
    blocked[13:27, 3:97] = False  # 70 cm physical passage.
    geometry = Geometry(length=.62, width=.39, rear_overhang=.24,
                        track_width=.2, wheel_radius=.08, wheel_width=.09)
    return Grid(blocked, .05, (-.5, -1., 0.)), geometry


def test_rectangle_fits_lengthwise_without_granting_rotation_clearance():
    raw, geometry = narrow_passage()
    footprint = FootprintGrid(raw, geometry, .08)
    start, goal = (1., 0., 0.), (3., 0., 0.)
    assert not raw.inflated(geometry.radius + .08).free(start)
    assert footprint.free(start)
    assert not footprint.free((1., 0., pi / 2))
    assert plan_footprint(footprint, start, goal) == [start[:2], goal[:2]]
    assert collision_free(footprint, start, .15, 0., obstacles=[(1., .34)])
    assert not collision_free(footprint, start, 0., 2.)
    assert collision_source(footprint, start, .1, 0., obstacles=[(1.1, .1)]) == 'lidar'
    with pytest.raises(ValueError, match='Goal lacks rectangular'):
        plan_footprint(footprint, start, (3., 0., pi / 2))


def test_rectangular_footprint_checks_obstacle_cells_wheels_and_grid_rotation():
    raw, geometry = narrow_passage()
    footprint = FootprintGrid(raw, geometry, .08)
    assert not footprint.free((1., -.2, 0.))
    assert not footprint.free((-.4, 0., 0.))
    rotated = Grid(raw.blocked, raw.resolution, (2., 3., pi / 2))
    other = FootprintGrid(rotated, geometry, .08)
    # Raw-grid pose (1,0) is 1.5 m right and 1 m above its grid origin.
    assert other.free((1., 4.5, pi / 2)) == footprint.free((1., 0., 0.))
    wide = Geometry(length=.62, width=.39, rear_overhang=.24,
                    track_width=.7, wheel_radius=.08, wheel_width=.09)
    assert not FootprintGrid(raw, wide, 0.).free((1., 0., 0.))


def test_heading_aware_astar_checks_every_leg_and_pivot_around_obstacle():
    blocked = np.zeros((50, 70), bool)
    blocked[19:31, 30:36] = True
    raw = Grid(blocked, .1)
    geometry = Geometry(length=.62, width=.39, rear_overhang=.24,
                        track_width=.2, wheel_radius=.08, wheel_width=.09)
    footprint = FootprintGrid(raw, geometry, .08)
    start, goal = (1.5, 2.5, 0.), (5., 2.5, 0.)
    route = plan_footprint(footprint, start, goal)
    assert len(route) > 2
    pose = start
    for point in route[1:]:
        assert footprint.leg_free(pose, point)
        pose = (*point, atan2(point[1] - pose[1], point[0] - pose[0]))
    assert footprint.motion_free(pose, goal)


def test_rectangular_controller_traverses_passage_without_requesting_a_pivot():
    from scipy.spatial import cKDTree
    raw, geometry = narrow_passage()
    footprint = FootprintGrid(raw, geometry, .08)
    start, goal = (1., 0., 0.), (3., 0., 0.)
    path = plan_footprint(footprint, start, goal)
    follower = Follower(Parameters(max_speed=.25, stop_at_corners=True))
    follower.set_path([(*point, 0.) for point in path])
    model = Simulation(geometry, max_speed=.25)
    model.reset(start)
    walls = cKDTree([[x, side] for x in np.arange(.5, 4., .05) for side in (-.35, .35)])
    for _ in range(500):
        v, w = follower.command(model.pose, model.velocity, model.yaw_rate)
        assert collision_free(footprint, model.pose, v, w, obstacles=walls)
        model.command(v, w)
        for _ in range(5):
            model.step(.01)
        assert footprint.free(model.pose)
        if follower.phase == 'done':
            break
    assert follower.phase == 'done'
    assert hypot(model.pose[0] - goal[0], model.pose[1] - goal[1]) < .05


def test_direct_astar_shortcutting_and_unreachable_goals():
    blocked = np.zeros((100, 100), bool)
    blocked[20:70, 48:52] = True
    grid = Grid(blocked, .1).inflated(.3)
    route = plan(grid, (2., 3.), (8., 3.))
    assert len(route) > 2
    assert all(grid.line_free(a, b) for a, b in zip(route, route[1:]))
    assert plan(grid, (2., 3.), (2., 6.)) == [(2., 3.), (2., 6.)]
    with pytest.raises(ValueError, match="clearance"):
        plan(grid, (.1, .1), (3., 3.))
    blocked[:, 48:52] = True
    with pytest.raises(ValueError, match="No route"):
        plan(Grid(blocked, .1).inflated(.3), (2., 3.), (8., 3.))


def test_goal_behind_robot_plans_and_executes_after_pivot():
    grid = Grid(np.zeros((100, 100), bool), .1, (-5., -5., 0.)).inflated(Geometry().radius + .08)
    start, goal = (0., 0., 0.), (-2., 0., 0.)
    route = round_corners(grid, plan(grid, start, goal))
    follower, model = Follower(), Simulation()
    follower.set_path([(*point, goal[2]) for point in route])
    v, w = follower.command(start)
    assert v == 0. and w != 0. and follower.phase == "align"
    for _ in range(1500):
        v, w = follower.command(model.pose, model.velocity, model.yaw_rate,
                                collision_check=lambda v, w: collision_free(grid, model.pose, v, w))
        model.command(v, w)
        for _ in range(5):
            model.step(.01)
        if follower.phase == "done":
            break
    assert follower.phase == "done"
    assert hypot(model.pose[0] - goal[0], model.pose[1] - goal[1]) < .05


def test_saved_robot_cruising_speed_is_reachable_and_brakes_to_goal():
    from agilex_bringup.vehicle_profiles import load_profile, parameter_overrides
    from conftest import ROOT
    overrides = parameter_overrides(load_profile(ROOT / "config/vehicles/diff_drive_robot.json"))
    control = overrides["control"]
    geometry = Geometry(**{key: control[key] for key in Geometry.__dataclass_fields__})
    follower = Follower(Parameters(**{key: value for key, value in control.items()
                                      if key in Parameters.__dataclass_fields__}))
    model = Simulation(geometry, max_speed=control["max_speed"], max_yaw_rate=control["max_yaw_rate"],
                       acceleration=control["acceleration"], max_rpm=control["max_rpm"])
    grid = Grid(np.zeros((200, 200), bool), .1, (-5., -10., 0.)).inflated(geometry.radius + .08)
    follower.set_path([(0., 0., 0.), (5., 0., 0.)])
    peak_speed = 0.
    for _ in range(800):
        v, w = follower.command(model.pose, model.velocity, model.yaw_rate,
                                collision_check=lambda v, w: collision_free(grid, model.pose, v, w))
        assert max(map(abs, geometry.rpm(v, w))) <= control["max_rpm"]
        model.command(v, w)
        for _ in range(5):
            model.step(.01)
        peak_speed = max(peak_speed, model.velocity)
        if follower.phase == "done":
            break
    assert peak_speed == pytest.approx(control["max_speed"], abs=.01)
    assert follower.phase == "done" and abs(model.pose[0] - 5.) < .05


def test_command_sweep_checks_braking_distance_and_dynamic_obstacles():
    grid = Grid(np.zeros((100, 100), bool), .05, (-2., -2., 0.))
    assert collision_free(grid, (0., 0., 0.), .5, 0.)
    assert not collision_free(grid, (0., 0., 0.), .5, 0., obstacles=((.5, 0.),), radius=.1)
    grid.blocked[40, 50] = True
    assert not collision_free(grid, (0., 0., 0.), .5, 0.)


@pytest.mark.parametrize("tree", [False, True])
def test_collision_diagnostic_distinguishes_lidar_from_map_without_relaxing_clearance(tree):
    from scipy.spatial import cKDTree
    grid = Grid(np.zeros((100, 100), bool), .05, (-2.5, -2.5, 0.))
    # Return observed during the robot's stationary live diagnostic. It is
    # outside the body but inside the configured footprint plus safety margin.
    obstacles = [(0.41, -.25)]
    if tree:
        obstacles = cKDTree(obstacles)
    args = dict(obstacles=obstacles, radius=.507)
    assert collision_source(grid, (0., 0., 0.), 0., 0., **args) == "lidar"
    assert not collision_free(grid, (0., 0., 0.), 0., 0., **args)
    assert collision_source(grid, (-1., 0., 0.), 0., 0., **args) is None
    # A future collision on the braking sweep remains a stop as well.
    assert collision_source(grid, (-.5, 0., 0.), .5, 0., **args) == "lidar"
    grid.blocked[50, 50] = True
    assert collision_source(grid, (0., 0., 0.), 0., 0.) == "map"


def test_astar_path_executes_with_live_collision_guard_around_an_obstacle():
    blocked = np.zeros((100, 100), bool)
    blocked[20:70, 48:52] = True
    grid = Grid(blocked, .1).inflated(Geometry().radius + .08)
    route = round_corners(grid, plan(grid, (2., 3.), (8., 3.)))
    follower, model = Follower(), Simulation()
    model.reset((2., 3., 0.))
    follower.set_path([(*point, 0.) for point in route])
    for _ in range(5000):
        velocity, yaw_rate = follower.command(model.pose, model.velocity, model.yaw_rate,
                                              collision_check=lambda v, w: collision_free(grid, model.pose, v, w))
        for v, w in ((velocity, yaw_rate), (model.velocity, model.yaw_rate)):
            if not collision_free(grid, model.pose, v, w):
                velocity = yaw_rate = 0.
                break
        model.command(velocity, yaw_rate)
        for _ in range(5):
            model.step(.01)
        assert grid.free(model.pose)
        if follower.phase == "done":
            break
    assert follower.phase == "done", (route, model.pose, follower.index, follower.phase)


def test_continuous_turns_do_not_stop_at_intermediate_waypoints():
    grid = Grid(np.zeros((120, 120), bool), .1, (-3., -3., 0.)).inflated(Geometry().radius)
    route = round_corners(grid, [(0., 0.), (2., 0.), (2., 2.)])
    follower, model = Follower(), Simulation()
    follower.set_path([(*point, pi / 2) for point in route])
    speeds, turning = [], []
    for _ in range(1500):
        v, w = follower.command(model.pose, model.velocity, model.yaw_rate)
        if 1.4 < model.pose[0] < 2.3 and model.pose[1] < 1.:
            speeds.append(v)
            turning.append(abs(w))
            assert follower.phase == "track"
        model.command(v, w)
        for _ in range(5):
            model.step(.01)
        if follower.phase == "done":
            break
    assert follower.phase == "done"
    assert min(speeds) > .03
    assert max(turning) > .2


def test_initial_misalignment_can_turn_while_driving_and_corner_rounding_preserves_clearance():
    follower = Follower()
    follower.set_path([(0., 0., pi / 2), (0., 2., pi / 2)])
    v, w = follower.command((0., 0., 0.))
    assert v > 0 and w > 0
    blocked = np.zeros((100, 100), bool)
    blocked[20:70, 48:52] = True
    grid = Grid(blocked, .1).inflated(Geometry().radius + .08)
    route = round_corners(grid, plan(grid, (2., 3.), (8., 3.)))
    assert all(grid.line_free(a, b) for a, b in zip(route, route[1:]))


def test_rounding_is_tangent_to_straight_legs_and_avoids_unsafe_corner_cuts():
    grid = Grid(np.zeros((60, 60), bool), .1)
    rounded = round_corners(grid, [(1., 1.), (3., 1.), (3., 3.)])
    assert rounded[0] == (1., 1.) and rounded[-1] == (3., 3.)
    assert (3., 1.) not in rounded
    assert any(x < 3. and y > 1. for x, y in rounded)
    grid.blocked[11:30, :30] = True
    guarded = round_corners(grid, [(1., 1.), (3.05, 1.), (3.05, 3.)])
    assert all(grid.line_free(a, b) for a, b in zip(guarded, guarded[1:]))


@pytest.mark.parametrize("path,initial", [
    ([(0., 0., 0.), (2., 0., pi / 2)], (0., .15, 0.)),
    ([(0., 0., 0.), (2., 0., 0.), (2., 2., pi)], (0., 0., pi / 2)),
    ([(0., 0., 0.), (-2., 0., -pi / 2)], (0., 0., 0.)),
    ([(0., 0., pi / 2)], (0., 0., 0.)),
])
def test_closed_loop_alignment_tracking_corners_final_heading_and_hold(path, initial):
    follower, model = Follower(), Simulation()
    follower.set_path(path)
    model.reset(initial)
    for _ in range(4000):
        velocity, yaw_rate = follower.command(model.pose, model.velocity, model.yaw_rate)
        assert 0 <= velocity <= .5
        assert abs(yaw_rate) <= pi / 2 + 1e-6
        if follower.phase in ("align", "finish"):
            assert velocity == 0.
        model.command(velocity, yaw_rate)
        for _ in range(5):
            model.step(.01)
        if follower.phase == "done":
            break
    assert follower.phase == "done", (model.pose, follower.phase, follower.index)
    assert hypot(model.pose[0] - path[-1][0], model.pose[1] - path[-1][1]) <= .05
    assert abs(wrap(model.pose[2] - path[-1][2])) <= .05
    follower.set_path(path)  # latched retransmission cannot restart a completed run
    assert follower.command(model.pose) == (0., 0.)
    model.command(.5, .5)
    for _ in range(200):
        model.step(.01)
    assert model.velocity == pytest.approx(0.)
    assert model.yaw_rate == pytest.approx(0.)


def test_cancellation_and_invalid_reference_stop_immediately():
    follower = Follower()
    follower.set_path([(0., 0., 0.), (2., 0., 0.)])
    assert follower.command((0., 0., 0.))[0] > 0
    follower.set_path([])
    assert follower.command((0., 0., 0.)) == (0., 0.)
    with pytest.raises(ValueError):
        follower.set_path([(float("nan"), 0., 0.)])
    assert follower.command((0., 0., 0.)) == (0., 0.)


@pytest.mark.parametrize("stop_at_corners", [False, True])
@pytest.mark.parametrize("turn_first", [False, True])
def test_startup_with_motor_deadband_and_slow_quantized_feedback(stop_at_corners, turn_first):
    follower = Follower(Parameters(max_speed=.8, stop_at_corners=stop_at_corners))
    follower.set_path([(0., 0., 0.), (8., 0., 0.)])
    pose = (0., 0., pi if turn_first else 0.)
    measured_v = measured_w = 0.
    previous = (0., 0.)
    fastest = 0.
    for tick in range(250):
        v, w = follower.command(pose, measured_v, measured_w)
        assert v <= previous[0] + .5 * .05 + 1e-9
        assert abs(w - previous[1]) <= 2. * .05 + 1e-9 or (v, w) == (0., 0.)
        # A 3 RPM startup request is below this synthetic motor deadband;
        # encoder/gyro reports then arrive at 5 Hz, rather than at control rate.
        actual_v = v if v >= .04 else 0.
        actual_w = w if abs(w) >= .15 else 0.
        pose = integrate(pose, actual_v * .05, actual_w * .05)
        if tick % 4 == 3:
            measured_v = round(actual_v / .05) * .05
            measured_w = round(actual_w / .05) * .05
        fastest = max(fastest, v)
        previous = v, w
    if turn_first:
        assert .6 < fastest <= .8  # curvature still limits speed after a pivot
    else:
        assert fastest == pytest.approx(.8)
    assert pose[0] > 2.
    follower.clear()
    follower.set_path([pose, (pose[0] + 8., pose[1], 0.)])
    assert follower.command(pose)[0] <= .025 + 1e-9


def test_reviewed_osm_maps_load_without_truck_algorithms():
    from conftest import ROOT
    grid = load_map(ROOT / "maps/lab_T_map_oct_21/lanelet2_map.osm", .1)
    assert np.any(grid.blocked) and np.any(~grid.blocked)
    assert grid.inflated(Geometry().radius).blocked.sum() > grid.blocked.sum()


def test_rotated_occupancy_origin_and_unknown_yaml_cells(tmp_path):
    from PIL import Image
    Image.fromarray(np.array([[255, 128], [0, 255]], dtype="uint8")).save(tmp_path / "map.pgm")
    path = tmp_path / "map.yaml"
    path.write_text(f"image: map.pgm\nresolution: 1.0\norigin: [2.0, 3.0, {pi/2}]\nfree_thresh: 0.2\n")
    grid = load_map(path)
    assert grid.blocked.tolist() == [[True, False], [False, True]]
    for cell in ((0, 0), (0, 1), (1, 0), (1, 1)):
        assert grid.cell(grid.point(cell)) == cell
