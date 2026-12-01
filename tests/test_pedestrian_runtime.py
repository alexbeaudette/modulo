"""Applied truck-loop checks and conservative observation/replan contracts."""
from dataclasses import replace
import math

import numpy as np
import pytest

from agilex_bringup.obstacle_layer import Bounds
from agilex_bringup.pedestrian_runtime import (
    PedestrianConfig, PedestrianRuntime, RoutePoint, TruckBody,
    forecast_conflict, route_sweeps,
    route_from_measured,
)
from agilex_sim.model import ModelParams, TruckTrailerModel
from truck_mpc import MPCConfig
from truck_mpc.follower import PathFollower


def config(**changes):
    return PedestrianConfig(**dict(
        max_deceleration_mps2=.5, reaction_time_s=.2, stopping_margin_m=.1,
        clear_hold_s=.2, stopped_speed_mps=.02, forecast_horizon_s=1.,
        tracking_margin_m=.05, fallback_radius_m=.2,
        position_uncertainty_m=.1, person_speed_bound_mps=0., acquisition_age_bound_s=.5,
        approach_fraction=.5, replan_delay_s=.3, replan_cooldown_s=.5,
        replan_timeout_s=.4, max_replans=1, **changes))


def settings(**changes):
    base = config()
    return replace(base, **changes)


def route(direction=1, length=3.):
    return tuple(RoutePoint(direction*x, 0., 0., direction*.3, direction)
                 for x in np.linspace(0., length, 61))


def runtime(**changes):
    result = PedestrianRuntime(settings(**changes), TruckBody(1., .5, .2))
    result.set_route(route())
    assert result.release(fresh=True, measured_speed=0., current_boxes=())[0]
    return result


def apply(policy, now, speed=0., pose=(0., 0., 0.), boxes=(), fresh=True, enabled=True):
    return policy.step(now, pose, speed, fresh=fresh, boxes=boxes, enabled=enabled)[0]


@pytest.mark.parametrize("yaw,expected", [
    (0., (9.7, 19.5, 11.7, 20.5)),
    (math.pi/2, (9.5, 19.7, 10.5, 21.7)),
    (math.pi, (8.3, 19.5, 10.3, 20.5)),
    (-math.pi/2, (9.5, 18.3, 10.5, 20.3)),
])
def test_rear_axle_body_enclosure_matches_active_rectangle(yaw, expected):
    body = TruckBody(2., 1., .3)
    actual = body.bounds((10., 20., yaw))
    assert (actual.xmin, actual.ymin, actual.xmax, actual.ymax) == pytest.approx(expected)


@pytest.mark.parametrize('direction', [1, -1])
def test_fresh_empty_scene_after_explicit_clearance(direction):
    policy = runtime()
    policy.set_route(route(direction))
    for now in (0., 1., 30.):
        report = apply(policy, now)
        assert not report['stop_requested'] and report['speed_limit_mps'] == .3
        assert not report['operator_release_required']
    policy.new_goal()
    policy.set_route(route(-direction))
    assert not apply(policy, 30.1)['stop_requested']


def test_current_off_path_detection_never_accumulates_into_a_ghost_obstacle():
    policy = runtime(person_speed_bound_mps=1.)
    box = Bounds(1., 3., 1.2, 3.2)
    for now in (0., 1., 10., 60.):
        report, overlay = policy.step(now, (0., 0., 0.), .3, fresh=True, boxes=(box,))
        assert not report['stop_requested'] and report['speed_limit_mps'] == .3
        assert report['obstacle_distance_m'] is None and not report['nominal_conflict']
        assert policy.retained == (box,)
        assert overlay[1] == 0. and len(overlay) == 7


def test_empty_snapshot_clears_obstacles_but_missing_data_holds_until_recovery_dwell():
    policy = runtime(person_speed_bound_mps=.2)
    original = Bounds(8., 8., 9., 9.)
    apply(policy, 0., boxes=(original,))
    apply(policy, 2., boxes=(), fresh=False)
    assert policy.retained == (original,)
    assert not apply(policy, 3., fresh=False)["source_fresh"]
    assert apply(policy, 4., fresh=True)["stop_requested"]
    assert policy.retained == ()
    assert apply(policy, 4.1)["stop_requested"]  # independent clear dwell
    assert apply(policy, 4.31)["stop_requested"]  # empty unqualified detections never release
    assert policy.release(fresh=True, measured_speed=0., current_boxes=())[0]
    assert apply(policy, 4.4)["stop_requested"]
    assert not apply(policy, 4.61)["stop_requested"]


def test_legacy_release_requires_fresh_measured_rest_and_cannot_override_current_obstacles():
    policy = runtime()
    assert not apply(policy, 0.)["stop_requested"]
    assert not policy.release(fresh=False, measured_speed=0., current_boxes=())[0]
    assert not policy.release(fresh=True, measured_speed=.03, current_boxes=())[0]
    with pytest.raises(ValueError):
        policy.release(fresh=True, measured_speed=float('nan'), current_boxes=())
    box = Bounds(.3, -.2, .7, .2)
    assert policy.release(fresh=True, measured_speed=0., current_boxes=(box,))[0]
    assert apply(policy, .1, boxes=(box,))["stop_requested"]
    assert policy.retained == (box,)


def test_missing_route_stays_held_and_retry_requires_operator_clearance():
    policy = runtime()
    historical = Bounds(.3, -.2, .7, .2)
    apply(policy, 0., boxes=(historical,))
    policy.set_route(())  # initial planning failed; there is no reference
    assert apply(policy, .1)["reason"] == 'waiting_for_route'
    assert not policy.release(fresh=False, measured_speed=0., current_boxes=())[0]
    assert not policy.release(fresh=True, measured_speed=.03, current_boxes=())[0]
    assert policy.retained == ()
    report, overlay = policy.step(.2, (0., 0., 0.), 0., fresh=True, boxes=())
    assert report['stop_requested'] and report['operator_release_required']
    assert policy.release(fresh=True, measured_speed=0., current_boxes=())[0]
    assert report['speed_limit_mps'] == 0. and overlay[1] == 1.
    policy.set_route(route())
    assert apply(policy, .3)['stop_requested']  # measured-stop clear dwell
    assert apply(policy, .4)['stop_requested']
    assert not apply(policy, .61)['stop_requested']


def test_replan_persistence_begins_after_stop_and_result_cannot_override_obstacle():
    policy = runtime()
    box = Bounds(.5, -.2, .8, .2)
    for t in (0., .5, 1.):
        apply(policy, t, speed=.2, boxes=(box,))
    assert policy.replans == 0
    assert apply(policy, 1.1, boxes=(box,))["replan_state"] == 'idle'
    assert apply(policy, 1.39, boxes=(box,))["replan_state"] == 'idle'
    report = apply(policy, 1.41, boxes=(box,))
    assert report["replan_attempts"] == 1 and report["stop_requested"]
    generation = policy.generation
    assert not policy.release(fresh=True, measured_speed=0., current_boxes=())[0]
    policy.planner_result(generation+1, 'accepted')
    assert policy.pending_since is not None
    policy.planner_result(generation, 'failed')
    assert policy.pending_since is None and policy.replan_state == 'failed'
    assert apply(policy, 2., boxes=(box,))["stop_requested"]
    assert policy.retained
    assert apply(policy, 10., boxes=(box,))["replan_attempts"] == 1


def test_late_success_after_timeout_cannot_override_obstacle_on_replacement():
    policy = runtime(replan_delay_s=0.)
    box = Bounds(.5, -.2, .8, .2)
    apply(policy, 0., boxes=(box,))
    generation = policy.generation
    assert apply(policy, .41, boxes=(box,))["replan_state"] == 'timeout'
    policy.planner_result(generation, 'accepted')
    assert policy.replan_state == 'timeout'
    policy.set_route(route(-1))
    assert apply(policy, .5, boxes=(box,))["stop_requested"]
    assert apply(policy, .6)["stop_requested"]
    assert policy.release(fresh=True, measured_speed=0., current_boxes=())[0]
    assert apply(policy, .61)["stop_requested"]
    assert not apply(policy, .82)["stop_requested"]


def test_planner_success_waits_for_replacement_reference_and_operator_clearance():
    policy = runtime(replan_delay_s=0.)
    box = Bounds(.5, -.2, .8, .2)
    assert apply(policy, 0., boxes=(box,))['stop_requested']
    policy.planner_result(policy.generation, 'accepted')
    assert policy.pending_since is not None  # result can arrive before the route over DDS
    assert not policy.release(fresh=True, measured_speed=0., current_boxes=())[0]
    policy.set_route(route(-1))
    assert policy.pending_since is None
    assert apply(policy, .1)['stop_requested']
    assert apply(policy, .3)['operator_release_required']
    assert policy.release(fresh=True, measured_speed=0., current_boxes=())[0]
    assert apply(policy, .31)['stop_requested']
    assert not apply(policy, .52)['stop_requested']


def test_clear_detour_resumes_after_checks_while_person_remains_off_new_route():
    policy = runtime(replan_delay_s=0.)
    box = Bounds(1.1, -.2, 1.3, .2)
    assert apply(policy, 0., boxes=(box,))['stop_requested']
    assert policy.pending_since is not None
    policy.set_route(route(-1))
    assert apply(policy, .1, boxes=(box,))['stop_requested']  # search still pending
    policy.planner_result(policy.generation, 'accepted')
    assert apply(policy, .15, boxes=(box,))['operator_release_required']
    assert policy.release(fresh=True, measured_speed=0., current_boxes=(box,))[0]
    assert apply(policy, .2, boxes=(box,))['stop_requested']  # clear dwell
    report = apply(policy, .41, boxes=(box,))
    assert not report['stop_requested'] and not report['operator_release_required']
    assert policy.retained == (box,) and report['obstacle_distance_m'] is None


def test_disabling_never_starts_replan_and_recovery_checks_current_route():
    policy = runtime(replan_delay_s=0.)
    apply(policy, 0.)
    policy.set_route(route(-1))
    assert not apply(policy, .05)['stop_requested']
    apply(policy, .1, fresh=False)
    policy.set_route(route())
    box = Bounds(.5, -.2, .8, .2)
    assert apply(policy, .2, boxes=(box,), enabled=False)["stop_requested"]
    assert policy.replans == 0
    policy.new_goal()
    assert apply(policy, .3)['stop_requested']
    assert policy.release(fresh=True, measured_speed=0., current_boxes=())[0]
    assert apply(policy, .31)['stop_requested']
    assert not apply(policy, .52)['stop_requested']


def test_invalidation_between_ticks_still_requires_stop_and_sustained_clearance():
    policy = runtime()
    assert not apply(policy, 0.)['stop_requested']
    policy.invalidate()
    assert apply(policy, .1, speed=.2)['stop_requested']
    assert apply(policy, .2, speed=.1)['stop_requested']
    assert apply(policy, .3)['stop_requested']
    assert policy.release(fresh=True, measured_speed=0., current_boxes=())[0]
    assert apply(policy, .31)['stop_requested']
    assert not apply(policy, .52)['stop_requested']


def test_obstacle_moving_off_route_and_returning_restarts_clear_dwell():
    policy = runtime(max_replans=0)
    on_route = Bounds(.3, -.2, .7, .2)
    off_route = Bounds(.3, 3., .7, 3.4)
    assert apply(policy, 0., boxes=(on_route,))['stop_requested']
    assert apply(policy, .1, boxes=(off_route,))['stop_requested']
    assert policy.retained == (off_route,)
    assert apply(policy, .25, boxes=(on_route,))['stop_requested']
    assert apply(policy, .3, boxes=(off_route,))['stop_requested']
    assert apply(policy, .49, boxes=(off_route,))['stop_requested']
    assert policy.release(fresh=True, measured_speed=0., current_boxes=(off_route,))[0]
    assert apply(policy, .5, boxes=(off_route,))['stop_requested']
    assert not apply(policy, .71, boxes=(off_route,))['stop_requested']


def test_reduced_speed_with_unresolved_crossing_enclosure_is_rejected():
    policy = runtime(person_speed_bound_mps=.4)
    # Off the present physical footprint, but can enter the continuing corridor
    # before either the nominal or reduced arrival under the person speed bound.
    box = Bounds(.9, .5, 1.1, .7)
    sweeps = tuple(route_sweeps(policy.route, policy.body, policy.config.tracking_margin_m))
    assert forecast_conflict(sweeps, (box,), measured_speed=.2, cap=.15,
                             config=policy.config, horizon=1.)
    report = apply(policy, 0., speed=.2, boxes=(box,))
    assert report['nominal_conflict'] and report['slowed_conflict']
    assert report['stop_requested'] and report['speed_limit_mps'] == 0


def test_crossing_cannot_skip_remote_route_and_sparse_projection_never_returns_old_waypoint():
    crossing = tuple(RoutePoint(x, y, 0., .3, 1) for x,y in
                     ((0.,0.), (4.,0.), (4.,1.), (0.,.01)))
    remaining, index = route_from_measured(crossing, (0.,.01,0.), maximum_station=.06)
    assert index == 0 and remaining[-1] == crossing[-1]
    sparse = (RoutePoint(0.,0.,0.,.3,1), RoutePoint(3.,0.,0.,0.,1))
    remaining, index = route_from_measured(sparse, (1.,0.,0.), maximum_station=1.05)
    assert index == 0
    assert min(p.x for p in remaining) == 1.
    policy = runtime()
    apply(policy, 0.)
    apply(policy, .1, speed=.2, pose=(.3,0.,0.))
    before = policy.index
    apply(policy, .2, speed=.2, pose=(.25,0.,0.))
    assert policy.index >= before  # noisy backwards displacement cannot rewind


def test_report_contains_regenerable_applied_corridor_and_requested_speed():
    policy = runtime()
    report = apply(policy, 0.)
    assert report['requested_speed_mps'] == .3
    saved = report['forecast_sweeps']
    assert saved and saved[0]['body'] == 'truck'
    assert saved[0]['distance_m'] == 0.
    assert saved[-1]['length_m'] == 0.
    first = Bounds(**saved[0]['bounds'])
    assert first.contains(policy.body.bounds((0.,0.,0.)))


@pytest.mark.parametrize('direction', [1, -1])
def test_applied_follower_and_delayed_chassis_stop_operator_clearance_and_dwell_and_finish(direction):
    policy = PedestrianRuntime(config(), TruckBody(1., .5, .2))
    original = route(direction)
    policy.set_route(original)
    assert policy.release(fresh=True, measured_speed=0., current_boxes=())[0]
    follower = PathFollower(MPCConfig(wheelbase=.65, dt=.05, horizon=20,
        min_speed=-.5, max_speed=.5, min_acceleration=-.5, max_acceleration=.5,
        max_steering=math.radians(25), max_steering_rate=1.18))
    points = np.array([[p.x, p.y, p.yaw, p.speed] for p in original])
    follower.set_path(points)
    model = TruckTrailerModel(ModelParams(trailer_enabled=False))
    previous = 0.

    def tick(boxes=()):
        nonlocal previous
        s = model.state
        report = apply(policy, model.time_s, speed=s.velocity, pose=(s.x,s.y,s.yaw), boxes=boxes)
        command = follower.step([s.x,s.y,s.yaw,s.velocity], s.steer,
            (s.velocity-previous)/.05, speed_limit_mps=report['speed_limit_mps'],
            stop_requested=report['stop_requested'])
        previous = s.velocity
        assert abs(command[0]) <= report['speed_limit_mps']+1e-12
        assert command[0]*direction >= 0
        model.command(*command)
        model.advance(.05)
        return report

    for _ in range(35):
        tick()
    assert model.state.velocity*direction > .1
    x = model.state.x + direction*1.2
    box = Bounds(x-.15, -.2, x+.15, .2)
    stopped_station = None
    stopped_index = None
    for _ in range(180):
        report = tick((box,))
        body = policy.body.bounds((model.state.x,model.state.y,model.state.yaw))
        assert not body.intersects(box)
        if report['stop_requested'] and abs(model.state.velocity) < .001:
            stopped_station, stopped_index = follower.station, policy.index
            break
    assert stopped_station is not None
    for _ in range(12):
        assert tick((box,))['stop_requested']
        assert follower.station == stopped_station and policy.index == stopped_index
    np.testing.assert_array_equal(follower.path, points)
    for _ in range(10):
        assert tick()['stop_requested']  # disappearance is not qualified clearance
    assert policy.release(fresh=True, measured_speed=model.state.velocity, current_boxes=())[0]
    for _ in range(350):
        tick()
        if follower.finished:
            break
    assert follower.finished
    assert abs(model.state.x-direction*3.) < .07
    assert abs(model.state.velocity) < .03
