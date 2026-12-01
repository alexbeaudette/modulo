"""Hunter rearward-hitch sweeps, including measured articulation at rest."""
from dataclasses import replace
import math

import pytest

from agilex_bringup.obstacle_layer import Bounds, Circle
from agilex_bringup.pedestrian_runtime import (
    ArticulatedBody, PedestrianRuntime, RoutePoint, TruckBody, route_body_sweeps,
)
from test_pedestrian_runtime import config


def rig():
    return ArticulatedBody(TruckBody(1.10, .74, .15), TruckBody(3.655, .62, .51), .28, 2.75)


@pytest.mark.parametrize('direction', [1, -1])
def test_trailer_only_intrusion_holds_until_fresh_clear_dwell(direction):
    body = rig()
    runtime = PedestrianRuntime(replace(config(), max_replans=0), body)
    route = tuple(RoutePoint(direction*i*.05, 0., 0., direction*.3, direction, 0.) for i in range(81))
    runtime.set_route(route)
    person = Bounds(-3.1, -.1, -2.9, .1)
    assert not body.truck.bounds((0., 0., 0.)).intersects(person)
    report, _ = runtime.step(0., (0., 0., 0., 0.), direction*.2, fresh=True, boxes=(person,))
    assert report['stop_requested'] and not report['operator_release_required']
    assert any(s['body'] == 'trailer' and Bounds(**s['bounds']).intersects(person)
               for s in report['forecast_sweeps'])
    original_index = runtime.index
    for now in (.1, .2):
        report, _ = runtime.step(now, (0., 0., 0., 0.), 0., fresh=True, boxes=())
        assert report['stop_requested'] and not report['operator_release_required']
        assert runtime.route == route and runtime.index == original_index
    assert not runtime.step(.31, (0., 0., 0., 0.), 0., fresh=True, boxes=())[0]['stop_requested']


def test_rearward_hitch_and_continuous_opposing_body_rotations_are_enclosed():
    body = rig()
    assert body.trailer_pose((0., 0., 0.), 0.) == pytest.approx((-3.03, 0., 0.))
    a = RoutePoint(0., 0., -.4, -.3, -1, .5)
    b = RoutePoint(-.15, .1, .3, -.3, -1, -.4)
    sweeps = tuple(route_body_sweeps((a, b), body, 0.))
    for index in range(101):
        t = index/100
        pose = (a.x+t*(b.x-a.x), a.y+t*(b.y-a.y), a.yaw+t*(b.yaw-a.yaw))
        trailer = body.trailer_pose(pose, a.trailer_yaw+t*(b.trailer_yaw-a.trailer_yaw))
        for name, rectangle, current in [('truck', body.truck, pose), ('trailer', body.trailer, trailer)]:
            bounds = rectangle.bounds(current)
            assert any(enclosure.contains(bounds) for _, _, enclosure, part in sweeps if part == name)


def test_stopped_forecast_uses_continuing_reverse_trailer_route_and_measured_hitch():
    body = rig()
    runtime = PedestrianRuntime(config(), body)
    runtime.set_route(tuple(RoutePoint(-i*.05, 0., 0., -.3, -1, 0.) for i in range(81)))
    # Behind the current trailer; stationary-body checking would miss this.
    person = Bounds(-3.85, -.1, -3.75, .1)
    assert not body.trailer.bounds(body.trailer_pose((0., 0., 0.), 0.)).intersects(person)
    report, _ = runtime.step(0., (0., 0., 0., 0.), 0., fresh=True, boxes=(person,))
    assert report['obstacle_distance_m'] is not None
    assert report['nominal_conflict']
    # Measured articulation can intrude outside the nominal trailer route too.
    x, y, _ = body.trailer_pose((0., 0., 0.), .4)
    report, _ = runtime.step(.1, (0., 0., 0., .4), 0., fresh=True,
                             boxes=(Bounds(x-.05, y-.05, x+.05, y+.05),))
    assert report['stop_requested'] and report['obstacle_distance_m'] == 0.


@pytest.mark.parametrize('attached', [False, True])
@pytest.mark.parametrize('direction', [1, -1])
@pytest.mark.parametrize('yaw', [.0, .35, .78, 1.2, 2.4])
def test_rotated_bodies_use_planner_clearance_without_empty_aabb_corners(attached, direction, yaw):
    body = rig() if attached else rig().truck
    policy = PedestrianRuntime(replace(config(), path_clearance_m=.10, tracking_margin_m=.15), body)
    route = tuple(RoutePoint(direction*i*.05*math.cos(yaw), direction*i*.05*math.sin(yaw),
                             yaw, direction*.3, direction, yaw if attached else None) for i in range(4))
    policy.set_route(route)
    rectangle = body.trailer if attached else body
    origin = body.trailer_pose((0., 0., yaw), yaw) if attached else (0., 0., yaw)
    centre = rectangle.length/2-rectangle.rear_overhang
    def person(gap):
        lateral = rectangle.width/2+.10+.30+gap
        return Circle(origin[0]+centre*math.cos(yaw)-lateral*math.sin(yaw),
                      origin[1]+centre*math.sin(yaw)+lateral*math.cos(yaw), .30)
    pose = (0., 0., yaw, yaw) if attached else (0., 0., yaw)
    clear = person(.01)
    report, _ = policy.step(0., pose, 0., fresh=True, boxes=(clear,))
    assert report['obstacle_distance_m'] is None
    assert not report['stop_requested']
    # Inside the very same configured clearance must remain blocked.
    report, _ = policy.step(.1, pose, 0., fresh=True, boxes=(person(-.01),))
    assert report['stop_requested']


def test_oriented_sweeps_enclose_actual_corners_through_opposing_rotations():
    body = rig()
    a = RoutePoint(0., 0., -.4, -.3, -1, .5)
    b = RoutePoint(-.15, .1, .3, -.3, -1, -.4)
    sweeps = tuple(route_body_sweeps((a, b), body, .10))
    for index in range(301):
        t = index/300
        pose = (a.x+t*(b.x-a.x), a.y+t*(b.y-a.y), a.yaw+t*(b.yaw-a.yaw))
        trailer = body.trailer_pose(pose, a.trailer_yaw+t*(b.trailer_yaw-a.trailer_yaw))
        for name, rectangle, p in [('truck', body.truck, pose), ('trailer', body.trailer, trailer)]:
            for x in (-rectangle.rear_overhang-.10, rectangle.length-rectangle.rear_overhang+.10):
                for y in (-rectangle.width/2-.10, rectangle.width/2+.10):
                    corner = Circle(p[0]+x*math.cos(p[2])-y*math.sin(p[2]),
                                    p[1]+x*math.sin(p[2])+y*math.cos(p[2]), 1e-7)
                    assert any(enclosure.intersects(corner) for _, _, enclosure, part in sweeps if part == name)
