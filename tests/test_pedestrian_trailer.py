"""Hunter rearward-hitch sweeps, including measured articulation at rest."""
from dataclasses import replace
import math

import pytest

from agilex_bringup.obstacle_layer import Bounds
from agilex_bringup.pedestrian_runtime import (
    ArticulatedBody, PedestrianRuntime, RoutePoint, TruckBody, route_body_sweeps,
)
from test_pedestrian_runtime import config


def rig():
    return ArticulatedBody(TruckBody(1.10, .74, .15), TruckBody(3.655, .62, .51), .28, 2.75)


@pytest.mark.parametrize('direction', [1, -1])
def test_trailer_only_intrusion_and_disappearance_remain_held_at_rest(direction):
    body = rig()
    runtime = PedestrianRuntime(replace(config(), max_replans=0), body)
    route = tuple(RoutePoint(direction*i*.05, 0., 0., direction*.3, direction, 0.) for i in range(81))
    runtime.set_route(route)
    assert runtime.release(fresh=True, measured_speed=0., current_boxes=())[0]
    person = Bounds(-3.1, -.1, -2.9, .1)
    assert not body.truck.bounds((0., 0., 0.)).intersects(person)
    report, _ = runtime.step(0., (0., 0., 0., 0.), direction*.2, fresh=True, boxes=(person,))
    assert report['stop_requested'] and report['operator_release_required']
    assert any(s['body'] == 'trailer' and Bounds(**s['bounds']).intersects(person)
               for s in report['forecast_sweeps'])
    original_index = runtime.index
    for now in (.1, .5, 2., 10.):
        report, _ = runtime.step(now, (0., 0., 0., 0.), 0., fresh=True, boxes=())
        assert report['stop_requested'] and report['operator_release_required']
        assert runtime.route == route and runtime.index == original_index
    assert runtime.release(fresh=True, measured_speed=0., current_boxes=())[0]
    assert runtime.step(10.1, (0., 0., 0., 0.), 0., fresh=True, boxes=())[0]['stop_requested']
    assert not runtime.step(10.4, (0., 0., 0., 0.), 0., fresh=True, boxes=())[0]['stop_requested']


def test_rearward_hitch_and_continuous_opposing_body_rotations_are_enclosed():
    body = rig()
    assert body.trailer_pose((0., 0., 0.), 0.) == pytest.approx((-3.03, 0., 0.))
    a = RoutePoint(0., 0., -.4, -.3, -1, .5)
    b = RoutePoint(-.15, .1, .3, -.3, -1, -.4)
    sweeps = {name: bounds for _, length, bounds, name in route_body_sweeps((a, b), body, 0.) if length}
    for index in range(101):
        t = index/100
        pose = (a.x+t*(b.x-a.x), a.y+t*(b.y-a.y), a.yaw+t*(b.yaw-a.yaw))
        trailer = body.trailer_pose(pose, a.trailer_yaw+t*(b.trailer_yaw-a.trailer_yaw))
        for name, rectangle, current in [('truck', body.truck, pose), ('trailer', body.trailer, trailer)]:
            bounds = rectangle.bounds(current)
            enclosure = sweeps[name]
            assert enclosure.xmin <= bounds.xmin <= bounds.xmax <= enclosure.xmax
            assert enclosure.ymin <= bounds.ymin <= bounds.ymax <= enclosure.ymax


def test_stopped_forecast_uses_continuing_reverse_trailer_route_and_measured_hitch():
    body = rig()
    runtime = PedestrianRuntime(config(), body)
    runtime.set_route(tuple(RoutePoint(-i*.05, 0., 0., -.3, -1, 0.) for i in range(81)))
    runtime.release(fresh=True, measured_speed=0., current_boxes=())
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
