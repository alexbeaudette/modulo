"""Actual Hunter detours differ from the retained straight mission route."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip('rclpy', reason='the planner adapter requires the built ROS environment')

from agilex_safety.planner import overlay_polygons
from agilex_bringup.obstacle_layer import Bounds, Circle
from agilex_bringup.pedestrian_runtime import PedestrianRuntime, RoutePoint
from test_pedestrian_runtime import config
from test_pedestrian_trailer import rig
from planner.lanelet2_map import LaneletYardMap
from planner.v5_adapter import RobotV5Planner, V5RobotSettings, StartState, GoalPose


FREE = ((-7., -5.), (15., -5.), (15., 5.), (-7., 5.))
BOXES = ((3., .35, 3.2, .55),)


def write_map(path, obstacles):
    root = ET.Element('osm', version='0.6')
    index = 0
    for way_id, (kind, polygon) in enumerate([('parking_lot', FREE),
            *(('obstacle', p) for p in obstacles)], 100):
        refs = []
        for x, y in polygon:
            index += 1
            node = ET.SubElement(root, 'node', id=str(index))
            ET.SubElement(node, 'tag', k='local_x', v=str(x))
            ET.SubElement(node, 'tag', k='local_y', v=str(y))
            refs.append(index)
        way = ET.SubElement(root, 'way', id=str(way_id))
        for ref in [*refs, refs[0]]:
            ET.SubElement(way, 'nd', ref=str(ref))
        ET.SubElement(way, 'tag', k='type', v=kind)
    path.write_text(ET.tostring(root, encoding='unicode'))


@pytest.mark.parametrize('backend', ['v5_planner', 'cpp_v5_planner'])
@pytest.mark.parametrize('shape', ['rectangle', 'circle', 'circle_30cm'])
def test_dynamic_overlay_detours_or_reports_bounded_circle_search_failure(tmp_path, backend, shape):
    radius = .30 if shape == 'circle_30cm' else .20
    boxes = (tuple((b.xmin, b.ymin, b.xmax, b.ymax)
                   for b in Circle(3.1, .55, radius).enclosing_strips()) if shape != 'rectangle' else BOXES)
    overlay = overlay_polygons(boxes, .05)
    if backend == 'v5_planner':
        yard = LaneletYardMap((FREE,), (), ())
        settings = replace(V5RobotSettings(), total_seconds=8., direct_time_budget_s=6.,
                           direct_three_gear_s=0., arrival_direction=1)
        original_planner = RobotV5Planner(yard, settings=settings)
        detour_planner = RobotV5Planner(replace(yard, obstacles=overlay), settings=settings)
        original = original_planner.plan(StartState(0., 0., 0.), GoalPose(7., 0., 0.))
        replacement = detour_planner.plan(StartState(0., 0., 0.), GoalPose(7., 0., 0.))
        if shape != 'rectangle' and not replacement.success:
            # Python V5 can exhaust its bounded search on this disk geometry.
            # It must return no executable reference; runtime retains the hold.
            assert original.success
            assert 'time_limit_exceeded' in replacement.failure_reason
            assert not replacement.states and not replacement.segments
            return
        assert original.success and replacement.success, replacement.failure_reason
        assert detour_planner.verify_real_world(original.states)  # old route is blocked
        assert detour_planner.verify_real_world(replacement.states) == ''
        assert max(abs(s.y1) for s in original.states) < .01
        assert max(abs(s.y1) for s in replacement.states) > .1
        assert abs(replacement.segments[-1][-1].trailer_x-7.) < .3
        assert yard.obstacles == ()
    else:
        from ament_index_python.packages import get_package_prefix
        executable = Path(get_package_prefix(backend)) / f'lib/{backend}/cpp_v5_plan_offline'
        paths = []
        for label, obstacles in [('original', ()), ('detour', overlay)]:
            map_file, output = tmp_path / f'{label}.osm', tmp_path / label
            write_map(map_file, obstacles)
            run = subprocess.run([str(executable), '--map', str(map_file), '--start', '0', '0', '0',
                '--goal', '7', '0', '0', '--arrival', 'forward', '--seconds', '8',
                '--direct-seconds', '6', '--three-gear-seconds', '0', '--output', str(output)],
                capture_output=True, text=True, timeout=15.)
            assert run.returncode == 0, run.stdout+run.stderr
            assert json.loads(output.with_suffix('.robot.json').read_text())['success']
            with output.with_suffix('.reference.csv').open() as stream:
                paths.append(list(csv.DictReader(stream)))
        assert max(abs(float(p['truck_y'])) for p in paths[0]) < .01
        assert max(abs(float(p['truck_y'])) for p in paths[1]) > .1
        assert abs(float(paths[1][-1]['trailer_x'])-7.) < .3
        # A detour must clear execution's corridor too, with the same 10 cm
        # body margin. Native replay alone previously missed this mismatch.
        people = (Circle(3.1, .55, radius),) if shape != 'rectangle' else tuple(Bounds(*b) for b in BOXES)
        policy = PedestrianRuntime(replace(config(), path_clearance_m=.10, tracking_margin_m=.15), rig())
        for segment in sorted({p['segment'] for p in paths[1]}):
            rows = [p for p in paths[1] if p['segment'] == segment]
            direction = 1 if next(float(p['velocity_mps']) for p in rows if float(p['velocity_mps'])) > 0 else -1
            route = tuple(RoutePoint(float(p['truck_x']), float(p['truck_y']), float(p['truck_yaw']),
                                    float(p['velocity_mps']), direction, float(p['trailer_yaw'])) for p in rows)
            policy.set_route(route)
            first = route[0]
            report, _ = policy.step(float(segment), (*first.pose, first.trailer_yaw), 0., fresh=True, boxes=people)
            assert report['obstacle_distance_m'] is None, report
            assert not report['stop_requested'], report
