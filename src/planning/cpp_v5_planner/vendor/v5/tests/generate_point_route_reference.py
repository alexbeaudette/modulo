"""Optional fixture regeneration in the installed Python V5 development env.

Normal standalone builds/tests only read the resulting small text fixture.
Run this explicitly from the source repository; it is never a runtime import.
"""
from pathlib import Path
import hashlib
import importlib
import math
import platform
import json
import subprocess
import sys
import numpy as np
import planner_core
from planner_core.common import PlannerGeometry, PlannerState, GridMap, CollisionConfig, OccupancyGridCollisionChecker
from planner_core.v5.config import V5LaneConfig
from planner_core.v5.approach import ApproachRegion, SetupPose, GoalExit
from planner_core.v5.circulation import route_field_for_region
from planner_core.v4.planner import V4ReplayParameters
from planner_core.v5.traffic_lanes import WestAisleLanePolicy, with_lane_policy

g = PlannerGeometry()
width = height = 160
data = np.zeros((height, width), dtype=np.int8)
data[40:90, 70] = 100
data[115:120, 110:116] = -1
origin_x, origin_y, origin_yaw = -5.0, 3.0, 0.2
c, s = math.cos(origin_yaw), math.sin(origin_yaw)
def state(x, y, yaw, gamma):
    return PlannerState(origin_x+c*x-s*y, origin_y+s*x+c*y, yaw+origin_yaw+gamma, yaw+origin_yaw)
states = [state(30., 25., .3, .1), state(26., 10., 0., -.05)]
setups = tuple(SetupPose(i, q, GoalExit(i, 'reference', (1., 1., 1.), (0., 0., 0.), 1, q, 0.))
               for i, q in enumerate(states))
region = ApproachRegion(states[0], 1, setups, g, 3., 1.5, math.radians(10), math.radians(20),
                        2, 2, {}, 0., 8.)
grid = GridMap(width, height, .25, origin_x, origin_y, origin_yaw, tuple(map(int, data.ravel())))
checker = OccupancyGridCollisionChecker(grid, CollisionConfig(.15, 100, math.radians(68.75)))
west = '--west' in sys.argv[1:]
if west:
    checker = with_lane_policy(checker, WestAisleLanePolicy(3., 20., 3., 40., ((20., 23.),)))
field = route_field_for_region(region, checker, g, V5LaneConfig(), V4ReplayParameters())

def fnv(data):
    value = 1469598103934665603
    for byte in data:
        value = ((value ^ int(byte)) * 1099511628211) & ((1 << 64)-1)
    return value
free_hash = fnv(field.free.astype(np.uint8).ravel())
sources = sorted((j*field.width+i)*field.bins+k for i, j, k in field.goal_source_nodes)
source_hash = fnv(b''.join(int(v).to_bytes(8, 'little') for v in sources))
finite = field.values[np.isfinite(field.values)]
queries = []
for index in range(80):
    x = 2.25 + ((index * 13) % 36)
    y = 2.75 + ((index * 7) % 35)
    wx, wy = origin_x+c*x-s*y, origin_y+s*x+c*y
    yaw = origin_yaw+(index % 16)*math.pi/8 + (.031 if index%3 else 0.)
    queries.append((wx, wy, yaw, field.query(wx, wy, yaw)))
for x, y, yaw in ((0., 0., 0.), (40., 30., 0.), (1.5, 1.5, -.01), (20.5, 25.5, 2*math.pi+.2)):
    wx, wy = origin_x+c*x-s*y, origin_y+s*x+c*y
    queries.append((wx, wy, yaw, field.query(wx, wy, yaw)))
output = Path(__file__).resolve().parent / 'data' / ('point_route_python_west_reference.txt' if west else 'point_route_python_reference.txt')
output.parent.mkdir(parents=True, exist_ok=True)
with output.open('w', encoding='utf-8', newline='\n') as stream:
    stream.write('V5_POINT_ROUTE_PYTHON_REFERENCE1\n')
    stream.write(f'{field.width} {field.height} {field.bins} {np.count_nonzero(field.free)} {finite.size} {len(sources)} {free_hash} {source_hash}\n')
    stream.write(f'{finite.sum():.17g} {(finite*finite).sum():.17g}\n')
    stream.write(f'{len(queries)}\n')
    for row in queries:
        stream.write(' '.join(f'{value:.17g}' for value in row)+'\n')
metadata = dict(schema='point-route-reference/v1', python=platform.python_version(),
                planner_core_origin=planner_core.__file__,
                commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                scope='default global point guide only; no mission success or latency qualification',
                free_cells=int(np.count_nonzero(field.free)), finite_nodes=int(finite.size),
                checked_window_sources=len(sources), queries=len(queries))
metadata['advisory_west_aisle'] = west
metadata['python_source_sha256'] = {
    name: hashlib.sha256(Path(importlib.import_module(name).__file__).read_bytes()).hexdigest()
    for name in ('planner_core.common.collision', 'planner_core.common.geometry',
                 'planner_core.v5.circulation', 'planner_core.v5.articulated_route',
                 'planner_core.v5.approach', 'planner_core.v5.config')
}
output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
print(json.dumps(metadata))
