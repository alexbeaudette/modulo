"""Optional offline source-reference generation; normal CTest needs no Python."""
from pathlib import Path
import hashlib
import json
import math
from planner_core.common import PlannerGeometry, PlannerState
from planner_core.hybrid_astar.reeds_shepp import ReedsSheppStateSpace
from planner_core.cpp_hybrid_astar_v4.rs_seeds import rs_prefix_options
from planner_core.cpp_hybrid_astar_v4.variants import V4_MANEUVER_VARIANTS
import planner_core.hybrid_astar.reeds_shepp as rs_module
import planner_core.cpp_hybrid_astar_v4.rs_seeds as seed_module

geometry = PlannerGeometry()
steering = math.radians(25)
radius = geometry.truck_wheelbase / math.tan(steering)
pairs = [((1.,2.,.3),(12.,5.,1.1)),((-7.,3.,-1.3),(4.,-12.,2.4)),
         ((8.,-2.,2.1),(-4.,9.,-.4)),((0.,0.,.2),(18.,-4.,-1.7))]
space = ReedsSheppStateSpace(radius)
types = {'N': 0, 'L': 1, 'S': 2, 'R': 3}
allowed = {key: V4_MANEUVER_VARIANTS[key] for key in ('fr_3x3','rfr_2x2x3','frfr_2x2x2x3')}
output = Path(__file__).resolve().parent/'data'/'parallel_rs_python_reference.txt'
with output.open('w', encoding='utf-8', newline='\n') as stream:
    stream.write('V4_PARALLEL_RS_REFERENCE1\n')
    stream.write(f'{radius:.17g} {len(pairs)}\n')
    for start, target in pairs:
        paths = space.candidate_paths(start, target)
        stream.write(' '.join(f'{v:.17g}' for v in (*start,*target))+f' {len(paths)}\n')
        for path in paths:
            stream.write(f'{path.normalized_length:.17g} '+' '.join(str(types[k]) for k in path.segment_types)+' '+
                         ' '.join(f'{v:.17g}' for v in path.segment_lengths)+'\n')
        options = rs_prefix_options(PlannerState(*start,start[2]), PlannerState(*target,target[2]), allowed,
                                    geometry, steering_rad=steering, minimum_section_m=.1)
        stream.write(f'{len(options)}\n')
        for variant, lengths, values, distance in options:
            stream.write(f'{variant} {distance:.17g} {len(lengths)} '+' '.join(f'{v:.17g}' for v in (*lengths,*values))+'\n')
output.with_suffix('.json').write_text(json.dumps(dict(schema='v4-parallel-rs-reference/v1',
    scope='geometric signed RS candidates and source prefix fitting only; no articulated mission claim',
    python_source_sha256={module.__name__:hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                         for module in (rs_module,seed_module)}), indent=2)+'\n', encoding='utf-8')
print(output)
