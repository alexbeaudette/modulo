# Vendored planner_core (V5 yard planner)

`planner_core/` here is a **byte-identical copy** of the modules the V5 yard
planner imports from the research repository
`Truck_Trailer_Planner_Controller` (`src/planner_core/planner_core/`), taken at
commit `f158d23` ("Mission-failure runners: use spawn workers on Windows",
the V5 random-start fixes `557d3af` included).

The native C++ library (`cpp_hybrid_astar_v2/cpp_agilex_planner`) is not
vendored: V5 loads it only for its coupled V4 parallel-bay policy, which the
`v5_planner` adapter switches off because that search only accepts a 30 deg
steering limit (this robot: 25 deg). The Python modules that reference it are
still here because V5 imports them.

**Do not edit these files here.** Everything robot- or AgileX-specific lives
in `src/planning/truck_trailer_hybrid_astar/planner/planner/v5_adapter.py` (geometry, scaling, limits) and
`src/planning/truck_trailer_hybrid_astar/planner/planner/lanelet2_map.py` (map), so V5 itself stays identical to
the research version and can be re-synced by copying.

## What was copied

The static import closure of `planner_core.v5` (including function-level
imports), i.e. `planner_core/__init__.py` and the packages `common`,
`articulated_state_space`, `full_mission_repair`, `v4`, `v5`, `v5_gaussian`,
`cpp_hybrid_astar_v1/v2/v4`, `frenet_frame`, `hybrid_astar`, `learning`
(contract only) and the top-level modules they import. Research-only code
(diagnostics, experiments, yard simulator, learning pipelines, the labmate
standalone planner) was not copied.

## Re-syncing after V5 changes

```bash
SRC=~/Truck_Trailer_Planner_Controller/Truck_Trailer_Planner_Controller
# every vendored file still exists upstream with the same relative path:
cd ~/Documents/agilex_stack/src/planning/truck_trailer_hybrid_astar/planner_core
find planner_core -name '*.py' | while read f; do cp "$SRC/src/planner_core/$f" "$f"; done
# if V5 starts importing a module that is not here yet, copy it as well
# (the node fails at import with ModuleNotFoundError naming it).
```

Then rebuild (`colcon build --symlink-install --packages-select planner_core planner`)
and run `python3 -m pytest src/planning/truck_trailer_hybrid_astar/planner/test -q`.
