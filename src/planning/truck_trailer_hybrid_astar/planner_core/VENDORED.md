# Vendored planner_core (V5 yard planner)

`planner_core/` here is a copy of the modules the V5 yard planner imports
from the research repository
`Truck_Trailer_Planner_Controller` (`src/planner_core/planner_core/`), taken at
commit `f158d23` ("Mission-failure runners: use spawn workers on Windows",
the V5 random-start fixes `557d3af` included), identical except for the
local changes listed below.

The native C++ library (`cpp_hybrid_astar_v2/cpp_agilex_planner`) is not
vendored: V5 loads it only for its coupled V4 parallel-bay policy, which the
`v5_planner` adapter switches off because that search only accepts a 30 deg
steering limit (this robot: 25 deg). The Python modules that reference it are
still here because V5 imports them.

Everything robot- or AgileX-specific lives in
`src/planning/truck_trailer_hybrid_astar/planner/planner/v5_adapter.py` (geometry, scaling, limits) and
`src/planning/truck_trailer_hybrid_astar/planner/planner/lanelet2_map.py` (map). Edit the files here only
for changes to V5 itself, and list each one under "Local changes".

## Local changes

- **Any-gear goals** (`v5/goals.py`, `v5/manoeuvre_search.py`, `v5/__init__.py`):
  `AnyGearGoalRegion` is a placed goal pose reached in either final gear.
  Its guidance targets are the pose arrived at forward and in reverse, so
  the approach region, the direct connector (R/FR and F/RF families) and the
  Hybrid A* fallback search both gears under one budget; the connector keeps
  the best valid manoeuvre. The adapter uses it unless a bay fixes the gear.
- **Gentler exit seeds** (`v5/config.py`, `v5/seeds.py`):
  `V5DirectConnectorConfig.exit_rs_steering_deg` (default `(25.0,)`, the
  upstream behaviour) lists the steering angles of the Reeds-Shepp prefixes
  in the exit seeds; the seeds of each angle take turns. The adapter uses
  25 and 15 deg (`direct_seed_steering_deg`).
- **Longer manoeuvres second** (`v5/config.py`, `v5/planner.py`):
  `V5DirectConnectorConfig.longer_families` (default empty, the upstream
  behaviour) is searched with a fresh evaluation budget only when `families`
  found nothing; the last `longer_families_seconds` of the direct time budget
  are kept for it. The adapter uses `("RFR", "FRF")` with 60 s
  (`direct_three_gear_s`).
- `common/geometry.py`: `trailer_front_overhang` default 0.395 (was 0.39).
- `cpp_hybrid_astar_v1/native.py`, `cpp_hybrid_astar_v2/native.py`: native
  library names `agilex_*` instead of `autoware_*` (the library is not
  vendored; see above).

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

The copy overwrites the local changes above; re-apply them afterwards (`git diff`
shows what the copy removed).

Then rebuild (`colcon build --symlink-install --packages-select planner_core planner`)
and run `python3 -m pytest src/planning/truck_trailer_hybrid_astar/planner/test -q`.
