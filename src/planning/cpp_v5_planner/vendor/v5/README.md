# Standalone C++ V5 port

An independent C++17 library and executable under development. Copy this whole
directory to build it without this repository, Python, ROS, CarSim, or the
controller repository. Only CMake, a C++17 compiler, and its standard runtime
are required. No package downloads are performed by the build.

**Status: executable research port, not a qualified replacement for
Python V5.** The target is all yard missions with planning latency of a few
seconds. Coverage and measured latency are specific to the declared matrix in
the repository qualification record (or `QUALIFICATION.md` in a handoff archive).
Every result records `v5_parity_qualified: false`.

The first three real-yard checks (U12, L01, D10) passed in 1.20–1.31 s of native
planning and 1.47–1.58 s per native process. They used explicit global
circulation, 10% declared occupancy, the long trailer, a 0.10 m reserve and a
15 s total diagnostic budget. Independent Python audits passed both planning
and original physical certificates. This is three static planning examples,
not all-yard/default-policy or controller qualification; see the repository
qualification record for complete timing scope and evidence.

## Build and run

With CMake on PATH:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

Windows Visual Studio example:

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --parallel 4
build\Release\v5_plan.exe --demo reverse --output results\reverse_001
build\Release\v5_plan.exe --demo lane --output results\lane_001
build\Release\v5_plan.exe --request mission.v5 --output results\mission_001
build\Release\v5_plan.exe --request mission.v5 --parallel-schedule staged-first --output results\fast_001
```

With a single-configuration generator, the executable is `build/v5_plan`.
Use a fresh output prefix for each invocation: existing result files are never
overwritten. Successful runs write JSON and a dense, timed CSV. Failed runs
write JSON and return exit code 1; invalid inputs return 2. Failure output
does not contain an accepted trajectory. `--help` lists the audit/probe modes.

The checked build explicitly requests `/O2`, `NDEBUG`, and `/EHsc` on MSVC in
Release. Do not use Debug timing as a speed comparison. Fast-math is not enabled.

`--parallel-schedule staged-first` is an explicit standalone execution-order
treatment. For eligible `coupled_then_staged` requests it tries the existing
parallel circulation handoff and staged lane/direct connector within four
seconds before the coupled escape/latch search. Failure discards that attempt's
controls and retains only diagnostics and elapsed time; the source schedule
continues under the original absolute mission deadline. Other bay families and
explicit coupled-only requests retain their ordinary execution. JSON reports
echo the selected schedule. The default remains `source`.
The staged handoff additionally matches articulation to its original ramped
parking setup using that setup's existing yaw tolerance. It retains the source
setup catalog, maps, final parking envelope and hard physical limits. Optional
refinement reserves measured time for the final complete-reference audit.

## Ported contracts and current limits

Implemented:

- Selected vehicle geometry, front hitch, trailer-rear-axle semantics, explicit
  forward/reverse direction, actual initial steering and switch history.
- Shared V5 exact truck arcs and four-iteration implicit-midpoint articulation.
- The same filled-body collision sample positions, inflated dimensions,
  unknown/outside occupancy semantics, and complete-body parking containment.
- Goal-out approach exits and forward-only global/automatic/regional circulation
  with adaptive primitives, physical steering ramps, a 32-heading point route
  field and the map-derived advisory west-aisle preference.
- Exact regional handoffs, bounded settled/permissive alternatives, original
  predecessor restoration and shared regional search budgets.
- Aisle-only then optional empty-space start recovery with the actual incoming
  gear, steering and minimum switch history retained.
- Coupled parallel search with fresh goal-out escapes, validated reverse tails,
  expanded-state entry/latch connectors, flexible parking goals and bounded
  coupled-then-staged scheduling. Its five entry families include straight R,
  three-section R, FR, RFR and FRFR with source windows and opportunity budgets.
- Three-section R/FR goal-out shooting, explicit stationary steering intervals,
  forward counterparts for explicitly requested forward arrivals, and a native
  articulated Hybrid A* fallback.
- Normal direct shooting retains its global 8,000 parameter-row limit, including
  Jacobian rows, with 160/12 non-Jacobian evaluations for each coarse/polish
  solve. Deterministic, optimized-base Gaussian and uniform phases are ordered;
  local footprint anchors spend only the same seed's remaining credit. The
  native solver uses bounded damped least squares, rather than SciPy TRF.
- Exact stage boundaries, replay-checked steering-stop removal, acceleration,
  braking, steering-rate/lateral timing, stopped cusps and independent dense
  mission replay. Physical checks always apply; transit and parking restrictions
  follow the declared lane, recovery, coupled-parallel and staged contracts.
- A reusable C++ API, CLI, CTest suite and repository-side independent Python
  verifier. Python is used only for development verification and exporting
  existing yard fixtures, never by the solver executable.

Qualification beyond the declared static matrix requires:

- Source-equivalent nonlinear TRF convergence, complete seed/solver parity
  qualification, fallback restart and both existing
  driving refinement passes.
- Complete configuration/map construction parity, independent physical/reserve
  checks for those configurations, dynamic cases and controller canaries.

`circulation_strategy` accepts `global`, `regional` or `auto`. Explicit regional
planning requires semantic road metadata; auto retains the source's global
fallback when metadata is absent. Parallel planning requires the target-space
registry. Unknown policies fail explicitly.
The native search has different queue/discretization details from the Python
search; the direct numerical optimizer is dependency-free bounded damped least
squares rather than SciPy TRF. Stochastic streams and some seed catalogs differ;
native collision repair can test a retained coarse candidate before polish.
These choices need
mission-level qualification even though physical kernels and final acceptance
are independently tested. This is not a cached-trajectory playback system.

## C++ API

```cpp
#include <v5/planner.hpp>

v5::Request request;  // Populate all grids, geometry, start, goal, limits.
v5::PlanResult result = v5::plan(request);
if (result.success && result.replay.valid) {
  // result.trajectory and result.reference are the accepted output.
}
```

`Grid` cells are row-major signed occupancy values. All three grids must share
dimensions, origin, yaw and resolution. They are immutable snapshots per call.
The caller constructs the transit grid with bays blocked and the parking grid
with remote bays blocked. Version 2 additionally carries the complete semantic
road/space registry, occupancy labels, target, radius and advisory metadata.
The caller still supplies prepared physical/restriction grids. Do not interpret
an empty transit mask as an independently derived yard traffic policy.

`Control::steering` is the target applied through the spatially rate-limited
rollout. Published controls are fine intervals. Zero-distance controls carry
an explicit direction and positive stationary steering duration. Replay fills
missing states or compares supplied states at `1e-9`; it never repairs them.
`Approach::exit_controls` contains coarse seed sections, not executable output.

Install a reusable library:

```sh
cmake --install build --config Release --prefix install
```

Consumers use `find_package(v5 CONFIG REQUIRED)` and link `v5::v5_planner`.

## Request format

Version 1 remains readable. Both versions use a strict whitespace-separated
format; all angles are radians,
distances metres, durations seconds, booleans `0`/`1`. Unknown sections,
truncated cells, invalid geometry, nonfinite values, negative work counts and
trailing tokens are rejected.

```text
V5_REQUEST 1
CASE "identifier"
GEOMETRY L1 hitch L2 truck_width truck_front truck_rear trailer_width trailer_front trailer_rear margin
LIMITS steering articulation steering_per_m stationary_rate minimum_switch_distance replay_resolution body_sample_resolution obstacle_threshold
START x1 y1 psi1 psi2 steering direction distance_since_switch
GOAL trailer_origin_x trailer_origin_y yaw min_long max_long min_lat max_lat articulation yaw_tolerance steering nominal_polarity require_yaw either_yaw arrival_direction
CONFIG total_s lane_s direct_s fallback_s lane_expansions fallback_expansions seed lane direct fallback refinement lane_weight steering_magnitude_weight circulation_strategy bay_kind direct_rows evaluations_per_seed
TIMING forward_speed reverse_speed acceleration deceleration steering_rate lateral_acceleration
GRID physical width height resolution origin_x origin_y origin_yaw
... width*height occupancy values ...
GRID transit width height resolution origin_x origin_y origin_yaw
... occupancy values ...
GRID parking width height resolution origin_x origin_y origin_yaw
... occupancy values ...
END
```

Version 2 changes the first line to `V5_REQUEST 2` and inserts the following
sections after `TIMING`, before the three grids:

```text
POLICY recovery_policy recovery_seconds recovery_expansions parallel_policy coupled_seconds parallel_expansions lane_failure_policy
ROADS count
ROAD "id" "kind" "x_or_y_axis" min_x max_x min_y max_y
... one ROAD row per declared road ...
SPACES count
SPACE "id" "family" occupied vertex_count x1 y1 x2 y2 ...
... one SPACE row per declared space ...
TARGET "space_id"
NEIGHBOURHOOD radius_metres_or_minus_one_for_disabled
LANE_POLICY enabled [if_enabled: min_x max_x min_y max_y junction_count low1 high1 ...]
```

Recovery policies are `off`, `aisles`, or `aisles_then_empty_spaces`;
parallel policies are `coupled` or `coupled_then_staged`; lane-failure policies
are `fail` or `plan_from_start`. The latter restores the exact original state
and discards all losing lane/recovery controls. Recovery tier budgets and
post-recovery lane budgets retain their source meanings, while all work shares
the mission deadline. Coupled callbacks use solver-time and per-variant/exit
opportunity limits; the ordinary direct connector's global row limit is a
different contract.

Goal bounds contain **both complete inflated bodies** in the nominal trailer
frame; they are not an axle-position tolerance. Arrival direction is explicit
`+1`/`-1`; `0` is reserved for an explicitly supplied either-arrival contract.

## Verification and provenance

CTest covers physical propagation, sampled collision, parking containment,
switch history, replay disagreements, independent timing checks, search,
goal-out shooting and the complete native pipeline. The point-field fixture
was generated from existing Python V5, with source/environment hashes stored
beside it; normal CTest does not invoke Python.

The repository-side `experiments.v5.verify_cpp_standalone` compares actual
native propagation and state/goal probes with shared Python implementations and
can independently audit an exported accepted CSV without changing its states,
controls or timing. Geometric audit mode `--audit mission.v5 result.csv PREFIX`
also checks supplied timing against the native reference law.

`third_party/native_search/provenance.json` records the source snapshot and
retained license notices. The original native and Python planners are unchanged.
See the repository's `docs/V5_CPP_STANDALONE.md` for the current qualification
record and remaining all-yard work.
