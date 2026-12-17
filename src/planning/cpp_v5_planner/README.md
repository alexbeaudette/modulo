# C++ V5 trailer planner

`cpp_v5_planner` is a separate native planner choice for trailer-equipped
AgileX sessions. Select **Trailer parking (C++ V5)** in the GUI's Planner
dropdown. C++ V5 is the default for trailer sessions and `planner:=auto`.
Python V5 remains selectable explicitly.

The ROS node, map preparation, articulated solver, physical replay and
reference conversion are C++17. Python is used by development audits and the
existing controller test harness, not by the deployed planner. The package
builds its versioned source copy locally; it does not use a sibling checkout,
a Windows binary, a Python worker or a downloaded planning library.

```bash
./scripts/build.sh sim
./scripts/test_software.sh planner
./launch_terminals.sh sim trailer:=true planner:=cpp_v5_planner
# Or open the normal GUI and select Trailer parking (C++ V5).
```

For a selective ROS build:

```bash
colcon build --symlink-install --base-paths src --packages-up-to cpp_v5_planner agilex_bringup
source install/local_setup.bash
ros2 launch agilex_bringup agilex.launch.py sim:=true planner:=cpp_v5_planner
```

The repository scripts use distribution-specific build/install directories;
see `docs/building.md`. Rebuild the simulator too if it is not installed.

## Preserved AgileX contract

Shared defaults follow `planner/config/v5_planner.param.yaml`. The C++ reverse
entry experiment is off by default.

- Rear hitch at -0.28 m in signed planner coordinates, L1=0.65 m, L2=2.82 m,
  body geometry and 0.10 m collision padding. Scaling remains L2/8.
- Lane driving and its start recovery are bypassed by default. Direct search
  starts at the measured truck pose, trailer articulation, steering and gear.
- Steering is limited to 21 degrees and reference forward/reverse speed to 0.3 m/s.
  V5 normally plans within 68.75 degrees of articulation. If the measured
  start is bent farther, search and replay use the starting magnitude for
  that plan, capped at 80 degrees by `maximum_articulation_deg`.
- Normal goals preserve trailer heading and accept either arrival gear;
  bay-specific gear tags remain authoritative. Parallel targets retain the
  existing either-facing policy without enabling the yard's coupled search.
- The primary direct tier searches single-gear F/R before two-gear FR/RF.
  The single-gear pass can use half the primary time/evaluations; the rest is
  retained for shunts if it finds no valid solution. Arrival gear is ranked by
  seed residual, without a reverse-arrival preference; explicit requested or
  bay-tagged arrival restrictions still apply. Only an unsuccessful primary tier
  permits RFR/FRF, with the last 60 seconds of the 80-second direct allowance
  reserved for it. Each tier allows 20,000 evaluations.
- If direct search fails, Hybrid A* can expand up to 500,000 states
  (`fallback_expansions`) in up to 150 seconds (`fallback_time_budget_s`).
  The 180-second deadline (`total_seconds`) includes the earlier stages.
  The fallback returns as soon as it finds a solution. The offline equivalents
  are `--fallback-expansions`, `--fallback-seconds`, and `--seconds`.
- Seeds include 21- and 15-degree turns. The coarse objective uses 12 clearance
  samples per section and 0.35 m real-unit rollout. Accepted controls always
  use fine reconstruction and complete replay, followed by real-unit replay.
- Matched truck `agilex_msgs/Trajectory` and trailer `nav_msgs/Path` messages
  have identical stamps, frame and count, using reliable transient-local QoS.
  One gear segment is published at a time. Coincident stationary samples are
  merged; ordinary speeds retain the 0.1 m/s floor and segment ends are zero.
- Stopped handovers, final goal/stall/deviation replans, app map/LiDAR collision
  stop toggles and predicted-body stopping retain the Python node's contract.
  Planning cancellation and request generations prevent stale results from
  replacing a newer goal. The node is named `planner` for session discovery.

Algorithm/geometry/topic parameter changes require restarting the node. The
existing execution and collision-stop controls can be changed while it runs.
Runtime stop supervision is independent of the planner's physical validation.

## Experimental reverse entry for parallel parking

`arrival_direction: reverse` constrains the final gear. Even a short reverse
correction after driving into the bay satisfies that constraint.

To try backing into the bay, add `--prefer-reverse-entry` to the offline
command below, or set `prefer_reverse_entry: true` in the C++ planner
parameters and restart the node. Leave `arrival_direction: any` to allow
the ordinary search to choose either gear if the experiment fails.

The planner tries a forward pass, a long reverse into the bay, a forward
straightening move and a final reverse. It uses ramped steering for these
candidates. The target must be ahead and offset sideways, with trailer
headings within 20 degrees. This works with saved test spots and placed
goals. A forward-only arrival skips the attempt.

The first gear change must put the trailer axle at least half a trailer
wheelbase past the goal and at least one trailer width off the goal line.
The reverse leg must bring it back to or beyond the goal station and within
half a trailer width of that line. The usual collision, articulation, timing
and final pose checks still apply. This attempt uses up to a quarter of the
primary search budget. If it fails, normal planning continues. A successful
attempt appears as `direct_FRFR` and can travel considerably farther.

## Tests and offline use

The normal planner software gate runs native CTest suites and real-node
forward/reverse reference/supervision tests on isolated ROS domains, followed
by Python regression/audit tests. No vehicle drivers are started by those tests.
Independent audits compare occupancy cells, native controls, final parking and
reference conversion with the original AgileX Python implementation.

Build the ROS-free library, offline executable and native tests separately:

```bash
cmake -S src/planning/cpp_v5_planner -B .cache/cpp_v5_native \
  -DCPP_V5_WITH_ROS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build .cache/cpp_v5_native --parallel 3
ctest --test-dir .cache/cpp_v5_native --output-on-failure
.cache/cpp_v5_native/cpp_v5_plan_offline \
  --map maps/lab_T_map_oct_21/lanelet2_map.osm \
  --start 2.89 -0.04 -2.9 --goal 6.07 8.42 -82.5 --output /tmp/cpp_v5_lab
```

The offline CLI uses degrees for input headings and exports native scaled
controls/states/timing plus real-unit `.robot.json` and `.reference.csv`.
An output prefix must be fresh. `--dump-map FILE` exports a map without search.
Set `CPP_V5_OFFLINE` to this executable to run
`python3 -m pytest tests/test_cpp_v5_planner.py -q` against installed Python
planner packages.

Replay its real reference through the existing MPC/actuator diagnostic:

```bash
OPENBLAS_NUM_THREADS=1 python3 scripts/check_parking_mpc.py \
  --native-reference /tmp/cpp_v5_lab.reference.csv
```

The numerical optimizer and native search differ from Python's SciPy solver.
Valid output must satisfy the same physical contracts, but trajectory identity
and identical convergence are not claimed. The research yard's 84-case result
does not qualify AgileX maps, tracking, hardware or Jetson latency. See
`ORIGIN.json` for the copied source identity and local changes.

## Integration check, 24 November 2026

The package and real ROS node built in an isolated ROS 2 Humble/GCC 11.4
overlay. All ten CTest suites passed, including real-node forward/reverse
reference pairing, map/LiDAR toggles, superseded-goal cancellation and shutdown
during planning. Fifty-three focused Python tests passed, including the actual
Qt dropdown in simulation and robot modes and independent map/control/reference
audits against the unchanged AgileX Python implementation.

One fresh lab-T FR reference, from truck `(2.89, -0.04, -2.9 degrees)` to trailer
goal `(6.07, 8.42, -82.5 degrees)`, passed original Python dense replay and real
parking acceptance. It also completed the existing MPC/measured-actuator-model
diagnostic without replanning: segment maximum tracking errors were 0.017 m and
0.087 m; final error was 0.087 m and 0.29 degrees. The native planning canary
used a 15-second total cap, 12-second direct cap and no longer-family tier;
the separate bounded native tests cover the conditional RFR/FRF tier.

This is a static map/kinematic integration check. Hardware operation, Jetson
latency and the complete lab manoeuvre matrix remain separate qualifications.
