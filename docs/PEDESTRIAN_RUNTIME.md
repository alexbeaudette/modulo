# Live pedestrian runtime

The first connected implementation targets the current **truck only, Truck
Hybrid A* + Truck MPC** experiment, in forward and reverse. It uses the
`Truck_Trailer_Planner_Controller` full_sim design: assess the continuing body
route; allow slowdown only after checking its changed arrival envelope; commit
to measured rest; retain the reference and original goal; attempt bounded
stopped obstacle detours; independently assess a replacement before release.

Full_sim's obstacle-detour activation currently requires ATTACHED mode, even
though its response monitor supports SOLO. The native truck planner implements
its own same-goal detour here. No thesis geometry, speeds, controller gains,
map policies or planner search parameters were copied or tuned.

## What is connected

`pedestrian_source.py` polls the existing node 3 HTTP helper in a daemon worker,
independently of Qt. It checks nonce, complete request age, increasing source
metadata, exact map name, source frame and alignment bytes. Repeated batches
cannot refresh expiry. Restart/reorder quarantines the source until an explicit
reset. Acquisition age and detection coverage remain unknown in this protocol.

`pedestrian_node.py` subscribes to measured map-frame rear-axle odometry and the
native signed trajectory. Its body dimensions are resolved from the same
planner parameter file. Continuous reference body enclosures include translation,
rotation and an explicit tracking allowance between samples, in either gear.
The forecast checks continuing travel even at rest; it never substitutes a
stationary footprint for the route. Route progress cannot jump a distant crossing
just because it is nearby in XY.

Fresh `/perception/obstacle_points` are transformed to map at their acquisition
stamp. Points in the configured height band and XY association radius enlarge
the lab person's conservative box. The configured fallback box is always
retained, including sparse, stale or unmatched clouds and TF failures. Nearby
walls can enlarge a box; this is conservative association, not a person
segmentation or tracking claim. The cloud does not prove that a missing person
has cleared the route. Person motion is represented by a configured isotropic
bound, not an invented measured velocity or array-index identity.

`pedestrian_runtime.py` retains unresolved occupied enclosures, growing them with
elapsed time and the explicit motion bound. It reuses `YieldSupervisor`'s speed
envelope and measured-stop/clear dwell. It compares nominal and reduced-speed
reachable corridors, including reaction and complete braking time. The Python
rectangle enclosure is equivalent to the active native planner's rear-axle
rectangle (same front/rear/width); it does not propagate another vehicle model.

Truck MPC is the command owner. A fresh decision caps its reference before the
solve, constrains its speeds and clamps the final speed-loop-compensated output.
Stops freeze projection, gear/cusp/presteer state and hold measured steering;
only solver state resets. Previous inputs come from actual actuator feedback.
A missing, invalid or older-than-0.3 s supervisor decision forces zero. No new
publisher competes on the control topic or session-owned auto-inhibit topic.
Existing CAN timeouts, manual priority, feedback inhibition and explicit chassis
re-engagement remain in force.

The native planner suppresses stall, goal-miss and segment handoff while yielded.
After measured rest and the configured persistence delay, the supervisor issues
a new detour generation. The planner copies static occupancy **and parking
metadata**, adds every grid cell touched by conservative pedestrian boxes, and
plans from measured state to the unchanged mission goal. Detours require the
full configured collision margin and dense replay. Failure retains the old
reference/hold. The supervisor bounds retries/cooldown and times out missing
results. Source loss immediately invalidates planner permission. A successful
planning result never releases the vehicle. Fresh observations assess every
replacement, including new obstacles introduced while search was running.

## Configure the experiment

Copy `src/bringup/agilex_bringup/config/pedestrian.example.json` to an experiment
configuration. Its numbers are **illustrative simulation assumptions**, not
measured Hunter braking, sensor latency, human motion or alignment guarantees.
The default example's moving-person envelope is deliberately large and may
prevent detours in a small lab. Do not reduce it merely to obtain a path.

Set the exact selected `map_id`, HTTP `source_url`, alignment path, and SHA-256
hashes of `lanelet2_map.osm` and the alignment JSON. Relative alignment paths
resolve against the configuration file. Validate alignment against physical
positions on that exact map and record `physical_validation: "verified"` only
after that check. An old candidate alignment is insufficient. Include its
maximum error in `position_uncertainty_m`; account for sensor error as well.

Resolve all policy bounds explicitly for the experiment, including measured
braking/reaction, tracking allowance, fallback person extent, motion uncertainty,
and a conservative acquisition-age bound. The age setting is an assumption;
the current source does not measure acquisition age. `deployment` must equal
`simulation` for simulator runs or `robot_experiment` for robot launches.
Changing that string alone does not qualify the physical assumptions.

On the Linux ROS machine, build the affected packages:

```bash
./scripts/build.sh sim
export AGILEX_PEDESTRIAN_CONFIG=/absolute/path/to/pedestrian-experiment.json
./launch.sh
```

Choose **Simulation**, **Trailer off**, **Truck parking (Hybrid A*)**, **Truck
MPC**. The environment variable reaches the app's separately launched planning
and control components. A direct launch also accepts
`pedestrian_config:=/absolute/path/to/config.json`; use the managed app session
for its session-owned inhibit heartbeat and release permission. Start, Engage
and set a goal as usual. The app's LAB PEDESTRIANS card displays the actual
supervisor heartbeat, source health, speed cap, hold reason and detour state.
An unsupported planner/controller/trailer combination fails preflight instead
of presenting an ineffective safety switch. Empty configuration means disabled.

## Clearance and restart

The current source always reports `qualified_clear=false`. An empty list,
disappearing marker, source reconnect, accepted detour or fresh heartbeat cannot
authorize restarting. At the initial held route and after each stop, check the
route physically, then use **Confirm route clear / release hold** in the app.
It calls `/safety/pedestrian/release` (Trigger). Release requires fresh source,
fresh measured rest, a retained route, no pending search, and an engaged managed
session. Current detections remain occupied; only unresolved historical boxes
are discarded by this explicit assertion. Route/forecast checks and the clear
dwell must still pass. A legitimate next gear segment preserves clearance;
new goals and replacement routes require release again.

Use **Reset pedestrian source** after a source restart/reorder. This resets
source continuity only; it does not erase obstacles, release the hold, engage
the chassis or resume motion. Wait for fresh data and check/release separately.

## Recorded evidence and checks

Recordings include pedestrian configuration/hashes, observation bounds/source
metadata, decisions/forecasts, planner packet/result, native references, measured
odometry and the final control command. Regenerate diagnostics from these
records without rerunning the sensor or planner. Requested speed caps are
unsigned; the final control topic carries the signed command, and odometry
records the actual measured response.

Offline gate from the installed AgileX Python environment:

```powershell
.cache/standalone_controller_env/Scripts/python.exe -m pytest -q tests/test_pedestrian_source.py tests/test_pedestrian_runtime.py tests/test_pedestrian_config.py tests/test_pedestrian_launch.py tests/test_truck_mpc_yield.py tests/test_app_pedestrian_status.py tests/test_obstacle_layer.py tests/test_obstacle_monitor.py tests/test_yield_supervisor.py tests/test_obstacle_yield_replay.py --basetemp .cache/pytest/pedestrian-runtime -p no:cacheprovider
```

Native `truck_pedestrian_gate_test` is included in the truck planner's CTest
targets. It checks protocol/heartbeat failures, conservative rasterization,
static-map immutability and an actual same-goal detour with dense replay.
`tests/test_truck_pedestrian_planner.py` also runs an explicitly provided
`TRUCK_PEDESTRIAN_TEST_BINARY`. The offline runtime tests drive the real local
MPC follower through the simulator's measured actuator model in both gears.
They establish software behavior under declared synthetic assumptions.

On Linux/ROS, additionally build and run the native CTest target, controller ROS
chain and pedestrian ROS chain tests. Verify GUI release/status with Qt. Windows
cannot validate ROS type generation, DDS/QoS communication, launch behavior or
the C++ ROS node. Hardware stopping distances, calibration, communication and
occlusion/detection coverage remain physical experiment prerequisites.

Validation on 30 November 2026: **296 passed, 2 skipped** in the installed
AgileX standalone environment. This combined the focused gate above with the
native executable wrapper, source/client/alignment checks, existing truck MPC
core/follower regressions and optional ROS/Qt modules. The two skips were the
ROS chain module (`rclpy` unavailable) and Qt app module (Qt unavailable).
The native C++ packet/overlay/detour executable was compiled with Visual Studio
and ran successfully; its ROS node was not compiled. Python compile checks and
`git diff --check` passed. Ruff and the complete Linux/ROS software gate were
not run because their tools are unavailable here. Imports were verified to
resolve to this checkout's bringup, truck MPC and simulator packages.

Target checks (after the build and sourcing its install):

```bash
colcon --log-base log/test_pedestrian test --build-base build/$ROS_DISTRO --packages-select truck_hybrid_astar
colcon test-result --test-result-base build/$ROS_DISTRO/truck_hybrid_astar --verbose
python3 -m pytest -q tests/test_pedestrian_ros_chain.py tests/control/truck_mpc/test_ros_chain.py tests/test_app.py --basetemp .cache/pytest/pedestrian-ros -p no:cacheprovider
```

Trailer operation and the other controller choices are not connected by this
first implementation. The observation source, yield policy and obstacle-box
contract can be reused, but attached execution must supply both body sweeps,
its controller application guard and its planner adapter before enabling it.
