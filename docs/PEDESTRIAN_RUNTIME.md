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

`pedestrian_runtime.py` replaces its dynamic obstacle layer with each fresh
snapshot, including an empty one. It does not accumulate or indefinitely expand
past detections. Unavailable observations retain the last layer and force a
stop. It reuses `YieldSupervisor`'s speed envelope and measured-stop/clear dwell.
It compares nominal and reduced-speed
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
planning result alone never releases the vehicle. Fresh observations assess every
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
./launch.sh
```

Choose **Simulation**, **Trailer off**, **Truck parking (Hybrid A*)**, **Truck
MPC**. In **LAB PEDESTRIANS**, enter the sensor URL and load the alignment for the
selected map. Turn on **Pedestrian protection**, or choose **Configure protection…**.
The dialog shows the current map, alignment and URL; review its policy/cloud
settings or load an existing profile, then **Save and enable protection**.
Simulation initially uses `pedestrian.example.json`. Robot mode initially uses
`pedestrian.robot-draft.json` when no profile has been saved. This is an explicit
draft using the operator's provisional bounds below, not a measured Hunter
calibration. Its assumption notes are preserved in the saved/recorded runtime
configuration, and the app labels it as a draft. The app never converts an
imported simulation profile to Robot or marks a candidate alignment verified.
Validation failures stay visible in the
dialog and produce an explicit error popup, leaving protection off. The dialog
shows the session mode and explains simulation-profile and candidate-alignment
blockers in plain language. Saved policies can be reused by the toggle,
which binds them to the current map, alignment bytes and URL on each activation.

The toggle is available only with the session stopped. Its checked state means
the session manager accepted the configuration; the separate runtime status
confirms the supervisor heartbeat after Engage. The card displays **OFF · display
only**, **waiting for Engage**, live state/speed cap, or a red supervisor fault.
Connecting the detection display does not enable protection. Changing the
display URL/alignment after configuring does not change the running supervisor;
stop and configure protection again to use the new settings. The card shows
the supervisor's configured URL and alignment separately from display inputs.

The session passes an explicit `pedestrian_config` to both planning and control.
Turning protection off passes `pedestrian_config:=disabled`, overriding any inherited
environment setting. This preserves ordinary driving without the pedestrian
supervisor; ROS Humble rejects a literal empty `name:=` command-line argument.
`AGILEX_PEDESTRIAN_CONFIG` remains supported as an initial
session setting. A direct launch also accepts
`pedestrian_config:=/absolute/path/to/config.json`; use the managed app session
for its session-owned inhibit heartbeat and release permission. Start, Engage
and set a goal as usual. The app's LAB PEDESTRIANS card displays the actual
supervisor heartbeat, source health, speed cap, hold reason and detour state.
An unsupported planner/controller/trailer combination fails validation before
any session processes start. Map/alignment hashes and deployment are checked
again by motion-component preflight. Empty configuration means disabled.
Protected simulation receives the same session-owned inhibit heartbeat used by
the supervisor in robot mode, including through stopped holds and release.

When a map is local, loading its pedestrian alignment saves the original JSON
bytes to `<map folder>/pedestrian_alignment.json`. Selecting that map restores
this file without relying on app preferences. Existing per-map app preferences
are migrated when the map is next selected. The app preserves candidate/verified
metadata and all provenance fields; saving beside a map never qualifies a
candidate alignment for control. If the map is unavailable locally, the display
keeps the external file preference instead.

Both alignment and experiment-profile pickers use an app-owned Qt dialog,
parented to the app/configuration window, rather than the native desktop picker.
The alignment picker starts at the current map's saved alignment. Visibility,
selection and cancellation are exercised with the actual Qt file dialog.

For `generated/lab_map_straight_nov30`, the operator confirmed the live alignment
check on November 30 and supplied a screenshot. The map's saved alignment now
records `physical_validation: verified` with `basis: operator_confirmation` and
the exact map hash. Its original transform, cloud residuals and cloud hashes
remain unchanged. No independent numerical position-error measurement was
inferred from the screenshot. The original candidate export remains intact.
The app displays this map copy as verified. Its robot draft was bound to the
map, alignment hash and configured sensor URL; planning/control preflight
passed without starting either component. The app/alignment/configuration gate
passed 71 tests, including file-picker selection and cancellation.

### Robot draft assumptions

The November 30 operator requested a 0.30 m fallback person radius, 1.0 m/s
person motion bound, and estimated 0.10 m position uncertainty. These are saved
as assumptions in the robot draft. The draft uses 0.5 m/s² braking, matching
the existing Truck MPC numerical acceleration limit; this is not a measurement
of chassis braking. A reported roughly 0.05 m physical stop without measured
initial speed/delay is insufficient to calculate a guaranteed braking bound.
At 0.5 m/s, the draft braking term alone is 0.25 m. Existing 0.5 s reaction
allowance, 0.5 s acquisition-age assumption, 0.20 m stopping margin and 0.15 m
tracking allowance remain. The stopping calculation at 0.5 m/s is 0.70 m before
additional body/person uncertainty and motion forecasts. Reaction allowance is
used in prediction; it does not cause the controller to wait before stopping.

Tracking allowance covers departures of the actual truck/localization from the
predicted route corridor. It remains relevant even when a person is positioned
accurately. Onboard associated LiDAR points may enlarge the 0.30 m fallback;
they never shrink it or qualify missing detections as clear. Position error and
person motion during observation age are added separately.

The supervisor's HTTP poll interval is now 0.05 s, matching the 20 Hz supervisor
and controller cadence. HTTP response time, source detector rate and scheduling
add latency. This changes polling responsiveness, not the assumed stopping
allowance. Repeated batches still cannot extend expiry, and source/supervisor
loss and manual release gates remain enforced.

The current helper emits `acquisition_age_s: null`. To measure true age, preserve
the original LiDAR acquisition timestamp through detection/transport, synchronize
the source and robot clocks with a known error bound, and compare that timestamp
with robot receipt time. Add clock uncertainty and an allowance for observed
load/jitter when establishing a bound. A fresh result/header timestamp or fast
HTTP response alone does not establish acquisition freshness.

A read-only 12-request sample of the configured lab feed on November 30 had a
maximum HTTP round trip of 0.00621 s and maximum reported detection-header age
plus round trip of 0.10711 s. All requests succeeded; acquisition age was absent
in every response. These are short-sample observations, not latency bounds.

The draft/polling follow-up passed 60 app/configuration tests and 49 ROS-chain/
HTTP tests. Additional forward/reverse near-body intrusion checks passed with
zero applied simulator targets after 0.06150 s / 0.10987 s respectively from the
synthetic HTTP detection change. These times exclude real acquisition/detection
and physical chassis stopping. The checks retain earlier-obstacle slowdown,
source/supervisor dropout, stopped hold, path preservation and explicit release.

## Clearance and restart

A fresh empty scene permits normal route execution without a manual pedestrian
release. Detected people slow or stop the truck when their current enlarged
footprints or motion forecasts conflict with its continuing swept route. People
outside those envelopes do not inhibit motion merely because they are detected.
Position, observation-age, tracking and braking margins still apply.

After a stop, the truck commits to measured rest, then resumes automatically
only after fresh observations show no continuing-route conflict for
`clear_hold_s`. A returning conflict, unavailable data or session inhibition
interrupts clearance. New goals, gear legs and replacement paths undergo the
same collision checks without requiring an operator-clear assertion. Pending
detour searches retain the hold until a result or timeout. Missing or stale
source data, odometry, session permission or supervisor heartbeat still stops
execution. The supervisor does not engage the chassis itself.

The source still reports `qualified_clear=false`: the lab protocol does not
certify acquisition health or detection coverage. Automatic recovery uses
current detections and a clear dwell under the configured experiment assumptions;
it is not a physical collision-freedom claim. This policy replaces the former
per-route manual clearance and indefinitely growing historical occupancy.

If initial planning failed and no route exists, fresh observations automatically
clear obsolete dynamic occupancy. Resend the goal to retry planning. Planning
failures remain visible, and a persistent start collision still needs the static
map, measured pose/alignment and current detections checked.

Use **Reset pedestrian source** after a source restart/reorder. It resets source
continuity; motion remains held until fresh observations, measured rest and the
clear dwell pass. `/safety/pedestrian/release` remains a compatibility service
for refreshing observations at fresh measured rest in an engaged session. It
cannot override current obstacles, pending planning or the clear dwell, and is
not required for normal driving. The app hides the manual-release button when
the supervisor does not request it.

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

Automatic-clearance validation on 30 November 2026 on Linux/ROS Lyrical: the
affected planner, interfaces, MPC, bringup, app and simulator rebuilt successfully.
All seven localhost HTTP/ROS chain tests passed, including the normal managed
app launch in both gears with protection on and off, collision holds, automatic
clearance, source dropout/recovery and supervisor replacement. The native CTest
gate passed. Offline runtime/configuration/yield and GUI status tests passed,
as did the launch/controller/obstacle guards. The broader GUI suite's four
mouse/Enter save-button tests could not run because `PySide6.QtTest` is absent;
one unrelated GUI test skipped for an optional dependency. Physical hardware
stopping and detection coverage were not tested by these simulator checks.

Historical validation before automatic clearance on 30 November 2026 on
Linux/ROS Humble: **341 passed, no skips** in
82.73 s, plus the native CTest gate passed. The affected interfaces, app,
bringup, native truck planner, Truck MPC and simulator built successfully.
The combined scope includes source/runtime/configuration/launch checks, Qt
toggle and configuration-dialog checks, session-manager regressions, native
planner wrapper, pedestrian ROS chain and existing truck controller ROS chain.
Python compile checks, shell syntax checks and `git diff --check` passed.
The environment emitted existing SciPy/NumPy version/deprecation warnings.
Ruff and the unrelated complete-stack test profiles were not run.

Both gears exercised actual localhost HTTP -> native ROS planner -> Truck MPC
-> simulator actuator commands: initial hold/release, person detection, hold
past the planner stall interval, disappearing detections, source dropout and
recovery, supervisor destruction/restart, and explicit release. Supervisor
loss produced zero on both the final control topic and the simulator's applied
speed target while preserving the reference and route progress. A separate
adapter test expires the heartbeat between computation and final publication.
Two additional tests use the real app session service and its normal Start /
Engage / Release / Stop launch subprocesses in forward and reverse, verifying
that protected simulation receives session permission throughout the hold.
These runs use synthetic geometry and assumptions; no CAN or physical sensor
drivers were started, and no physical stopping/calibration claim follows.

Follow-up validation corrected a protection-OFF startup regression: the initial
managed tests covered configured protection and missed Humble rejecting an empty
CLI value. The app now sends the explicit `disabled` sentinel. Real CLI parsing
and robot-component preflight pass for TF, CAN, LiDAR, IMU, localization and
visualization without starting drivers. Managed simulator launches now test both
unchecked (ordinary motion without a supervisor, even with an inherited config)
and checked (pedestrian hold/release) in both gears. The follow-up gates passed:
43 app/alignment/launch checks, 48 session checks, and 50 configuration/controller/
managed-launch checks. Alignment migration preserves exact JSON bytes and
restores from the map folder without app preferences.

Target checks (after the build and sourcing its install):

```bash
ctest --test-dir build/$ROS_DISTRO/truck_hybrid_astar --output-on-failure
export TRUCK_PEDESTRIAN_TEST_BINARY="$PWD/build/$ROS_DISTRO/truck_hybrid_astar/truck_pedestrian_gate_test"
# Use an isolated ROS domain. All HTTP fixtures bind localhost.
export ROS_DOMAIN_ID=176
python3 -m pytest -q \
  tests/test_pedestrian_source.py tests/test_pedestrian_runtime.py \
  tests/test_pedestrian_config.py tests/test_pedestrian_launch.py \
  tests/test_truck_mpc_yield.py tests/test_app_pedestrian_status.py \
  tests/test_app.py tests/test_gui_session.py \
  tests/test_obstacle_layer.py tests/test_obstacle_monitor.py \
  tests/test_yield_supervisor.py tests/test_obstacle_yield_replay.py \
  tests/test_truck_pedestrian_planner.py tests/test_human_presence.py \
  tests/test_pedestrian_alignment.py tests/test_pedestrian_ros_chain.py \
  tests/control/truck_mpc/test_ros_chain.py \
  --basetemp .cache/pytest/pedestrian-ros -p no:cacheprovider
```

The recorded run additionally restricted CycloneDDS to `lo`, disabled multicast,
used `127.0.0.1` as its discovery peer and set `ParticipantIndex=auto`. It used
`ROS_LOCALHOST_ONLY=0` because the machine's inherited DDS configuration already
selected `lo`; enabling both produced a duplicate-interface error. ROS/HTTP
tests require local socket access; a sandbox denying sockets cannot run them.

Trailer operation and the other controller choices are not connected by this
first implementation. The observation source, yield policy and obstacle-box
contract can be reused, but attached execution must supply both body sweeps,
its controller application guard and its planner adapter before enabling it.
