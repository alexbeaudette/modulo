# Live obstacles and pedestrian yielding

**Runtime update, 30 November 2026:** the first opt-in Truck Hybrid A* + Truck
MPC integration is now implemented, including onboard-cloud person extents,
stopped detours and automatic recovery after a fresh clear-route dwell. Fresh
snapshots replace historical detections, and normal routes do not require
manual pedestrian release. See
[current setup, behavior and validation limits](PEDESTRIAN_RUNTIME.md).
The foundation description and original handoff below record the source
contracts and requirements that motivated it; the earlier manual-release
requirement below is superseded by the current runtime policy. Statements saying it is
offline/not connected describe the earlier foundation stage. Trailer runtime,
qualified automatic clearance and target ROS/hardware validation remain open.

The `main` branch contains a sensor-independent Python foundation for live
occupancy and pedestrian yielding in `agilex_bringup`. It can be exercised
offline while the external sensor interface is being prepared. It is not
connected to ROS topics, a controller or the vehicle command path yet. Existing
launch behaviour and collision stops are unchanged.

The supplied ROS 1 lab stack and its perception-only launch sequence are now
mapped in [IndoorPerception integration](indoor_perception_integration.md), using
the selected lab computer with nodes 1 and 3. Its timestamp, empty-scene and
visibility gaps must be resolved before granting automatic resume.

The intended runtime flow is:

```text
timestamped sensor observations -> map-frame obstacle layer
                                      + continuing-route body forecast
                                      -> obstacle assessment
                                      -> slow / brake / hold / clear / resume
                                      -> controller and guarded vehicle command
```

This separates observation validity from the yield decision. The sensor does
not need to know which controller is selected, and the yield policy does not
implement another truck/trailer model.

## Source contract

[`obstacle_layer.py`](../src/bringup/agilex_bringup/agilex_bringup/obstacle_layer.py)
accepts immutable `ObservationFrame` snapshots. A sensor adapter must provide:

- A registered source name, increasing acquisition timestamps, and receipt
  timestamps in the execution module's single monotonic clock. Remote or ROS
  timestamps require an explicit clock mapping; arrival time cannot replace
  acquisition time.
- Obstacle IDs local to that source; conservative map-frame bounding boxes;
  velocity estimates; and explicit position and velocity uncertainty bounds
  where available. Coordinates use metres, seconds and radians as applicable.
- Rectangles of **verified detection coverage** for that snapshot. These mean
  the source can account for obstacles throughout those regions, including
  occlusion handling. A nominal field of view, an empty detection list, or a
  heartbeat alone does not establish clear space.

Every configured source is required. Missing, delayed or stale observations
make the snapshot unavailable; both acquisition and receipt age are checked.
Invalid frames cannot refresh source health. Do not unregister a required
source to release a hold.

Each frame is a complete source snapshot over its declared coverage. An absent
ID clears only when its predicted enclosure lies wholly within that source's
verified coverage. Outside coverage, the old track is retained and marked
unresolved until the same source observes it again or verifies its space as
clear. Another source cannot erase it. There is no cross-source track
association: occupied enclosures are unioned conservatively.

`overlay_grid` returns a new grid with those occupied enclosures added to the
static input. It never mutates the input or clears static obstacles. Unknown
cells remain unknown except where an obstacle is marked occupied. The rotated
grid registration is supported, and axis-aligned enclosure rasterization may
mark extra cells. The rendered grid alone is not clearance evidence; consumers
must also inspect snapshot availability and coverage.

## Forecast and obstacle assessment

[`obstacle_monitor.py`](../src/bringup/agilex_bringup/agilex_bringup/obstacle_monitor.py)
compares observations against a sequence of `ForecastInterval` objects supplied
by the runtime adapter. Each interval contains named `BodySweep` enclosures in
the same fixed map frame.

The adapter must enclose the **entire swept body motion** over each interval,
including motion between samples. A collection of uninflated point samples is
insufficient. For attached operation, every interval must contain the truck and
trailer; solo operation must contain only the actual bodies. Use the existing
authoritative geometry and footprint helpers to construct these enclosures.
This module does not choose geometry, propagate a vehicle model or change
planning/reference conventions.

Forecast intervals must start at zero, remain contiguous, retain the same body
names, and cover the positive minimum horizon requested by the adapter. That
horizon must include reaction time and complete braking. `distance_m` is a
nonnegative **lower bound** on travel from the current measured tracking point
to the interval's start, for either gear; it is not distance from an obstacle
centre to an axle. Invalid or insufficient forecasts are unavailable.
The adapter also supplies `required_bodies` from the actual runtime mode; a
forecast cannot silently omit the trailer throughout and pass as attached.

The monitor separately checks present path occupancy and constant-velocity
obstacle prediction, with configured uncertainty growth. It must evaluate the
continuing route while the vehicle holds; the stationary footprint alone cannot
justify resumption. Unobserved forecast enclosures prevent clearance. Each
enclosure currently needs containment within one coverage rectangle, so narrow
or fragmented coverage may conservatively hold even if its union is sufficient.
Axis-aligned swept enclosures can also cause earlier holds on curved routes.
Direct monitor-to-policy composition conservatively requests a stop for any
predicted conflict, including a stationary obstacle further along the route.
Permitting a slowdown instead requires a separate, checked reduced-speed
forecast from the runtime adapter; this offline foundation does not supply it.

## Yield decisions

[`yield_supervisor.py`](../src/bringup/agilex_bringup/agilex_bringup/yield_supervisor.py)
exposes `YieldConfig`, `YieldSupervisor.step` and `YieldDecision`. Its inputs are
measured signed speed, requested signed speed, observation availability,
obstruction distance, predicted conflict and execution enable state.

The result is an unsigned speed-limit magnitude and a stop request, with a
state and reason for logging. The route owner retains direction. This is an
advisory envelope, not an actuator command or collision-free execution
certificate.

The policy supports `CRUISE`, `SLOWING`, `BRAKING`, `HOLD`, `CLEARING` and
`DISABLED`. A predicted conflict or unavailable observation requests a stop.
Once braking starts it commits to measured rest, then requires sustained fresh
clearance before release. A retained slowdown also requires clearance
hysteresis. Disabling forces zero and the fresh-clear release gate on
re-enable; it does not request CAN engagement.
Initial engagement permission remains with session supervision: a new policy
can return `CRUISE` immediately for its first fresh, covered, clear assessment.

All braking, reaction, margin, clear-hold and stopped-speed settings are
explicit. No robot tuning values are supplied or qualified. The adapter must
validate the candidate slowed and braking forecasts: changing speed changes
arrival time relative to a crossing pedestrian. It must apply bounded commands
and keep controller history consistent with the command actually applied.

## Offline checks and replay

From the AgileX checkout, use a Python environment with the repository's
`agilex_bringup` package installed and pytest available. The existing local
Windows check environment can be used as follows:

```powershell
.cache/standalone_controller_env/Scripts/python.exe -m pytest -q tests/test_obstacle_layer.py tests/test_obstacle_monitor.py tests/test_yield_supervisor.py tests/test_obstacle_yield_replay.py --basetemp .cache/pytest/obstacle-yield -p no:cacheprovider
.cache/standalone_controller_env/Scripts/python.exe -m agilex_bringup.yield_replay --output .cache/obstacle_yield/replay.json
```

The replay uses synthetic observations, explicit illustrative settings and
synthetic body forecasts. Its JSON records the decisions for inspection. It is
an observation/forecast replay, not a closed-loop vehicle simulation, ROS
integration check, measured stopping test or physical pedestrian qualification.
Keep disposable replay and test files under `.cache/`.

On 30 November 2026, the four focused modules above passed **99 tests** in the
installed checkout on Windows/Python 3.14.4. The replay exercised crossing with
lingering, sensor dropout/recovery, clearance flicker, and disappearance outside
verified coverage. The saved report includes the inputs, illustrative settings,
forecast bounds and source hashes. Existing broader session/interface checks
could not collect here: `test_gui_session.py` requires Linux `signal.SIGKILL`,
and `test_local_interfaces.py` requires unavailable `rosidl_runtime_py`. They
remain target Linux/ROS checks; no platform shims were introduced.

## Remaining runtime work

1. Implement the external sensor adapter once its transport, message format,
   clock, frame, coverage and disappearance semantics are known. Add onboard
   LiDAR observations through the same contract where coverage can be verified.
2. Build continuing, slowed and braking swept forecasts from measured vehicle
   state and the retained reference using the existing vehicle interfaces.
3. Connect speed/hold requests to the selected controller while preserving
   measured progress, cusp gates, rate limits and applied-command history.
4. Teach the planner that a yield is intentional: retain its goal/reference,
   suppress stall recovery during the hold, and avoid the current collision
   stop's plan-drop/new-goal behaviour. Keep checking hazards while stopped.
5. Give one component ownership of the final autonomous command and its
   freshness guard. Preserve session supervision, manual priority, e-stop and
   explicit re-engagement after takeover. Do not add a competing stop publisher.
6. Wire launch, status display and recording, then check the complete command
   path in simulation and sensor replay. Measure sensor/communication latency,
   detection coverage and actual braking before controlled robot trials.

Persistent-obstacle detours can follow the initial crossing, hold and
same-route-resume implementation. Neither a live grid nor a successful offline
replay establishes complete mission or hardware safety validation.

## Codex handoff: live pedestrian control

User-selected division of work, 30 November 2026: finish alignment/app changes
in this checkout; implement **slowing, stopping, holding, resuming and obstacle
replanning on the computer with the user's existing reference repository**.
The user will identify that repository there. Inspect its implementation and
tests before porting behavior. Its source was not available for this handoff;
no specific reference filenames or behavior have been verified here. The work
below is requested implementation, not an existing live capability.

### Current deployment and observed gap

The current experiment uses the Jetson, robot mode, **Truck parking (Hybrid
A*) + Truck MPC**, including reverse motion. The lab host already sends fresh
node 3 person XY in `ground_aligned_3` over the read-only HTTP helper. The app
shows the coordinates. The person marker was absent because no alignment was
loaded, and the Jetson has a different map from the historical candidate.
Follow [the alignment workflow](indoor_perception_integration.md#calculate-against-the-jetsons-current-map-after-pulling-git)
first. A correct visual marker alone does not enable pedestrian stopping.

The app now saves alignment file locations per map, rejects mismatched map
files and disables the Map/LiDAR stop switches for unsupported planners.
Those switches have consumers in Python V5 and C++ V5, not in the current
truck-only planner. Re-enable or replace the controls only when the chosen
runtime implements their advertised behavior. No motion integration was
enabled in the alignment/app work.

### Existing code to extend

| Component | Source and current responsibility |
|---|---|
| Observations/occupancy | `src/bringup/agilex_bringup/agilex_bringup/obstacle_layer.py`: source health, unresolved tracks, conservative bounds and static/live grid union. |
| Route assessment | `src/bringup/agilex_bringup/agilex_bringup/obstacle_monitor.py`: adapter-provided full-body swept bounds, observed corridor, continuing-route conflicts. |
| Yield policy | `src/bringup/agilex_bringup/agilex_bringup/yield_supervisor.py`: CRUISE, SLOWING, BRAKING, HOLD, CLEARING, DISABLED; advisory speed magnitude/stop request. |
| Replay/tests | `yield_replay.py` beside those modules; `tests/test_obstacle_layer.py`, `tests/test_obstacle_monitor.py`, `tests/test_yield_supervisor.py`, `tests/test_obstacle_yield_replay.py`. These are offline checks. |
| Source protocol | `scripts/lab_human_presence.py` and `src/gui/agilex_app/agilex_app/human_presence.py`: fresh scene/ROI status and XY, nonce/session/sequence metadata, timeouts. |
| Truck controller | `src/control/truck_mpc/truck_mpc/node.py` and `follower.py`: signed speed, MPC reference/prediction, input freshness, steering/acceleration limits. |
| Truck planner | `src/planning/truck_hybrid_astar/src/planner_node.cpp`: rear-axle goals, segment publication, cusp stops, goal-miss/stall replanning; currently no live-person yield input. |
| Map interface | Truck planner accepts `nav_msgs/OccupancyGrid` through configurable `map_topic`; retain static occupancy when adding live objects. Its current rotated-origin handling needs attention if that interface is used. |
| Command guard | `src/vehicle/agilex_vehicle/agilex_vehicle/command_logic.py` and `hunter_can_node.py`: command timeout, manual priority, inhibit heartbeat, CAN mode and explicit re-engagement. |
| Session owner | `src/bringup/agilex_bringup/agilex_bringup/session_node.py`: starts/stops motion, feedback watchdog, retained mission goal, publishes `/vehicle/auto_inhibit`. |

### Implement the complete behavior

1. **Port the reference behavior deliberately.** Identify its obstacle data,
   distance/forecast calculation, speed envelope, stop/clear hysteresis, retained
   route and replanning policy. Adapt them to this stack's rear-axle frame,
   dimensions and signed-speed conventions. Reuse existing vehicle geometry;
   do not copy the other robot's dimensions, clocks or tuning as Hunter values.
   Complete the observed truck-only configuration first. Make support for any
   other controller/trailer mode explicit rather than implying it works.
2. **Add a runtime observation adapter independent of the Qt window.** Use the
   exact selected map's alignment, preserve source/session/timestamp health,
   and produce conservative map-frame obstacle bounds and motion uncertainty.
   The present HTTP XY snapshot has no stable track IDs, extents, velocity or
   verified coverage. Acquisition age is unknown and `coverage_verified=false`.
   Extend/qualify the source contract or handle those unknowns conservatively;
   do not invent covariance, static IDs from array indices, or observed-clear
   coverage. Keep the existing display protocol compatible when extending it.
3. **Slow, brake and hold on the continuing route.** Evaluate full vehicle
   swept bounds in forward and reverse; include the trailer when that runtime
   is supported. Cover reaction plus complete braking, accounting for source
   latency, alignment uncertainty and configured margins. The current monitor
   requests a stop on any predicted conflict: to permit slowdown, validate the
   changed arrival times with an actual reduced-speed forecast. Clamp signed
   speed by magnitude, preserve direction/cusp gates and rate limits, and keep
   MPC history consistent with the command actually applied. Commit braking
   to measured rest rather than resuming on one disappearing detection.
4. **Retain the mission and resume correctly.** Hold the goal/reference and
   measured progress. Keep assessing the future route while stopped; checking
   only the stationary body cannot justify release. Suppress the planner's
   ordinary stall/goal-miss recovery during an intentional yield. Resume the
   retained route only after sustained fresh, qualified clearance; if coverage
   or acquisition health remains unknown, keep a hold with an explicit reason
   and require operator release rather than automatic restart. Brief dropout,
   an empty unqualified array or clearing the display must not release a hold.
5. **Replan for persistent blockage.** Implement bounded delay/cooldown and
   retry policy, use the same retained mission goal, and plan from measured
   state after stopping. Supply the planner a conservative dynamic occupancy
   overlay that preserves static walls and unknown cells. Resending a goal
   against the unchanged static map does not implement obstacle avoidance.
   Validate replacement routes against fresh obstacle forecasts. Continue the
   hold if planning fails or a new route is unsafe; do not clear the stop merely
   because planning returned. Reset controller progress/history only when a
   replacement route is accepted.
6. **Enforce through one guarded autonomous command path.** Do not publish
   competing zero/nonzero commands on `/control/command/control_cmd`. Combine
   session and perception holds so one publisher cannot clear another's stop:
   the existing `/vehicle/auto_inhibit` is already owned by session supervision.
   Enforce stale/missing supervisor behavior at the command owner, preserving
   manual priority, receive-only mode, feedback stops, e-stop and explicit CAN
   re-engagement. A GUI callback that occasionally sends DISENGAGE is not the
   requested runtime supervisor or slowdown implementation.
7. **Wire launch, UI and recordings.** Display actual readiness, enable state,
   source validity, speed limit, stop/hold reason, clearance and replan status.
   Distinguish requested from applied commands. Record observations, alignment
   identity, forecasts, decisions and command application alongside existing
   session topics. Replace the app's display-only notice only when the active
   runtime can report that the integration is connected and enabled. Expose
   configured limits and report missing prerequisites rather than silently
   running with an ineffective safety switch.

### Required evidence before reporting completion

Build the affected ROS packages and add closed-loop simulator/ROS replay tests
that reach the **applied command**, beyond just unit-testing a speed-limit
function. Reuse the reference repo's scenarios where applicable. Cover:

- A person crossing, approaching and lingering in the path in both gears;
  slowdown where a reduced-speed forecast permits it, then braking to rest.
- Clear-route hysteresis, sensor silence/disconnect, malformed or reordered
  messages, source restart, stale input and mismatched map/calibration.
- Loss of an object outside verified coverage; it must not be treated as clear.
- Retained-goal/progress behavior, intentional holds past the stall timeout,
  same-route resume and a persistent blockage producing a different valid route.
- Replanning failure, no-route cases and an obstacle entering the replacement
  route before it is accepted; all must maintain the appropriate hold.
- Supervisor/controller/session process loss, inhibit interaction, manual
  takeover and explicit re-engagement. A still-running controller must not
  override a hold or revive a pre-hold command.
- Planner/controller modes actually advertised by the UI; keep unsupported
  selections visibly unavailable.

Coding and verification here do not authorize driving the physical robot.
Report exact source-contract/coverage gaps, implemented runtime scope, test
results and remaining hardware measurements. Do not describe alignment,
visualization or offline policy tests as completed pedestrian braking.
