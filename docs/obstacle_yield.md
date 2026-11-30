# Live obstacles and pedestrian yielding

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
