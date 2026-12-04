# Live pedestrian runtime

Pedestrian supervision supports truck-only and attached truck-and-trailer
operation, independently of controller choice. Supported controller selections
are `truck_mpc`, `truck_lqr`, `truck_trailer_mpc`, `truck_trailer_lqr`,
`thesis_lqr`, `thesis_baseline_mpc`, and `thesis_new_mpc`. Protected planners are
Truck Hybrid A*, Python V5 and C++ V5. Other planner selections fail preflight.

## Activation and engagement

Pedestrian protection is optional in Robot and Simulation modes. With protection
off, the app allows Engage once the ordinary sensor feedback is ready. Direct
bringup also accepts missing configuration or `pedestrian_config:=disabled`.
Detections remain display only when protection is off; ordinary feedback
watchdogs and collision checks still apply.

With protection configured, the session-owned `/vehicle/auto_inhibit` heartbeat
stays asserted until a valid supervisor heartbeat reports fresh source/state
feedback for the selected map and trailer mode. Missing, malformed or expired
supervisor status cannot release this gate. Each controller separately enforces
the 0.3 s decision watchdog, including a final check after computation and before
command publication. Launch completion and the GUI toggle are not runtime
permission. No additional publisher owns the actuator or inhibit topic.

With protection enabled, a supervisor fault remains a hold. Configure protection while the session is
stopped; connecting the detection display alone does not enable it.

## Observation and geometry contracts

`pedestrian_source.py` polls the existing node 3 HTTP helper independently of
Qt. Nonce, request age, increasing source metadata, exact map, source frame and
alignment bytes are checked. Repeated batches cannot refresh expiry. A source
restart/reorder requires explicit source reset. Acquisition age and detection
coverage remain unknown: `qualified_clear=false`.

The HTTP worker reuses connections and retries failed requests after 50 ms,
with a 150 ms socket timeout. A lost request retains the last validated batch
only until its original 0.5 s age limit; it cannot refresh old observations.
Invalid payloads still revoke the batch immediately. Update
`scripts/lab_human_presence.py` on the lab host and restart that helper to enable
HTTP/1.1 connection reuse at both ends. The client also accepts older HTTP/1.0
helpers, which close each connection. Observations now record source/batch age,
request duration, response age and consecutive transport failures, and the
latched configuration records the polling and age limits.
Restarting the lab helper creates a new source session. Restart the managed
robot session afterward, or explicitly reset the source continuity while
stopped; an existing client deliberately rejects an unacknowledged source
restart. Restarting the managed session also loads updated controller weights.

The ROS 1 node's object classification is available as `object.semantic.type`.
The lab helper filters `/node3/lidar_euclidean/objects` to pedestrian type `6`
before creating the HTTP `pedestrians` array; other types, including unknown,
do not create pedestrian footprints, yields or detours. The HTTP payload carries
only the filtered positions, not all source objects. Ordinary
map/LiDAR collision avoidance and source/state watchdogs remain independent.

Each classified person occupies a **circle of radius 0.30 m (0.60 m diameter)**
centred on the reported map position. `policy.person_radius_m` is the final
occupied radius. Existing profiles without that field use 0.30 m automatically.
Legacy fallback, position-error, motion/age and cloud extent fields remain
loadable but do not enlarge the person circle; cloud points are no longer
subscribed to by this supervisor. Braking distance and vehicle tracking margin
remain separate. Coordinated launch resolves the pedestrian body clearance
from the active planner's `planner.collision_margin` (truck) or
`collision_margin` (trailer), including map-specific and node overrides.
Both default to 0.10 m. The supervisor publishes the resolved
`path_clearance_m` in configuration and decision reports. Legacy profile
`path_clearance_m` and `tracking_margin_m` do not override that clearance;
standalone policy use retains its explicit `path_clearance_m` setting.
Linear translation is enclosed by the endpoint footprints without adding the
waypoint spacing as extra side padding. Vehicle width and the person radius
both count when deciding whether the route is occupied. The previous robot
profile's minimum box was 1.80 m across; the current circle occupies about 9%
of that box's area.

Execution checks circle-to-swept-rectangle intersections in each body's axes,
excluding empty corners of map-aligned enclosures beside rotated bodies.
Replanning uses up to 16 thin enclosing strips per disk
through the existing box protocol; the planner grid retains its normal cell
rounding. The People layer draws the actual circle and its radius. Fresh scenes
replace the dynamic layer, including empty scenes. Missing input retains the
last geometry and forces a hold. Array indices are not track identities.

The supervisor resolves body dimensions from the active planner parameter file.
Hunter defaults are a 0.65 m truck wheelbase, 1.10 m by 0.74 m truck body,
0.15 m rear overhang, hitch 0.28 m **behind** the truck rear axle, 2.75 m from
hitch to trailer axle, and trailer front/rear overhangs 0.395/0.51 m with
0.62 m width. No thesis vehicle dimensions or front-hitch convention apply.

Trailer operation requires fresh, stamped hitch feedback and synchronized
truck/trailer references with identical map frame, stamp and point count. A
partial/malformed pair revokes route permission. Paired trailer positions must
agree with Hunter's rearward-hitch geometry. The measured articulation supplies
the current trailer pose; reference articulation supplies the continuing route.

Both bodies have separate swept enclosures. Between samples these include
truck translation, truck and trailer rotation, hitch/axle movement and the
planner's body clearance. Endpoint unions already enclose linear translation;
only a bounded nonlinear interpolation allowance is added, rather than adding
waypoint spacing as extra clearance. Reported `forecast_sweeps` bounds remain
map-aligned display enclosures; collision tests use the oriented rectangles.
Sparse references are subdivided before enclosure to avoid oversized
segment bounds. Forecasts cover forward and reverse, reaction plus complete
braking, and reachable travel at reduced speed. Current person circles
are checked against the continuing swept route, including at measured rest.
There is no multi-second isotropic walking-radius expansion: a person whose
circle does not intersect the route does not slow or hold the vehicle. Nearby
geometric crossings cannot consume distant route progress.

## Controller and planner behavior

`agilex_safety` owns the shared decision/watchdog contract. The supervisor has
no controller imports. Controller adapters constrain reference speeds before
feedback/optimization, constrain MPC speed bounds, and cap final signed output
by magnitude. A hold freezes progress, gear/endpoint/presteer state and holds
measured steering. Applied/measured input history remains consistent with the
bounded command; optimizer reset does not discard the retained route.

An occupied upcoming route reduces speed to at most `approach_fraction` of
the route speed (0.5 in the supplied profiles). The distance-based braking
envelope can impose a lower limit and requests a stop when necessary. A person
crossing out of the corridor allows travel to continue; persistent occupancy
keeps the vehicle stopped. Since this feed has no stable track identities or
reliable velocities, persistence is the blockage criterion rather than a
claim that an individual person's velocity has been measured.

All protected planners suppress ordinary stall recovery, goal-miss recovery and
segment handoff during yields. Truck Hybrid A* also disables its reduced-margin
fallback and endpoint relaxation in pedestrian mode. Trailer sessions and
`planner:=auto` now default to C++ V5; explicit Python V5 remains available.
After measured rest and the configured delay, the supervisor issues a bounded
detour generation. Trailer planners copy their
static map and parking metadata, add a conservative dynamic overlay occupying
every cell touched by the circular overlay's strips, and plan from measured state to the unchanged
mission goal using their existing full-margin replay checks. Failure keeps the
previous reference. No search runs against missing/stale supervisor permission.

A successful result never authorizes motion. The supervisor waits for the
replacement reference, checks it against current observations, and requires a
fresh clear dwell at measured rest. An obstacle arriving during search, failed/timed-out search,
source loss or unavailable state keeps the appropriate hold. Retry/cooldown and
timeout bounds remain in the supervisor, independent of controller choice.

## Configure and run a simulator experiment

Copy `src/bringup/agilex_bringup/config/pedestrian.example.json` and bind it to
the exact selected map, URL and alignment. Supply SHA-256 hashes of the map and
alignment bytes. Relative alignment paths resolve against the configuration.
Validation requires `physical_validation: verified`, including the alignment's
maximum error in the position bound. Never qualify an alignment without the
physical check or convert simulation assumptions merely by changing deployment.

Policy bounds must be explicit: braking/reaction, tracking allowance, fallback
extent, person-motion uncertainty and acquisition-age assumption. Set deployment
to `simulation` or `robot_experiment` as appropriate. These are experiment
assumptions, not measured physical guarantees.

Build with `./scripts/build.sh sim`, then `./launch.sh`. Select the trailer mode,
a supported planner and any compatible controller. In LAB PEDESTRIANS configure
and enable protection, then Start and Engage. The existing Robot draft remains
a draft, not a measured Hunter braking calibration.

The session passes the explicit `pedestrian_config` to planning and control.
`AGILEX_PEDESTRIAN_CONFIG` can provide the initial setting. Direct launch accepts
`pedestrian_config:=/absolute/path/to/config.json`; execution permission still
requires the session-owned inhibit heartbeat. Simulation-only disabling uses
`pedestrian_config:=disabled` to override inherited settings.

## Saved alignment and calibration records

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

In **Lab pedestrians**, **Verify alignment…** records the operator's physical
position check for the loaded alignment and selected local map. Stop the session
first. The confirmation defaults to Cancel; Yes saves `physical_validation:
verified`, a UTC timestamp and the map hash to the map's alignment copy. Transform,
fit errors and cloud provenance are preserved, and the original candidate export
is unchanged. No independently measured error bound is inferred. Reconfigure
protection after verification to bind its profile to the updated alignment hash.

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

## Clearance and restart

Pedestrian mode requires no extra approval after Engage or after a yield.
A healthy initial route can run directly. After a stop, the vehicle must reach
measured rest and the continuing route must remain clear in fresh observations
for `clear_hold_s`. A valid detour can resume automatically while the person
remains outside the replacement corridor. Pending searches, missing routes,
source/state loss and session inhibition retain the hold; a successful planner
status alone cannot release it. The legacy `/safety/pedestrian/release` service
remains compatible, but is not needed for normal operation and cannot bypass
these checks. `operator_release_required` is always false.

Source reset still acknowledges a source restart/reorder; the app permits it
during an inhibited source-fault hold. Fresh data and route checks then govern
automatic recovery. Empty snapshots are treated as current scene observations,
not certified free space; this automatic policy cannot resolve undetected or
occluded people.
Normal manual priority, chassis feedback stops, e-stop and explicit CAN
re-engagement remain in force. The supervisor never engages the chassis.

### Robot draft assumptions

The current operator-requested person footprint is a final 0.30 m circle.
The earlier 0.30 m fallback, 1.0 m/s motion bound and 0.10 m position-error
estimate remain legacy profile fields and no longer grow this footprint.
The draft uses 0.5 m/s² braking, matching
the existing Truck MPC numerical acceleration limit; this is not a measurement
of chassis braking. A reported roughly 0.05 m physical stop without measured
initial speed/delay is insufficient to calculate a guaranteed braking bound.
At 0.5 m/s, the draft braking term alone is 0.25 m. Existing 0.5 s reaction
allowance, 0.5 s acquisition-age assumption, 0.20 m stopping margin and 0.15 m
tracking allowance remain. The stopping calculation at 0.5 m/s is 0.70 m.
Reaction allowance is
used in prediction; it does not cause the controller to wait before stopping.

The active planner's collision margin is the shared body allowance around the
predicted route. `tracking_margin_m` still bounds route-progress projection;
it no longer adds a second collision allowance for trailer supervision.
Onboard points and legacy uncertainty/age allowances do not enlarge the final
configured circle.

The supervisor's HTTP poll interval is now 0.05 s, matching the 20 Hz supervisor
and controller cadence. HTTP response time, source detector rate and scheduling
add latency. This changes polling responsiveness, not the assumed stopping
allowance. Repeated batches still cannot extend expiry, and source/supervisor
loss stops and fresh clear-dwell recovery remain enforced.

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

## Validation and limits

The clearance-consistency revision passed a two-package build, native truck
CTest, 186 policy/geometry/planner/launch/session checks and 114 ROS integration
and configuration checks on Lyrical. The latter include both trailer planners
and all seven controllers in both gears with localhost HTTP and an isolated
ROS domain. Native truck and C++ trailer detours were also checked through the
execution supervisor at the same 0.10 m margin, including a 0.30 m person
circle. Rotation tests cover off-body AABB corners and continuous articulated
corner enclosure. These changes have not been deployed or tested on the Jetson.

Compact-circle checks passed for exact geometry, planner strip enclosures,
source classification, old profile defaults, GUI rendering, forward/reverse
closed-loop stops and resumption, managed app launches, all seven controllers
in both gears, and native circular-obstacle trailer detours. No hardware was
operated. The Python V5 trailer detour fixture can exhaust its search budget
with the circular overlay (observed at both 8 and 20 seconds); it returns no
executable reference and the existing failed-search hold remains in effect.
Truck Hybrid A* and the native C++ V5 checks passed.

The route-scoped automatic-recovery revision passed 273 checks on ROS Humble:
policy/geometry, forward/reverse simulated follower slowing and stops, bounded
replans and automatic clear-detour recovery, HTTP source handling, launch and
watchdog contracts, GUI collision-box rendering at two zoom levels, managed app
sessions, and all seven controllers in both gears through the applied simulator
command. Runs used an isolated ROS domain, localhost HTTP and the repository's
single-thread numerical settings; no hardware drivers were started. Existing
NumPy/SciPy and OSQP warnings remain. These checks do not measure hardware
braking or validate sensor coverage.

November 30, 2026, Linux/ROS Lyrical software validation:

- The 17-package simulator build passed; the final native trailer node rebuilt.
- App/session/source/runtime/launch/watchdog checks: 231 passed, one optional
  dependency skip. Four existing save-button cases were excluded because
  `PySide6.QtTest` is absent (`-k 'not save_button_saves_without_file_picker'`).
- Full controller suite: 308 passed, 12 optional upstream parity checks skipped.
- HTTP/supervisor/controller/applied-simulator matrix: 14 passed (all seven
  controllers in both gears), including partial caps with continued tracking,
  held progress during feedback timeout, empty detections and process/source loss.
- Trailer planner stopped holds, failed/accepted generations and real changed
  obstacle detours: six passed across Python and C++ V5.
- Original pedestrian ROS chain and normal managed app launch: seven passed.
- Native truck pedestrian CTest, Python compilation, shell syntax and
  `git diff --check` passed. OSQP emitted existing deprecation warnings.

The attached-body extension includes swept-geometry checks, controller/launch
regressions, localhost HTTP/ROS applied-command tests for all seven controllers
in both gears, and Python/C++ V5 retained-goal and stopped-detour tests. The
managed app launch is checked separately. See the corresponding tests:
`test_pedestrian_trailer.py`, `test_pedestrian_all_controllers_ros.py`,
`test_pedestrian_trailer_planners_ros.py`, `test_pedestrian_trailer_detour.py`,
and `test_pedestrian_ros_chain.py`.
Run these in an isolated ROS domain after rebuilding, plus the native CTest
pedestrian gate and the existing controller/source/configuration regressions.

The current reference was inspected through the connected GitHub repository
[Truck_Trailer_Planner_Controller](https://github.com/alexbeaudette/Truck_Trailer_Planner_Controller/tree/main/src/planner_core/planner_core/yard_sim).
The old local checkout follows a renamed repository and lacks `yard_sim`.
Inspected blob versions: `pedestrian_response.py` `41314238`,
`dynamic_obstacles.py` `ded54a77`, `replanning.py` `84a4a887`, and
`simulation.py` `30624d47`. The reference monitor covers SOLO and ATTACHED
bodies, checks continuing forecasts at rest, and permits slowdown only after
checking altered timing. Its dynamic-detour activation still requires ATTACHED.
Its stopped snapshots preserve the original goal and direction-switch history;
replacement search and latest-occupancy validation are separate phases.

The Hunter integration retains these contracts with its own geometry and
controllers. Both trailer planners recheck the full candidate against a new
occupancy snapshot and reject a changed measured start before publication.
The supervisor separately assesses the published route and requires fresh
observations and a clear dwell at measured rest. The live HTTP feed lacks the
reference's complete simulated ground truth and cannot certify clearance.

Software simulator checks do not validate physical braking, sensor coverage,
occlusion, acquisition latency, hitch calibration or hardware behavior. No
physical operation was performed or authorized by this change. The source still
cannot certify clearance. Historical validation counts above describe earlier
revisions, including the superseded manual-release policy; rerun the updated
automatic-recovery tests for this revision.
