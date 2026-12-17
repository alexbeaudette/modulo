# `planner`

> **agilex_stack note:** copied from `~/Alex`. Commands below that use `./src/launcher/start_robot.sh` refer to that workspace; here, use `ros2 launch agilex_bringup agilex.launch.py` with the same `sim:=` and `planner:=` arguments (see the top-level README).

The planner slot in this stack. It publishes the truck/trailer reference pair
that `truck_trailer_mpc` tracks.

```
planner ──/planning/planner/trajectory───┐
          (Trajectory, truck, signed v)  ├─→ truck_trailer_mpc.core ──/control/command/control_cmd──→ canbridge ──→ CAN
          /planning/planner/trailer_path─┘
          (Path, trailer rear axle)
```

There is **no gate, validator or command mux** between the controller and the
chassis. `canbridge` subscribes to `/control/command/control_cmd` directly. The
only limits are `canbridge`'s own `MAX_SPEED_MPS` / steering clamp and the MPC's
`V1` bounds.

## Adding your planner

Implement `PlannerNode.plan()` in `planner/planner_node.py`. It returns a list of
`ReferencePoint` (truck pose, trailer rear-axle pose, signed velocity) or `None`.
Everything else — QoS, stamp pairing, contract validation, publish-on-change — is
already handled.

```python
def plan(self) -> list[ReferencePoint] | None:
    # self.odometry      nav_msgs/Odometry, or None
    # self.trailer_state TrailerState (hitch_angle, hitch_rate), or None
    # self.goal          geometry_msgs/PoseStamped, or None
    # self.l1 / self.l1c / self.l2   truck-trailer geometry [m]
    ...
```

`None` is the safe default and what the skeleton does today: the controller
reports `missing reference` and publishes its safe-stop command (velocity 0,
acceleration −1.5 m/s²), so a half-finished planner cannot drive the robot.
Verified: with the unmodified skeleton the MPC emits exactly that.

If your planner is a library rather than a node, subclass `PlannerNode` and
override `plan()` — that is all `straight_line_planner.py` does — then add an
entry point in `setup.py`.

## The reference contract

The controller does not accept the two messages independently. It commits them
only as an **exact pair**, requiring all three of:

| Requirement | Why it bites |
|---|---|
| identical `header.frame_id` | compared for equality, not transformed |
| identical `header.stamp` | compared field-by-field, not within a tolerance |
| `len(Trajectory.points) == len(Path.poses)` | the two are zipped pointwise |

`reference_publisher.publish_pair()` builds both messages from one plan and one
stamp, so the pair cannot drift, and validates the numeric preconditions before
publishing. A rejected plan is logged and **not** published (throttled to once
per 2 s), so the controller keeps tracking the last good pair rather than
safe-stopping on a transient planner bug.

Beyond the pairing, three things are easy to get wrong:

- **Signed velocity.** `longitudinal_velocity_mps` is signed; negative means
  reverse. The controller derives forward/reverse segment labels from
  `sign(velocity)`, not from a gear command, so a plan published with `abs()`-ed
  speeds is tracked as if every reverse manoeuvre were forward. `canbridge`
  turns a negative commanded speed into a negative CAN speed word, so no gear
  command is needed anywhere.
- **Resample by arc length, not time.** The controller requires *strictly
  increasing* cumulative station along the **trailer** path. Two coincident
  consecutive trailer poses raise inside `path_conversion.cumulative_station` —
  which happens easily if you resample at a fixed time step while stopped.
- **Keep |velocity| ≤ 0.5 m/s.** That is the MPC's configured `V1` bound
  (`config/core/`) and `canbridge`'s cap. Measured on this machine,
  the controller solves cleanly on line/circle/sinusoid/parking paths in both
  directions at 0.3 and 0.5 m/s, and the QP goes **primal infeasible at 1.0
  m/s**. A reference faster than the bound is not clamped into a slower optimum;
  it makes the solve fail, and the controller then safe-stops.

Two further points, because the trailer is the tracked body:

- The MPC tracks the **trailer rear axle**
  (`trajectory_tracking_point: trailer_rear_axle`) and projects the measured
  trailer pose onto the trailer path. A path that starts at the *truck*'s
  position starts ~`L1c + L2` = 3.03 m ahead of the trailer, and the projection
  pins at point 0. Start the reference behind the trailer's current pose.
- The hardware reports **only the hitch angle** — `TrailerState` carries
  `hitch_angle`/`hitch_rate`, no trailer pose — so there is no measured trailer
  pose to plan from. Derive the trailer reference geometrically from the truck
  reference. `planner_node.trailer_pose_behind_truck()` does this for the
  hitch-aligned case; the geometry (`L1=0.65`, `L1c=0.28`, `L2=2.75` m) must
  match `truck_trailer_mpc/config/core/vehicle.yaml`,
  or the reference is unreachable for the controller's model and shows up as a
  standing cross-track offset rather than an error.

### QoS

The controller subscribes with `TRANSIENT_LOCAL` durability. A `VOLATILE`
publisher is **QoS-incompatible** with it and will silently never connect — no
warning on either side, the controller just reports `missing reference`. Use
`reference_publisher.reference_qos()` for both publishers.

### Publish-on-change

`plan_rate_hz` is how often `plan()` is re-evaluated, not a message rate: a plan
is published only when it differs from the last one. Both topics are latched and
the controller never expires a committed reference, so republishing an identical
plan buys nothing and costs something — the controller's two subscriptions do not
update atomically, so a steady republish stream leaves it holding the new
trajectory beside the previous trailer path often enough to log
`Ignoring inconsistent reference pair` every couple of seconds forever, burying
the same warning when it means a real fault. (Measured: 6 such warnings per 20 s
at 10 Hz republish, 0 with publish-on-change.)

A genuinely replanning planner will still trip that warning occasionally. It is
benign there — the controller keeps tracking the last consistent pair until the
partner message lands.

## `straight_line_planner` — chain smoke test

Proves planner → MPC → canbridge → CAN moves the robot before the real planner
exists. It latches one straight line along the truck's heading and never
replans, never reacts to anything.

**No obstacle checking. No replanning. Clear floor, hand on the e-stop.**

```bash
# sim
./src/launcher/start_robot.sh sim:=true planner:=straight_line_planner
# real robot
./src/launcher/start_robot.sh planner:=straight_line_planner
```

Tuning lives in `config/straight_line_planner.param.yaml`: `length_m`,
`velocity_mps` (signed — negative reverses), `resolution_m`, `start_margin_m`.

## Inspecting a run

```bash
# is the pair being published, and does the MPC accept it?
ros2 topic echo --qos-durability transient_local /planning/planner/trailer_path
ros2 topic hz /control/command/control_cmd          # expect ~20 Hz (control_period_s 0.05)

# the MPC logs ref_error / segment / V_plan / V_cmd / delta / solver status at 1 Hz
# full per-cycle CSV + plots:
ros2 run truck_trailer_mpc truck_trailer_mpc_debug_plotter
```

## `v5_planner` — the V5 yard planner

The V5 yard planner from `Truck_Trailer_Planner_Controller`, running on the
AgileX lanelet2 map and publishing the reference pair above. V5 itself is
vendored in `src/planning/truck_trailer_hybrid_astar/planner_core` (see
`src/planning/truck_trailer_hybrid_astar/planner_core/VENDORED.md` for its few local changes); everything robot-
and AgileX-specific is in this package:

| File | Role |
|---|---|
| `planner/lanelet2_map.py` | reads `lanelet2_map.osm` into free space, bays and obstacles |
| `planner/v5_adapter.py` | robot geometry/limits, runs V5, turns its plan into MPC references |
| `planner/v5_planner.py` | the ROS node |
| `planner/v5_plan_offline.py` | plan on a map without ROS or the robot (`ros2 run planner v5_plan_offline`) |
| `config/v5_planner.param.yaml` | every parameter, commented |

```bash
colcon build --symlink-install --packages-select planner_core planner
./src/launcher/start_robot.sh planner:=v5_planner          # MAP_PATH=... picks the map
# or just the planner, on any map:
ros2 launch planner planner.launch.xml planner_impl:=v5_planner \
    lanelet2_map_path:=$HOME/Alex/maps/<map>/lanelet2_map.osm
```

The launch files pass `$(map_path)/$(lanelet2_map_file)`, so the planner reads
the same map AgileX's map loader loads.

### Making a map V5 can use

Standard AgileX lanelet2 primitives (Vector Map Builder / JOSM), nothing
planner-specific is required:

- **Drivable area** = every `lanelet` + every `parking_lot` polygon + every
  `parking_space`. **Everything else is an obstacle**, so draw the lanes/lot
  to cover all floor the rig may use, and nothing more.
- **Bays** = `parking_space` linestrings with a `width` tag: the line is the
  bay centreline (entrance to back), `width` the full bay width (exactly how
  AgileX draws them). V5 keeps the rig out of bays while driving and only
  enters the target bay (and empty bays near it during the final manoeuvre).
- **Obstacles** = `obstacle` polygons (pillars, racks, ...).
- Optional tags on a `parking_space`: `occupied=yes` (a parked trailer: hard
  obstacle; or list the way id in `occupied_parking_spaces`),
  `parking_type=parallel` (V5's either-facing/either-gear parallel policy),
  `arrival_direction=forward|reverse` (fixes the final gear for that bay).
- Nodes need `local_x`/`local_y` tags (Local projector, as in
  `maps/lab_T_map_oct_21`; Vector Map Builder writes them for MGRS
  maps too).

Bays must fit the rig: the trailer body is 3.655 m long and 0.62 m wide, plus
`collision_margin` (0.10 m) all round, and the truck (1.10 m) sticks out of
the bay ahead of the trailer.

### Goals

Send the goal on `/planning/mission_planning/goal` (RViz/Foxglove "2D Goal
Pose", frame `map`). **The goal is the parked trailer's rear-axle pose, heading
= trailer heading** (V5's planning point), not the truck pose. The bay that
contains the parked trailer is the target bay; with no bay the goal is just a
pose. V5 reaches it in whichever final gear works best
(`arrival_direction: any`, the default; `forward`/`reverse` fix it).
`send_pose.sh` goals are truck poses for the old RL stack; don't reuse them
as-is.

When the vehicle is stopped, the node plans from the measured truck pose,
hitch angle and steering. Each planning attempt has a 180 s deadline
(`total_seconds`). If direct search fails, Hybrid A* can use up to 150 s
(`fallback_time_budget_s`) and 500,000 expansions (`fallback_expansions`)
within that deadline. It publishes the plan **one gear segment at a time** and publishes
the next segment when the vehicle has stopped within
`segment_arrival_tolerance_m` (0.3 m) of the current segment end, like
AgileX's freespace planner. A new goal while driving takes effect at the next
stop. Watch `/planner/status` (latched text), `/planner/markers` (bays, planned
trailer path green/red per gear, goal footprint) and `/planner/occupancy_grid`
(how the map was read).

**End of a segment, goal check, replanning.** The controller stops by itself
once the trailer reaches the end of a published segment (`stop_at_path_end`
in `truck_trailer_mpc.param.yaml`; measured along the path, so a sideways error
does not keep it creeping). Once the vehicle has stopped at the end of the last
segment, the trailer rear axle is compared with the goal
(`goal_position_tolerance_m` 0.20, about the size of V5's own goal box;
`goal_yaw_tolerance_deg` 5): inside, the status says `goal reached`.
**`replan_on_goal_miss`** (toggle, default on) plans the same goal again from
where the vehicle stands, at most `max_replans` (3) times per goal, when

- the goal check fails,
- the vehicle stopped level with a segment end but more than
  `segment_arrival_tolerance_m` beside it, or
- it has been stopped short of a segment end for `stall_replan_s` (10 s;
  `<= 0` disables this case), or
- it left the plan while driving: the trailer rear axle was more than
  `replan_deviation_m` (0.5 m; `<= 0` disables this case) from its planned
  path for 0.5 s. The planner first stops the vehicle where it is by
  publishing a short piece of the segment that ends there (the controller
  holds at a reference end), then replans once it has stopped.

**Collision stop** (the app's *Map stop* and *LiDAR stop* switches, defaults
`collision_stop_map` / `collision_stop_lidar`). While driving, the truck and
trailer outlines are predicted 1 s ahead at the measured speed and steering
(at least 0.1 m). If one would come within `collision_margin` of a mapped wall,
or of the LiDAR obstacle points from `lidar_obstacles` on two scans in a row,
the vehicle is stopped where it is (as above) and the plan dropped: the status
says what it would have hit; send the goal again to continue. The hitch angle
is not limited. The map check catches the controller drifting towards a known
wall, including behind the trailer; the LiDAR check is independent of the map
and localization, but cannot see behind the trailer, and the trailer's own
outline is cut out up to about 0.4 m beside its rear end (the hitch estimate
lags in turns). With a switch off, the log still says when it would have
stopped.

If the replan finds the vehicle already inside V5's own goal region (the
`goal_*_margin_m` box), that also counts as `goal reached`. With the toggle off
the vehicle stays stopped and the status says why; send a new goal to retry.

Check a map before driving:

```bash
OPENBLAS_NUM_THREADS=1 ros2 run planner v5_plan_offline --map ~/Alex/maps/<map> --list-spaces
OPENBLAS_NUM_THREADS=1 ros2 run planner v5_plan_offline --map ~/Alex/maps/<map> \
    --start 0 0 0 --goal 3.5 7.0 90 --plot /tmp/v5_plan.png    # truck start, trailer goal, yaw in deg
```

### How V5 is fitted to this robot

- **Rear hitch.** This robot hitches `l1c = 0.28 m` *behind* the truck rear
  axle; planner_core uses a signed offset, so it plans with `-0.28 m`
  (checked against the rigid-body model in the tests).
- **Size.** V5's metre-valued tuning is for an 8 m trailer, so V5 plans in a
  copy of the world scaled by `l2 / 8.0`; kinematics and collision checks are
  scale-free, and the result is re-checked in real units before publishing.
- **Robot limits** include steering of 21° (MPC `umax`), speed of 0.3 m/s
  (MPC `V1` bound 0.5), body dimensions as in the lidar hitch estimator config.
  V5 normally plans within 68.75° of articulation. If the starting angle is
  larger, search and replay allow up to that starting magnitude for that
  plan, capped at 80° by `maximum_articulation_deg`.
  V5's coupled V4 parallel-bay search is off because its native
  search only accepts a 30° steering limit. `parking_type=parallel` bays use
  V5's staged lane/direct/fallback path with the flexible (either facing,
  either gear) parallel goal instead.
- **Search tuned on the lab T junction** (`maps/lab_T_map_oct_21`,
  2026-10-21; the "V5 search" block of the parameter file). The forward-only
  lane stage is off, so every plan starts with the direct connector from the
  vehicle pose in either gear (a straight reverse took 23–25 s, 20 s of it in
  the lane's start recovery; now 4–5 s). The connector checks wall clearance
  at 12 points per section (V5: 4, which let it cut corners and lose its
  plans to the collision check), rolls out at 0.35 m, seeds turns at 25° and
  15° (full-lock seeds swing the trailer into the inside corner), and tries
  R-F-R / F-R-F in its last 60 s only when no 1–2 gear manoeuvre is found.
  Eight T cases (bottom of the T to the left arm and back, start and goal
  facing either way), each also with start/goal moved up to 0.25 m / 6°:
  six plan every time, mostly in 3–15 s. Reversing out of the bottom into
  the left arm needs R-F-R (30 s; half of the moved starts fail). Forward
  into the bottom does not plan in the budget: one forward drive leaves the
  trailer at least 10° off (the corridor is too short to straighten it), and
  an F-R-F took 165 s to find.

### Status and known limitations

Verified off-robot on the Jetson (2026-10-06):

- `python3 -m pytest src/planning/truck_trailer_hybrid_astar/planner/test -q`: 14 passed (map reading, rear-hitch
  kinematics, scaling, segment splitting, end-to-end reverse bay and
  parallel bay plans, segment-end/goal/replan decisions, replan from inside
  the goal region).
- V5 plans on the old lab map (removed 2026-10-21; forward through the corner,
  11.6 s) and on a synthetic lab-scale yard (reverse into a bay, 5–15 s; a
  9 m parallel bay, 17 s; a 5.5 m parallel bay did not plan within 90 s).
- ROS: `v5_planner` → `truck_trailer_mpc` → kinematic plant, synthetic
  yard: planned in 11 s, forward segment, hand-over, reverse into the bay,
  "goal reached". The MPC accepted every pair (one benign pair warning at the
  hand-over) but finished 0.49 m deeper than planned with 10.5° trailer yaw
  error: after the last segment it kept creeping slowly (fixed 2026-10-07 by
  the controller's `stop_at_path_end`, below).

**Not verified on the robot.** Tracking depends on the controller.
`truck_trailer_mpc` now runs with `gamma_reference_mode:
planned` (the hitch angle of this planner's reference pair as its hitch-angle
reference) and re-tuned weights (`config/core/controller.yaml`).
In an offline closed loop with the measured Hunter steering response, 17/23
test manoeuvres finished within 0.3 m / 5 deg (9/23 with the previous
look-ahead hitch reference): every plant-generated turn and S-bend, and 3 of 8
V5 bay parks. The other V5 bay parks (wider 6 m aisle, two of the 4.5 m bays)
still stall or touch a wall, so keep a hand on the e-stop.

In the AgileX planning simulator (`start_robot.sh sim:=true
planner:=v5_planner`, 2026-10-06, a 4.5 m aisle with 1.1 m bays) V5 planned
forward-then-reverse into a bay in 10.9 s and the MPC parked the trailer axle
0.09 m / 1.7 deg from the goal without touching the map (largest trailer path
error 0.50 m, during the reverse swing).

End stop and replanning (2026-10-07, the old lab parking map, removed 2026-10-21;
start at the origin, trailer goal (3.5, 7.0) facing north): the first forward
pass stopped cleanly at the path end, 0.27 m / 6.0 deg from the goal (before
this change the MPC rocked there indefinitely). Two replans (RFRF 5.5 m, then
FRFRF 6.1 m; about 55 s of V5 planning each) ended 0.02 m / 1.4 deg from the
goal, without map contact, 271 s after the goal was sent. GIF:
`~/v5_sim_gifs/lab_parking_region_end_stop_and_replan.gif`.
In an offline mission loop (this node's decision code, V5 replans, the MPC with
the measured Hunter steering response) replanning raised the goals reached on
eight V5 yard bay parks and three lab-corner missions from 3/11 to 6/11.
