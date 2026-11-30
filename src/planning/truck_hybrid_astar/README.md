# truck_hybrid_astar

Truck-only (no trailer) planner for the AgileX Hunter: Hybrid A* over exact
constant-curvature arcs, with Reeds-Shepp "direct to goal" shots, a goal-out
search for cramped goals, and a fallback ladder for completeness. C++17, ROS 2
(Lyrical-style ament_cmake, modern CMake targets, no `ament_target_dependencies`),
no Autoware dependency. The planning core (`src/core`, `include/`) is ROS-free.

Typical planning time on the Jetson: 3-20 ms. Over 560 random start/goal pairs
on six maps, the 90th percentile was under 200 ms and the slowest about 1.3 s.
Every pair that has a corridor wide enough for the truck was planned (557/560;
the 3 misses are poses in a room the truck cannot fit into).

## Build and run

```bash
./scripts/build.sh sim           # includes this package (truck_mpc depends on it)
./launch_terminals.sh sim trailer:=false
# Or run only the planner (source /opt/ros/$ROS_DISTRO/setup.bash first):
source install/$ROS_DISTRO/local_setup.bash
ros2 launch truck_hybrid_astar truck_hybrid_astar.launch.py \
    map_file:=$PWD/maps/lab_T_map_oct_21/lanelet2_map.osm
```

Send a goal with RViz "2D Goal Pose". **The goal is the truck's rear-axle pose
(base_link)**, not a trailer pose.

## Interfaces

| Direction | Topic (parameter) | Type | Notes |
|---|---|---|---|
| in | `/localization/kinematic_state` (`odometry_topic`) | `nav_msgs/Odometry` | rear axle in `frame_id`, `twist.linear.x` signed; best-effort QoS (accepts both) |
| in | `/planning/mission_planning/goal` (`goal_topic`) | `geometry_msgs/PoseStamped` | rear-axle goal in `frame_id` |
| in | `map_file` and/or `map_topic` | `.osm` / `.yaml` / `nav_msgs/OccupancyGrid` | the last map received wins |
| out | `/planning/hybrid_astar/trajectory` (`trajectory_topic`) | `truck_hybrid_astar/Trajectory` | latched; the reference to track |
| out | `/planning/hybrid_astar/path` (`path_topic`) | `nav_msgs/Path` | latched; the whole plan, for display |
| out | `/planning/hybrid_astar/markers` (`marker_topic`) | `visualization_msgs/MarkerArray` | path coloured by gear, footprints, goal |
| out | `/planning/hybrid_astar/status` (`status_topic`) | `std_msgs/String` | latched; what the node is doing / why it failed |

Latched topics use `TRANSIENT_LOCAL` + reliable; subscribers must match.

`Trajectory` = header, `segment_index`, `segment_count`, `points[]`. Each
`TrajectoryPoint` has `x, y, yaw` (rear axle), `curvature`, `steering` (tire
angle = atan(wheelbase * curvature)), `velocity` (**signed**, negative = reverse),
`s`, `time_from_start` and `direction` (+1/-1). An empty `points` array means stop.

### Execution behaviour (as in the V5 node)

- Plans only once the truck has been stopped for `stopped_time`. A new goal first
  publishes an empty trajectory (stop), then plans.
- `publish_mode: segment` (default): one gear segment per message, no cusp inside.
  The next segment is published when the truck has moved and then stopped within
  `segment_arrival_tolerance` of the current segment's end. Speeds are 0 at each
  segment end, and the first point of a segment carries that segment's gear and speed.
  `publish_mode: full` publishes the whole plan; cusps are where `velocity` is 0
  and `direction` flips.
- After the last segment the rear axle is compared with the goal
  (`goal_position_tolerance`, `goal_yaw_tolerance_deg`). With `replan_on_goal_miss`
  the node replans from where the truck stands (at most `max_replans` per goal), also
  when it has been stopped short of a segment end for `stall_replan_s`.

### Optional pedestrian supervisor

Coordinated bringup can set `pedestrian_safety_enabled: true`. The planner then
requires `/safety/pedestrian/planner` (`std_msgs/Float64MultiArray`, reliable,
volatile), with a receipt heartbeat no older than 0.3 s on its steady clock.
The packet is `[1, hold, generation, xmin, ymin, xmax, ymax, ...]`: version 1,
Boolean hold encoded as 0/1, an exact nonnegative integer generation, then
conservative map-frame obstacle boxes. Every packet is a complete obstacle
snapshot supplied by the supervisor, including any unresolved retained bounds.
Malformed/stale packets hold execution transitions rather than refreshing health.

A hold retains the goal and reference, suppresses stall/goal-miss recovery and
segment handoffs, and resets the stall timer on release. Fresh held packets
still allow initial planning so the supervisor can assess the candidate route.
Advancing the generation while held requests one detour after fresh odometry
confirms measured rest. The static map is copied, all touched obstacle cells are
added, and parking-space semantics remain intact. Planning still targets the
original rear-axle goal. A detour must additionally pass dense replay with the
configured full collision margin. Failed detours retain the previous reference
and hold; repeated packets cannot start another attempt at the same generation.
The supervisor owns bounded retry delays and the motion envelope.

`/safety/pedestrian/planner_status` (`std_msgs/String`, latched) reports JSON
with schema `agilex.pedestrian_planner.v1`, `generation`, `state` (`accepted` or
`failed`) and `reason`. Acceptance follows reference publication and never
releases the hold. The supervisor must check the replacement against current
observations before permitting movement. This planner input does not directly
stop a controller or chassis; use the coordinated controller/command guards.

The ROS-free `truck_pedestrian_gate_test` is built under `BUILD_TESTING` and run
by CTest. It checks malformed/stale packets, occupancy union and an actual
detour with full-margin replay. Without ROS, compile its source with
`src/core/grid_map.cpp`, `src/core/reeds_shepp.cpp` and `src/core/planner.cpp`.
Set `TRUCK_PEDESTRIAN_TEST_BINARY` to that executable to run
`tests/test_truck_pedestrian_planner.py` from the stack root.

**What the controller should do:** track the rear-axle path with the signed speed,
stop at the end of each message, and **turn the wheels to the next segment's first
`steering` before moving off**. The plan's arcs switch curvature instantly. In the
closed-loop tests, pre-steering at stops brought the worst tracking error from
12 cm down to 6 cm.

## Maps

- **lanelet2 `.osm`** (`local_x`/`local_y` node tags, as the stack's maps): `lanelet`
  (left + right bound), `parking_lot` and `parking_space` are drivable; `obstacle`
  ways and `occupied=yes` bays are not; everything else is an obstacle. Bays may be
  tagged `arrival_direction=forward|reverse`.
- **map_server `.yaml` + `.pgm`**: free below `free_thresh`, everything else (incl.
  unknown) occupied.
- **`nav_msgs/OccupancyGrid`** on `map_topic`: occupied at or above
  `occupied_threshold`; unknown follows `unknown_is_occupied`. Rotated origins
  are rejected, since this planner's grid is axis aligned.

## How it plans (short version)

1. Reject a start/goal that collides even with zero margin. Fail fast if a 2-D flood
   fill finds no corridor wide enough for the truck's body.
2. Ladder, cheapest first, stop at the first success:
   tier 0: 0.10 m / 5 deg lattice, 0.20 m arcs, 5 steering angles per gear, full margin,
   empty parking bays other than the goal's blocked;
   tier 1: half the cell and heading bin, more steering angles, bays usable;
   tier 2: as tier 1 with half the margin, which may fall to 1 cm at a wedged start/goal.
3. In each tier, search from the more cramped end first (forward from the start, or
   goal-out from the goal and reverse the path). If that end's reachable set is
   exhausted, skip to the next tier.
4. The search: Hybrid A* with closed-form arcs (exact kinematic-bicycle solutions, so no
   numerical propagation), an exact oriented-rectangle footprint test (distance field,
   then disc cover, then exact row test), heuristic max(Reeds-Shepp distance,
   obstacle-aware 2-D Dijkstra), and a Reeds-Shepp shot to the goal from the start
   (every word, cheapest first), then more often as the search gets closer.
5. Costs: length; reverse x1.25 for the first 3 m of each reverse segment, x2.5 after
   that; 2 m per gear change; steering and steering-change penalties; a soft clearance
   cost. Gear segments must be at least 0.25 m long.
6. Reeds-Shepp shortcutting, then a dense 2 cm collision check. Then the speed profile:
   acceleration limits, a lateral-acceleration cap, a steering-rate cap (slows down
   where the tire angle must change) and a slowdown near obstacles.

Parameters are all in `config/truck_hybrid_astar.param.yaml` with comments.

## In the stack

`agilex_bringup` selects this planner and `truck_mpc` with `trailer:=false`
(`planner:=truck_hybrid_astar`); the GUI offers it when the trailer is disabled.
Goals are rear-axle poses. The stack configuration uses its shared 0.65 m
wheelbase and 1.10 x 0.74 m truck body (0.15 m rear overhang).

## Not done here

- The default fallback may reduce the 0.10 m collision margin to 0.05 m, reported
  on `/planning/hybrid_astar/status`. Set `planner.fallback_margin_scale: 1.0`
  in a planner parameter override to disable the reduced-margin tier.
- Not run on the robot. Tested offline and in ROS with `agilex_sim`
  (`tests/control/truck_mpc/test_ros_chain.py` runs planner -> `truck_mpc` -> sim).
- The optional supervisor supplies conservative live boxes for stopped detours;
  motion prediction, clearance qualification and release remain its responsibility.
  The live ROS/robot pedestrian chain requires target-machine qualification.
- Built and tested on ROS 2 Humble (Jetson); written against APIs that are unchanged
  in Lyrical (modern CMake targets, `rosidl_get_typesupport_target`, rclcpp parameters/QoS).
