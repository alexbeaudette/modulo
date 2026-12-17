# Interfaces

This document defines the ROS 2 contract for the stack. Any custom planner, controller, or vehicle adapter must match these frames, topics, and conventions.

All custom command, trajectory, and vehicle-state messages live in `src/msgs/agilex_msgs` and depend only on standard ROS interfaces.

## Frames

| Frame | Description |
|---|---|
| `map` | Fixed world frame of the map (`pointcloud_map.pcd`, `lanelet2_map.osm`). |
| `base_link` | Truck **rear-axle centre**, on the ground (`x` forward, `y` left, `z` up). |
| `lidar` | RoboSense Helios. Static `base_link → lidar`: `(0.82, 0.0, 0.305)` m, zero rotation. |
| `imu_link` | WT905 IMU. Static `base_link → imu_link`: `(0.0, 0.0, 0.15)` m, zero rotation. |

`map → base_link` is published by `agilex_localization` on the robot, or by `agilex_sim` in simulation. Static transforms are published by `agilex_bringup`. There is no `odom` frame in the TF tree.

For visualization, `robot_state_publisher` publishes the vehicle links under `base_link` (`chassis`, wheels, and `trailer` on the `hitch` joint), plus a static goal copy under `goal/` (`map → goal/base_link`).

## Topics

*Note: "Latched" means `TRANSIENT_LOCAL` durability. Subscribers must also request `TRANSIENT_LOCAL` or they will not receive latched messages.*

| Topic | Type | Publisher | Main subscribers |
|---|---|---|---|
| `/planning/mission_planning/goal` | `geometry_msgs/PoseStamped` | modulo goal tool; session manager replay on Engage | Planner, session manager, viz |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` | modulo initial-pose tool | Localization, sim |
| `/planning/hybrid_astar/trajectory` | `truck_hybrid_astar/Trajectory` (latched) | Truck Hybrid A* | `truck_mpc`, `truck_lqr` |
| `/planning/hybrid_astar/path` | `nav_msgs/Path` (latched) | Truck Hybrid A* | Viz (relays to `/viz/truck_reference`) |
| `/planning/hybrid_astar/status` | `std_msgs/String` (latched) | Truck Hybrid A* | Monitoring (including reduced-margin fallback) |
| `/planning/planner/trajectory` | `agilex_msgs/Trajectory` (latched) | Planner | All controllers, viz |
| `/planning/planner/trailer_path` | `nav_msgs/Path` (latched) | Planner | Trailer controllers, viz |
| `/control/command/control_cmd` | `agilex_msgs/Control` | Active controller | Vehicle node, sim |
| `/vehicle/auto_inhibit` | `std_msgs/Bool` (latched, 20 Hz) | GUI session manager | Vehicle command arbiter (`true` or heartbeat > 0.3 s blocks autonomous commands; joystick deadman retains priority) |
| `/vehicle/status/velocity_status` | `agilex_msgs/VelocityReport` | Vehicle node, sim | Localization |
| `/vehicle/status/steering_status` | `agilex_msgs/SteeringReport` | Vehicle node, sim | Controllers, localization |
| `/vehicle/status/control_mode` | `agilex_msgs/ControlModeReport` | Vehicle node, sim | Monitoring |
| `/vehicle/trailer_state` | `agilex_msgs/TrailerState` | LiDAR hitch-angle node, sim | Trailer controllers, planner, localization, viz |
| `/rslidar_points` | `sensor_msgs/PointCloud2` (`lidar`, best-effort) | `rslidar_sdk` | Localization, hitch-angle node, `lidar_obstacles` |
| `/perception/obstacle_points` | `sensor_msgs/PointCloud2` (`base_link`) | `lidar_obstacles` | V5 planner (collision stop), app (filtered for floor/truck/trailer; empty if hitch is stale) |
| `/safety/collision_stop/map`, `/safety/collision_stop/lidar` | `std_msgs/Bool` (latched) | App | V5 planner |
| `/safety/collision_override/command` | `std_msgs/Bool` (volatile) | App | C++ V5 planner (captures local collision to resume/retry; requires stopped, fresh pose/hitch, and clear pedestrian permission) |
| `/safety/collision_override/status` | `std_msgs/String` (volatile, 10 Hz) | C++ V5 planner | App, recorder (JSON; expires after 30 s, 1 m travel, stale feedback, new goal, or restart) |
| `/sensing/lidar/timing` | `std_msgs/String` (JSON) | GUI session manager | Experiment recorder (`stamp_ns`, `arrival_gap_s`, `stamp_gap_s`, `age_s`, `points`) |
| `/sensing/imu/imu_data` | `sensor_msgs/Imu` (`imu_link`) | WT905 IMU node | Localization |
| `/localization/kinematic_state` | `nav_msgs/Odometry` (`map` → `base_link`, twist in `base_link`) | Localization, sim | Planner, controllers, viz |
| `/localization/scan_matching/aligned_cloud` | `sensor_msgs/PointCloud2` (`map`) | Localization | Optional external diagnostics |
| `/localization/scan_matching/score` | `std_msgs/Float32MultiArray` | Localization | Monitoring (`[inlier_ratio, rmse_m, iterations, time_ms, accepted]`) |
| `/map/pointcloud` | `sensor_msgs/PointCloud2` (`map`, latched) | Map cloud publisher | modulo |
| `/control/predicted_path` | `nav_msgs/Path` (`map`) | Active controller | modulo (MPC horizon, empty while stopped; LQR publishes empty path) |
| `/joint_states` | `sensor_msgs/JointState` | Viz | `robot_state_publisher` |
| `/robot_description`, `/goal/robot_description` | `std_msgs/String` (latched) | `robot_state_publisher` | modulo |
| `/viz/truck_reference` | `nav_msgs/Path` (latched) | Viz | modulo |
| `/viz/vehicle` | `visualization_msgs/MarkerArray` | Viz | modulo (draws red trailer box when hitch angle is stale) |
| `/agilex/session/status` | `agilex_msgs/SessionStatus` (latched) | GUI session manager | modulo |
| `/joy` | `sensor_msgs/Joy` | `joy_node` (optional) | Vehicle node |

## Services and session behaviour

* **`/vehicle/engage`** (`std_srvs/Trigger`): Requests CAN control from the chassis after an e-stop or RC takeover.
* **`/agilex/session/command`** (`agilex_msgs/SessionCommand`): Configures, starts, engages, disengages, stops, and toggles recording for the managed session. Returns immediately; state updates appear on `/agilex/session/status`.
* **`/agilex/session/clear_goal`** (`std_srvs/Trigger`): Clears the retained mission goal and any pending replay without stopping active motion.

**Speed limits (`SET_MAX_SPEED` / `max_speed_mps`):**
Managed sessions default to `0.30 m/s` and accept values in `[0.05, 0.50] m/s`. Changing the limit during motion stops planning/control, waits for stationary odometry, applies the new limit, and restarts motion toward the saved goal (logged to `speed_limits.jsonl`). Direct launches can pass `max_speed_mps:=...`.

**Goal retention and feedback watchdogs:**
The session manager retains the latest goal across Disengage and feedback stops, re-stamping and replaying it on Engage once fresh feedback is available. Feedback older than `0.5 s` stops motion. On the physical robot, a LiDAR/hitch-only interruption holds speed at zero for up to `1.0 s` while keeping planning/control alive; persistent dropouts or stale pose/steering/IMU tear down motion and require Engage again.

**Hitch estimation:**
With dimension priors enabled, the hitch estimator first checks for a broad, flat front panel spanning both sides of the trailer centerline. At least 80% of occupied XY cells must support the panel. Its measured offset must be within 5 cm of the nominal front and outside the side panel's tolerance band. This lets the estimator use the direction of a recessed reflecting surface without confusing it with a side. For mixed or partial views it fits finite front and side faces around the physical hinge.

While tracking at 55° or more in either direction (before calibration), a failed fit or a jump over 6° triggers a second search for the visible side. This includes the unshifted LiDAR window. The current scan must show a panel spanning at least 45 cm across the hinge station, with sufficient height, the expected offset from the hinge and a measured heading within 6° of the previous filtered heading.

At startup or after 0.3 s without an accepted estimate, the estimator checks both sides from 55° to 90° when the primary fit fails or indicates a large bend. At least two overlapping searches must agree within 2° for the side measurement to be used. The Kalman gate, calibration and physical limits still apply. Failed measurements do not refresh `/vehicle/trailer_state`.

The estimator can report up to 90°. The thesis controllers and both V5 planners use the trailer's 80° physical bound. V5 normally plans within 68.75°. If the measured starting angle is larger, V5 allows up to that starting magnitude for that plan, subject to the physical bound. The controller keeps tracking across 68.75° while feedback is valid and other motion checks pass.

After an innovation rejection, five consistent measurements can reset the filter only within 40° of the last filtered heading. This bounds the change during recovery. It leaves the full range available at startup and during continuous tracking.

Session recordings include the cropped `/hitch/selected_points` cloud and `/hitch/calibration_status`. Check `fit_source` for the attempted method (`visible_front`, `hinged_faces`, `visible_side`, or `rectangle`) and `rejection_reason` for failed scans. A missing raw angle means the estimator could not produce a geometric measurement. Finite raw measurements appear on `/hitch_angle_raw` even when subsequent checks reject them.

## Conventions and Hunter geometry

* **Goals:** Hybrid A* goals are truck rear-axle poses; V5 goals are trailer rear-axle poses.
* **Signed speed:** Negative `longitudinal.velocity` / `longitudinal_velocity_mps` means reverse (no separate gear command).
* **Steering:** Front tire angle in radians, positive left.
* **Hitch angle:** `yaw_truck - yaw_trailer`, positive when the trailer swings left of the truck heading.
* **Limits:** The vehicle node clamps speed to `±0.5 m/s` and steering to physical lock (`±640` CAN units, roughly `±0.45 rad`).

| Quantity | Value | Used by |
|---|---|---|
| Truck wheelbase | `0.65 m` | CAN interface, sim, `truck_mpc`, trailer MPC (`L1`), planner (`l1`) |
| Truck body | `1.10 m` L × `0.74 m` W; front/rear overhang `0.30 / 0.15 m` | Planner collision checking |
| Rear axle → hitch (rearward) | `0.28 m` | MPC (`L1c`), planner (`l1c`), sim |
| Hitch → trailer rear axle | `2.75 m` | MPC (`L2`), planner (`l2`), sim |
| Trailer body | Front/rear overhang `0.395 / 0.51 m`, width `0.62 m` | Hitch filter, localization, viz, vehicle model |

CAN steering uses `model_steering = raw * 0.657 / 1000` with the shared `0.65 m` wheelbase.

## Controllers

* **MPC (`truck_mpc`, `truck_trailer_mpc`):** Default selection (`controller:=auto`). `truck_mpc` runs a 4-state bicycle MPC optimizing steering and acceleration, outputting signed velocity and tire steering. See [truck MPC README](../src/control/truck_mpc/README.md).
* **LQR (`truck_lqr`, `truck_trailer_lqr`):** Standalone Python packages in `src/control/` using the Hunter geometry above. Reaching terminal progress outside endpoint tolerance holds zero speed and reports `endpoint_deviation` rather than advancing gears. See [truck LQR](../src/control/truck_lqr/README.md) and [truck-trailer LQR](../src/control/truck_trailer_lqr/README.md).
* **Thesis controllers (`thesis_lqr`, `thesis_baseline_mpc`, `thesis_new_mpc`):** Packaged in `thesis_controllers` with ROS-independent numerical `core` subpackages. The recorder logs `/control/thesis/configuration` and `/control/thesis/diagnostic_data`. See [thesis_controllers README](../src/control/thesis_controllers/README.md).

## Pedestrian supervisor interface

Optional pedestrian protection uses volatile heartbeat topics (`0.3 s` freshness and DDS lifespan):
* `/safety/pedestrian/decision` (`std_msgs/String`, JSON `agilex.pedestrian_decision.v1`): Carries speed/hold decisions and `retained_circles` (`{x, y, radius_m}`, default `0.30 m` radius).
* `/safety/pedestrian/planner` (`std_msgs/Float64MultiArray`): `[1, hold, generation, xmin, ymin, xmax, ymax, ...]` in map metres, rasterizing person disks into thin strips for detour planning.
* `/safety/pedestrian/planner_status`, `/safety/pedestrian/observations`, and latched `/safety/pedestrian/configuration`: Status and recording evidence.
* `/safety/pedestrian/reset_source` (`std_srvs/Trigger`): Resets source continuity after a sensor restart. (`/safety/pedestrian/release` is kept for legacy compatibility; normal recovery is automatic after clear dwell.)

All seven controllers share the `agilex_safety` guard. See [pedestrian_operation.md](pedestrian_operation.md) for full details.
