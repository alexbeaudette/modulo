# Interfaces

The contract every package in this stack builds against. If you swap in your
own planner or controller, these are the topics, frames and conventions it has
to speak.

All custom command, trajectory and vehicle-state types are defined locally in
`src/msgs/agilex_msgs`. The package depends only on standard ROS interfaces.
Rebuild the workspace and restart all running nodes after this interface
migration; processes or bags recorded with other custom type names need a
separate conversion before replay into this stack.

## Frames

| Frame | Meaning |
|---|---|
| `map` | Fixed world frame of the map (`pointcloud_map.pcd`, `lanelet2_map.osm`). |
| `base_link` | Truck **rear-axle centre**, on the ground. x forward, y left, z up. |
| `lidar` | RoboSense Helios. Static `base_link → lidar`: x 0.82, y 0, z 0.305, no rotation. |
| `imu_link` | WT905 IMU. Static `base_link → imu_link`: x 0, y 0, z 0.15, no rotation. |

`map → base_link` comes from `agilex_localization` on the robot, or from
`agilex_sim` in simulation. The static transforms are published by
`agilex_bringup`. There is no `odom` frame in the TF tree.

For display only, `robot_state_publisher` adds the vehicle model's links below
`base_link` (`chassis`, wheels, `trailer` on the `hitch` joint), and a static
copy of the model under `goal/` that the viz node places at the goal
(`map → goal/base_link`).

## Topics

| Topic | Type | Publisher | Main subscribers |
|---|---|---|---|
| `/planning/mission_planning/goal` | `geometry_msgs/PoseStamped` | App/RViz goal tool; session manager replay on Engage | planner, session manager, viz |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` | RViz "2D Pose Estimate" | localization, sim |
| `/planning/hybrid_astar/trajectory` | `truck_hybrid_astar/Trajectory` (latched) | truck Hybrid A* | `truck_mpc`, `truck_lqr` |
| `/planning/hybrid_astar/path` | `nav_msgs/Path` (latched) | truck Hybrid A* | viz (relays to `/viz/truck_reference`) |
| `/planning/hybrid_astar/status` | `std_msgs/String` (latched) | truck Hybrid A* | monitoring, including reduced-margin fallback |
| `/planning/planner/trajectory` | `agilex_msgs/Trajectory` (latched) | planner | all four controllers, viz |
| `/planning/planner/trailer_path` | `nav_msgs/Path` (latched) | planner | `truck_trailer_mpc`, `truck_trailer_lqr`, viz |
| `/control/command/control_cmd` | `agilex_msgs/Control` | selected `truck_mpc` / `truck_lqr` (`trailer:=false`) or `truck_trailer_mpc` / `truck_trailer_lqr` (`trailer:=true`) | vehicle node, sim |
| `/vehicle/auto_inhibit` | `std_msgs/Bool` (latched), 20 Hz: true blocks autonomous commands; once received, a heartbeat older than 0.3 s also blocks them | GUI session manager | vehicle command arbiter; joystick deadman retains priority |
| `/vehicle/status/velocity_status` | `agilex_msgs/VelocityReport` | vehicle node, sim | localization |
| `/vehicle/status/steering_status` | `agilex_msgs/SteeringReport` | vehicle node, sim | controllers, localization |
| `/vehicle/status/control_mode` | `agilex_msgs/ControlModeReport` | vehicle node, sim | (monitoring) |
| `/vehicle/trailer_state` | `agilex_msgs/TrailerState` | lidar hitch-angle node, sim | trailer controllers, planner, localization, viz |
| `/rslidar_points` | `sensor_msgs/PointCloud2`, frame `lidar`, best-effort (sensor-data QoS) | rslidar_sdk | localization, hitch-angle node, `lidar_obstacles` |
| `/perception/obstacle_points` | `sensor_msgs/PointCloud2`, frame `base_link`, one per scan; without floor, truck and trailer; nothing while the hitch angle is stale | `lidar_obstacles` | V5 planner (collision stop), app |
| `/safety/collision_stop/map`, `/safety/collision_stop/lidar` | `std_msgs/Bool` (latched): the collision stop switches | app | V5 planner |
| `/safety/collision_override/command` | `std_msgs/Bool` (volatile): true captures the current local collision and resumes/retries; false restores checks. C++ V5 only; requires stopped, fresh pose/hitch feedback and, when supervised, fresh clear pedestrian permission. Never clears pedestrian occupancy or permission. | app | C++ V5 planner |
| `/safety/collision_override/status` | `std_msgs/String` (volatile, 10 Hz by default): JSON `available`, `active`, `source` (`map`, `lidar`, or empty), `blocked_reason` (`pedestrian_hold` for holding/stale supervision, otherwise empty), `seconds`, `metres`. Exception expires after 30 s or 1 m accumulated travel, stale pose/hitch feedback, new goal or restart. | C++ V5 planner | app, recorder |
| `/sensing/lidar/timing` | `std_msgs/String` JSON: `stamp_ns`, `arrival_gap_s`, `stamp_gap_s`, `age_s`, `points`; first intervals and age for a missing stamp are null | GUI session manager | experiment recorder |
| `/sensing/imu/imu_data` | `sensor_msgs/Imu`, frame `imu_link` | WT905 IMU node | localization |
| `/localization/kinematic_state` | `nav_msgs/Odometry`, frame `map`, child `base_link`, twist in `base_link` | localization, sim | planner, controllers, viz |
| `/localization/scan_matching/aligned_cloud` | `sensor_msgs/PointCloud2`, frame `map` | localization | RViz |
| `/localization/scan_matching/score` | `std_msgs/Float32MultiArray` `[inlier_ratio, rmse_m, iterations, time_ms, accepted]` | localization | (monitoring) |
| `/map/pointcloud` | `sensor_msgs/PointCloud2`, frame `map`, latched, downsampled | map cloud publisher | RViz |
| `/control/predicted_path` | `nav_msgs/Path`, frame `map`; MPC truck rear-axle horizon, empty while stopped; LQR publishes an empty path to clear old predictions | selected MPC or LQR controller | RViz |
| `/joint_states` | `sensor_msgs/JointState`: Ackermann steering, wheel spin, hitch | viz | `robot_state_publisher` |
| `/robot_description`, `/goal/robot_description` | `std_msgs/String` (latched): model URDF, and its static goal copy | `robot_state_publisher` | RViz |
| `/viz/truck_reference` | `nav_msgs/Path` (latched) | viz | RViz |
| `/viz/vehicle` | `visualization_msgs/MarkerArray`: red trailer box while the hitch angle is stale | viz | RViz |
| `/agilex/session/status` | `agilex_msgs/SessionStatus` (latched) | GUI session manager | AgileX RViz panel |
| `/joy` | `sensor_msgs/Joy` | `joy_node` (optional) | vehicle node |

Service: `/vehicle/engage` (`std_srvs/Trigger`) asks the chassis for CAN
control again after an e-stop or RC takeover.

Service: `/agilex/session/command` (`agilex_msgs/SessionCommand`) configures,
starts, engages, disengages and stops the GUI's session, and starts or stops
its recording. Commands return at once; progress appears on the status topic.

The manager retains the latest goal across feedback stops and Disengage. On
Engage, it waits for the planner subscription and fresh feedback, then resends
that pose with a new stamp so the restarted planner plans from the current state.
`/agilex/session/clear_goal` (`std_srvs/Trigger`), called by the app's **Clear map**
button, clears this saved goal and any pending replay. It does not stop current
motion; Disengage and the feedback watchdog remain the motion-stop controls.

Latched = `TRANSIENT_LOCAL` durability. A subscriber to a latched topic must
also use `TRANSIENT_LOCAL`, or it silently never connects.

While the GUI session manager is running, each received LiDAR scan produces a
timing sample. Receive or scan-stamp gaps over 0.3 s and non-increasing scan
stamps produce a warning when the next scan arrives. Experiment recordings
include these samples and hitch raw/filtered angles and calibration status;
raw LiDAR remains in sensor recordings. Feedback older than 0.5 s stops motion.
On the robot, a LiDAR/hitch-only interruption holds autonomous speed at zero
at the CAN command arbiter for up to one additional second, retaining the
planner and controller. Fresh feedback allows the current plan to continue,
using a new controller command. An interruption that persists, or stale pose,
steering or IMU, tears down motion and requires Engage again. This does not
re-request chassis CAN control after an e-stop or RC takeover. Simulation
keeps the immediate watchdog disengagement.

With dimension priors enabled, the hitch estimator fits finite front and side
faces about the known physical hinge, using LiDAR mounting and trailer dimensions.
This distinguishes a short visible corner from its diagonal beyond 45°.
The legacy free-rectangle fit uses heading continuity when priors are disabled.
Rejected fits remain visible on `/hitch_angle_raw` and calibration status, but
do not refresh `/vehicle/trailer_state`; calibration status has a null filtered
angle in this case. Rejected measurements cancel angular-velocity extrapolation.
Out-of-range estimates are withheld rather than clamped to a plausible angle.

## Conventions

- **Goals.** Hybrid A* goals are truck rear-axle poses; V5 goals are trailer rear-axle poses.
- **Speed is signed.** Negative `longitudinal.velocity` or
  `longitudinal_velocity_mps` means reverse. There are no gear commands.
- **Steering** is the front tire angle in radians, positive to the left.
- **Hitch angle** is `yaw_truck - yaw_trailer`, positive when the trailer
  swings to the left of the truck heading.
- **Limits.** The vehicle node clamps speed to ±0.5 m/s and the steering
  command to the physical lock (±640 CAN units, about ±0.45 rad in the shared model). The
  truck-trailer MPC's own V1 bound is also ±0.5 m/s.

## Geometry

| Quantity | Value | Used by |
|---|---|---|
| Truck wheelbase | 0.65 m | CAN interface, simulator, `truck_mpc`, trailer MPC `L1`, planner `l1` |
| Truck body | length 1.10 m, width 0.74 m; front/rear overhang 0.30/0.15 m | planner collision checking |
| Rear axle → hitch (hitch is behind) | 0.28 m | MPC `L1c`, planner `l1c`, sim |
| Hitch → trailer rear axle | 2.75 m | MPC `L2`, planner `l2`, sim |
| Trailer body | front overhang 0.395 m, rear overhang 0.51 m, width 0.62 m | hitch-angle filter, localization, viz, vehicle model |

The CAN steering calibration and measured truck wheelbase both use 0.65 m,
so model steering = raw × 0.657 / 1000. Feedback and commands use inverse
conversions; `heading_rate` and all vehicle kinematics use the shared
0.65 m wheelbase. The protocol retains its curvature conversion for explicit
wheelbase overrides.

Both LQR packages use this Hunter geometry. Their articulated model uses a
signed hitch offset to represent the rearward 0.28 m hitch; the thesis vehicle's
forward hitch and CarSim dimensions do not apply to the robot.

## LQR controller selection

`truck_lqr` and `truck_trailer_lqr` are independent Python ROS packages under
`src/control/`, each with a same-named executable and
`config/<package>.param.yaml`. They publish signed velocity and physical front
steering on the existing control topic. Only the selected controller launches;
the MPC defaults remain selected by `controller:=auto`.

The truck option accepts the truck Hybrid A* trajectory, or the local
`agilex_msgs/Trajectory` used by the straight-line and planner slots. Bringup
sets `reference_format` and `reference_trajectory_topic` to match the selected
planner. The trailer option consumes the paired truck trajectory and trailer
rear-axle path, preserving their common stamp and frame. See the
[truck LQR](../src/control/truck_lqr/README.md) and
[truck-trailer LQR](../src/control/truck_trailer_lqr/README.md) for model,
limits, stop/cusp behavior and validation status.

LQR stop confirmation uses the measured signed speed in rear-axle odometry.
Reaching terminal path progress outside the endpoint position tolerance holds
zero speed and reports `endpoint_deviation`; it does not advance to another
gear or count as successful pose convergence. A new reference/replan is needed.

## Thesis trailer controllers

`thesis_lqr`, `thesis_baseline_mpc` and `thesis_new_mpc` are executable selections
in the single `thesis_controllers` package. Their standalone numerical
implementations live in that package's local `core` subpackages. The cores
can be used directly from Python independently of ROS. Stack integration
uses the existing paired trailer reference, state and command interfaces
above. Robot geometry/limits, measured stop/gear supervision and the timing
guard are described in the
[thesis controller contract](../src/control/thesis_controllers/README.md).
The app recorder includes `/control/thesis/configuration` and
`/control/thesis/diagnostic_data` JSON topics for configuration and per-call
timing/error evidence. The original four controllers and default selections
remain available.

## Pedestrian supervisor and controller adapters

Pedestrian control (optional in Robot and Simulation modes) uses volatile heartbeat topics:
`/safety/pedestrian/decision` (`std_msgs/String` JSON,
`agilex.pedestrian_decision.v1`) and `/safety/pedestrian/planner`
(`std_msgs/Float64MultiArray`, `[1, hold, generation, xmin, ymin, xmax, ymax, ...]`,
map metres). Missing/malformed/stale input forces a hold in enabled consumers;
freshness is 0.3 s on receipt, with 0.3 s DDS publisher lifespan. Planner
generation increases request one stopped same-goal detour. String JSON
`/safety/pedestrian/planner_status` reports generation acceptance/failure;
neither event authorizes motion. `/safety/pedestrian/observations` and latched
`/safety/pedestrian/configuration` retain source/geometry/configuration evidence.
`/safety/pedestrian/release` and `/safety/pedestrian/reset_source` are Trigger
services. The former is a legacy observation refresh at fresh measured rest;
normal recovery automatically checks the continuing route and clear dwell.
`operator_release_required` is false. Decision `retained_circles` contains map
`{x, y, radius_m}` disks checked by execution and drawn by the People layer.
The final radius defaults to 0.30 m, including for older saved profiles.
Truck-only pedestrian checks add 0.05 m of path clearance around the vehicle
body; the person circle and vehicle width are included separately.
`retained_boxes` remains a compatibility enclosure and is not drawn when circles
are present. Planner packets use thin enclosing strips to rasterize the disks
through the existing box protocol. Observation JSON also includes `circles`;
configuration evidence records the resolved `pedestrian_geometry`.
The latter resets source continuity; fresh data and a clear-route dwell are
required before automatic recovery. See
[setup and constraints](PEDESTRIAN_RUNTIME.md).

The controller-independent `agilex_safety` guard is used by all seven supported
controller selections. Trailer supervision consumes the synchronized AgileX
truck/trailer reference pair and fresh stamped hitch feedback, forecasting both
Hunter bodies about the rearward hitch. Truck Hybrid A*, Python V5 and C++ V5
retain goals and references during holds and accept bounded stopped detours.
The session-owned inhibit heartbeat also gates missing/stale supervisor status.

`truck_mpc` uses the same inputs as the former truck controller slot, with no
trailer-state input. Its four-state bicycle MPC optimizes front steering and
signed acceleration. The ROS adapter sends signed velocity and tire steering,
with acceleration undefined in the output message, matching the chassis and
simulator interfaces. See [truck MPC integration](../src/control/truck_mpc/README.md)
for time resampling, stop/cusp handling and the speed-loop compensation assumption.
