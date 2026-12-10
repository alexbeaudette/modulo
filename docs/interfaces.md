# Interfaces

This document defines the ROS 2 contract for the stack. Any custom planner, controller, or vehicle adapter must match these frames, topics, and conventions.

All custom command, trajectory, and vehicle-state messages live in `src/msgs/agilex_msgs` and depend only on standard ROS interfaces.

## Frames

| Frame | Description |
|---|---|
| `map` | Fixed world frame of the map (`pointcloud_map.pcd`, `lanelet2_map.osm`). |
| `base_link` | Hunter rear-axle centre, or drive-axle midpoint for single-axle differential profiles (`x` forward, `y` left, `z` up, on the ground). |
| `lidar` / `imu_link` | Static sensor transforms generated from the active vehicle profile via `robot_state_publisher`. |

`map → base_link` is published by the active state-estimation or simulation adapter. There is no `odom` frame in normal sessions (only during live 2D SLAM). `robot_state_publisher` also publishes vehicle display links under `base_link` and a static goal copy under `goal/`.

## Topics

*Note: "Latched" means `TRANSIENT_LOCAL` durability. Subscribers must also request `TRANSIENT_LOCAL` or they will not receive latched messages.*

### Planning, control & session
| Topic | Type | Publisher | Main subscribers |
|---|---|---|---|
| `/planning/mission_planning/goal` | `geometry_msgs/PoseStamped` | modulo goal tool; session manager replay on Engage | Planner, session manager, viz |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` | App / modulo initial-pose tool | Localization, sim |
| `/planning/hybrid_astar/trajectory` | `truck_hybrid_astar/Trajectory` (latched) | Truck Hybrid A* | `truck_mpc`, `truck_lqr` |
| `/planning/hybrid_astar/path`, `/planning/hybrid_astar/status` | `nav_msgs/Path`, `std_msgs/String` (latched) | Truck Hybrid A* | Viz, monitoring |
| `/planning/planner/trajectory` | `agilex_msgs/Trajectory` (latched) | Planner | Ackermann controllers, viz |
| `/planning/planner/trailer_path` | `nav_msgs/Path` (latched) | Planner | Trailer controllers, viz |
| `/planning/differential/path`, `/costmap`, `/status` | `nav_msgs/Path`, `OccupancyGrid`, `String` (latched) | Differential planner | Differential controller, app, viz |
| `/control/command/control_cmd` | `agilex_msgs/Control` | Active Ackermann controller | Vehicle node, sim |
| `/control/differential/cmd_vel`, `/status` | `TwistStamped`, `String` (latched) | Differential controller | Differential sim, app |
| `/control/predicted_path` | `nav_msgs/Path` (`map`) | Active controller | App, modulo |
| `/agilex/session/status` | `agilex_msgs/SessionStatus` (latched) | GUI session manager | Driving app, modulo panel |

### Vehicle, ESP32 & safety
| Topic | Type | Publisher | Main subscribers |
|---|---|---|---|
| `/vehicle/auto_inhibit` | `std_msgs/Bool` (latched, 20 Hz) | GUI session manager | Vehicle command arbiter (`true` or heartbeat > `0.3 s` blocks autonomy) |
| `/vehicle/manual_inhibit` | `std_msgs/Bool` (latched, 20 Hz) | GUI session manager | ESP32 command selector (absent/stale heartbeat inhibits manual input) |
| `/vehicle/rpm_command` | `agilex_msgs/WheelRpm` | Differential controller | ESP32 selector (physical left/right RPM, forward positive) |
| `/vehicle/status/base_ready`, `/base_diagnostic` | `Bool`, `String` | ESP32 serial bridge | Session manager, app, recorder |
| `/vehicle/command_json`, `/status_json`, `/status/command_sent` | `std_msgs/String` | ESP32 selector / serial bridge | Diagnostics, app, recorder |
| `/vehicle/status/velocity_status`, `/steering_status`, `/control_mode` | `agilex_msgs/*Report` | Vehicle node, sim | Localization, controllers, monitoring |
| `/vehicle/trailer_state` | `agilex_msgs/TrailerState` | LiDAR hitch-angle node, sim | Trailer controllers, planner, localization, viz |
| `/safety/collision_stop/map`, `/safety/collision_stop/lidar` | `std_msgs/Bool` (latched) | App | V5 planner, differential controller |
| `/joy` | `sensor_msgs/Joy` | `joy_node` (optional) | Vehicle node / ESP32 selector |

### Sensors, localization & visualization
| Topic | Type | Publisher | Main subscribers |
|---|---|---|---|
| `/rslidar_points` | `sensor_msgs/PointCloud2` (reliable) | `rslidar_sdk` / `airy_lidar` | Localization, hitch node, `lidar_obstacles`, watchdog |
| `/perception/obstacle_points` | `sensor_msgs/PointCloud2` (`base_link`, reliable) | `lidar_obstacles` | V5 planner, differential controller, app |
| `/sensing/imu/imu_data` | `sensor_msgs/Imu` (`imu_link`) | WT905 IMU node | Localization |
| `/sensing/lidar/timing` | `std_msgs/String` (JSON) | GUI session manager | Experiment recorder |
| `/localization/kinematic_state` | `nav_msgs/Odometry` (`map` → `base_link`) | Localization, sim | Planner, controllers, viz |
| `/localization/scan_matching/aligned_cloud`, `/score` | `PointCloud2`, `Float32MultiArray` | Localization | modulo, monitoring |
| `/map/pointcloud` | `sensor_msgs/PointCloud2` (`map`, latched) | Map cloud publisher | modulo |
| `/joint_states`, `/robot_description`, `/goal/robot_description` | `JointState`, `String` (latched) | Viz / `robot_state_publisher` | modulo |
| `/viz/truck_reference`, `/viz/vehicle` | `Path` (latched), `MarkerArray` | Viz | modulo |

## Services and session behaviour

* **`/vehicle/engage`** (`std_srvs/Trigger`): Requests CAN control after an e-stop or RC takeover.
* **`/agilex/session/command`** (`agilex_msgs/SessionCommand`): Configures (`operation`: `autonomy` or `manual`), starts, engages, disengages, stops, sets `max_speed_mps` (`SET_MAX_SPEED`), and toggles recording.
* **`/agilex/session/clear_goal`** (`std_srvs/Trigger`): Clears the retained mission goal without stopping active motion.

**Profile snapshots & watchdogs:**
* A vehicle profile path is required for all launches. Active sessions run on a frozen snapshot; `profile_changed` and `profile_change_message` report if the saved file is edited while running.
* Feedback older than `0.5 s` stops motion. On the physical Hunter, a LiDAR/hitch-only interruption holds speed at zero for up to `1.0 s` while keeping planning/control alive; persistent dropouts or stale pose/steering/IMU tear down motion and require Engage again.

## Conventions and Hunter defaults

* **Goals:** Hybrid A* goals are truck rear-axle poses; V5 goals are trailer rear-axle poses; differential goals are drive-axle midpoint poses.
* **Signed speed:** Negative velocity means reverse (no gear commands).
* **Steering:** Front tire angle in radians, positive left.
* **Hitch angle:** `yaw_truck - yaw_trailer`, positive when the trailer swings left of the truck heading.
* **Limits:** Autonomous speed limits come from the active profile and the Session card's **Max speed** setting. CAN steering is clamped to physical lock (`±640` CAN units, `model_steering = raw * 0.657 / 1000` for the `0.65 m` wheelbase).

**Controllers:**
* `controller:=auto` selects MPC (`truck_mpc` or `truck_trailer_mpc`).
* `truck_lqr` and `truck_trailer_lqr` are standalone Python packages under `src/control/` using the profile's geometry. Reaching terminal progress outside endpoint tolerance holds zero speed and reports `endpoint_deviation`.