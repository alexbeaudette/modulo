# Interfaces

The contract every package in this stack builds against. If you swap in your
own planner or controller, these are the topics, frames and conventions it has
to speak.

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

## Topics

| Topic | Type | Publisher | Main subscribers |
|---|---|---|---|
| `/planning/mission_planning/goal` | `geometry_msgs/PoseStamped` | RViz "2D Goal Pose" | planner |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` | RViz "2D Pose Estimate" | localization, sim |
| `/planning/planner/trajectory` | `autoware_planning_msgs/Trajectory` (latched) | planner | four-state MPC, truck controller, viz |
| `/planning/planner/trailer_path` | `nav_msgs/Path` (latched) | planner | four-state MPC, viz |
| `/control/command/control_cmd` | `autoware_control_msgs/Control` | four-state MPC (`trailer:=true`) or truck controller (`trailer:=false`) | vehicle node, sim |
| `/vehicle/status/velocity_status` | `autoware_vehicle_msgs/VelocityReport` | vehicle node, sim | localization |
| `/vehicle/status/steering_status` | `autoware_vehicle_msgs/SteeringReport` | vehicle node, sim | MPC, truck controller, localization |
| `/vehicle/status/control_mode` | `autoware_vehicle_msgs/ControlModeReport` | vehicle node, sim | (monitoring) |
| `/vehicle/trailer_state` | `autoware_vehicle_msgs/TrailerState` | lidar hitch-angle node, sim | MPC, planner, localization, viz |
| `/rslidar_points` | `sensor_msgs/PointCloud2`, frame `lidar`, best-effort (sensor-data QoS) | rslidar_sdk | localization, hitch-angle node |
| `/sensing/imu/imu_data` | `sensor_msgs/Imu`, frame `imu_link` | WT905 IMU node | localization |
| `/localization/kinematic_state` | `nav_msgs/Odometry`, frame `map`, child `base_link`, twist in `base_link` | localization, sim | planner, controllers, viz |
| `/localization/scan_matching/aligned_cloud` | `sensor_msgs/PointCloud2`, frame `map` | localization | RViz |
| `/localization/scan_matching/score` | `std_msgs/Float32MultiArray` `[inlier_ratio, rmse_m, iterations, time_ms, accepted]` | localization | (monitoring) |
| `/map/pointcloud` | `sensor_msgs/PointCloud2`, frame `map`, latched, downsampled | map cloud publisher | RViz |
| `/joy` | `sensor_msgs/Joy` | `joy_node` (optional) | vehicle node |

Service: `/vehicle/engage` (`std_srvs/Trigger`) asks the chassis for CAN
control again after an e-stop or RC takeover.

Latched = `TRANSIENT_LOCAL` durability. A subscriber to a latched topic must
also use `TRANSIENT_LOCAL`, or it silently never connects.

## Conventions

- **Speed is signed.** Negative `longitudinal.velocity` or
  `longitudinal_velocity_mps` means reverse. There are no gear commands.
- **Steering** is the front tire angle in radians, positive to the left.
- **Hitch angle** is `yaw_truck - yaw_trailer`, positive when the trailer
  swings to the left of the truck heading.
- **Limits.** The vehicle node clamps speed to ±0.5 m/s and the steering
  command to the physical lock (±640 CAN units, about ±0.45 rad in the shared model). The
  four-state MPC's own V1 bound is also ±0.5 m/s.

## Geometry

| Quantity | Value | Used by |
|---|---|---|
| Truck wheelbase | 0.70 m | CAN interface, simulator, truck controller, MPC `L1`, planner `l1` |
| Truck body | length 1.15 m, width 0.74 m; front/rear overhang 0.30/0.15 m | planner collision checking, RViz |
| Rear axle → hitch (hitch is behind) | 0.20 m | MPC `L1c`, planner `l1c`, sim |
| Hitch → trailer rear axle | 2.75 m | MPC `L2`, planner `l2`, sim |
| Trailer body | front overhang 0.39 m, rear overhang 0.51 m, width 0.62 m | hitch-angle filter, localization, viz |

The original CAN steering calibration uses a 0.65 m reference bicycle solely
to preserve the measured curvature: model steering = atan((0.70 / 0.65) ×
tan(raw × 0.657 / 1000)). Feedback and commands use inverse conversions;
`heading_rate` and all vehicle kinematics use the shared 0.70 m wheelbase.
