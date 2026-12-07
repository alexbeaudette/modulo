# Differential planning, control, and SLAM

```bash
./scripts/setup.sh differential   # dependencies + build (first time)
./scripts/build.sh differential   # rebuild only
./launch.sh
```

## Quick start

* **Simulation:** Select **Diff drive robot → Simulation**, pick a map, then **Start → Initial pose → Engage → Set goal**. This runs **Differential straight-line / A\*** and **Differential Pure Pursuit** with differential kinematics, wheel RPM/acceleration limits, and a command watchdog.
* **Robot (Autonomy):** Select **Robot → Autonomous driving**, click **Start**, wait for Base, Gamepad, and Pose, set **Initial pose**, and click **Engage**. Release both bumpers, then hold the **ROS enable bumper** (default right bumper) to move; releasing it stops motion.
* **Robot (Manual):** Select **Robot → Manual driving**, click **Start**, release both bumpers, and hold the **manual enable bumper** (left bumper) to drive with the stick.

## Measured geometry (`diff_drive_robot.json`)

| Field | Measurement |
|---|---|
| Body length × width × height | `0.62 × 0.39 × 0.20 m` |
| Track width (wheel centre to centre) | `0.20 m` |
| Wheel radius / full width | `0.08 / 0.09 m` |
| Wheel ground-contact width | `0.06 m` (+ `0.015 m` each side off-ground) |
| Rear overhang (axle midpoint to back) | `0.24 m` |
| Axle count | `1` |

`base_link` is the floor point directly below the drive-axle midpoint. Default limits are `0.8 m/s` forward speed, `90°/s` yaw rate, `0.5 m/s²` acceleration, and `150` wheel RPM ceiling. You can adjust **Max speed** live in the Session card (pauses, waits for standstill, and replans; logged to `speed_limits.jsonl`).

## Planning and tracking

### `differential_planner`
Tries a direct line first, then 8-connected 2D A* with collision-checked shortcutting and quadratic corner rounding. Accepts reviewed `lanelet2_map.osm` or ROS `map.yaml` maps (unknown/out-of-map cells are blocked).

* **Heading-aware rectangular footprint:** On newly generated maps exporting `planning_occupancy.yaml`, planning checks an oriented rectangle covering the body, wheels, and off-centre axle plus an `8 cm` margin (including pivot sweeps), allowing lengthwise passages without requiring full rotation room. Older maps fall back to the conservative enclosing-circle footprint (`~0.58 m` clearance).
* **Live LiDAR adaptation:** On a robot with LiDAR and physical planning occupancy, a session-local grid adapts to fresh scans within `8 m` (green for cleared cells, red for new obstacles). If the active route becomes blocked, it cancels and replans from standstill.

### `differential_controller`
Follows the route using continuous **Pure Pursuit** (`35 cm` default lookahead), commanding linear speed and yaw rate together, slowing/shortening lookahead at tight corners, pivoting if the target is behind, and rotating to the goal heading at the end (`4 cm` / `0.04 rad` tolerances).

* Rectangular-footprint routes enable `stop_at_corners:=true` (measured stops at corners before turning).
* Enforces speed, yaw rate, acceleration, and physical wheel RPM limits, plus a reaction/braking collision sweep.
* Stale odometry, invalid paths/maps, session inhibit, pose jumps, or missing configured LiDAR immediately stop commands.

## Airy LiDAR, WT905 IMU, and offline mapping

The saved profile configures a **RoboSense Airy** at `(0.38, 0, 0.28)` m (IP `192.168.1.200`, ports `6699`/`7788`) and a **WT905 IMU** at `(0.28, 0, 0.28)` m (`9600` baud). Because the Airy's native cloud axes are rotated relative to `base_link`, the profile stores a fitted mounting rotation of `(-105.255°, 24.308°, -96.406°)` plus floor-plane and front-corner self-return filters (recorded in `config/calibrations/diff_drive_2026-11-04.json`). Recalibrate if the Airy or its clamps move.

In autonomous sessions with connected sensors, `agilex_localization` fuses measured wheel velocity, rotated IMU yaw rate, and Airy scan-to-map matching (freshness limits: `0.5 s` wheel, `0.3 s` IMU, `2.0 s` scan match).

### Offline mapping workflow (app)
1. Build with `./scripts/build.sh differential` and install the mapper once (`./scripts/install_mapping_deps.sh`).
2. Select the profile and **Robot**, then verify with **Check sensors**.
3. Click **Record rosbag**, stay still for 1 second, then drive slowly using the manual enable bumper.
4. Click **Stop**, select the recording, and click **Make map** (uses the recording's saved `vehicle_profile.json`).
5. Review the generated map, switch to **Autonomous driving**, and run **Start → Initial pose → Engage → Set goal**.

## Live 2D mapping with SLAM Toolbox

Install the optional [SLAM Toolbox](https://github.com/SteveMacenski/slam_toolbox) package:

```bash
sudo apt-get install ros-$ROS_DISTRO-slam-toolbox
./scripts/build.sh differential
./launch.sh
```

1. Select a differential profile with a connected LiDAR adapter.
2. Choose **Robot → 2D mapping (SLAM) → Start** (no existing map needed).
3. Wait for wheel feedback, LiDAR, gamepad, and SLAM pose readiness, then drive slowly with the manual enable bumper.
4. Revisit mapped areas to trigger loop closures.
5. Release the bumper, click **Save SLAM map**, enter a name, and wait for confirmation before clicking **Stop** (stopping discards unsaved in-memory maps).
6. Inspect `maps/generated/<name>/map.pgm`, then select it under **Autonomous driving**.

The SLAM bridge projects the `0.25–1.5 m` LiDAR height band (excluding body/self-returns) into `/slam/scan`, using wheel encoder odometry on `/odom` (`odom → base_link`) while SLAM Toolbox publishes `map → odom`. Parameters live in `agilex_localization/config/slam_toolbox.yaml`. Saving exports `map.yaml`/`map.pgm`, `planning_occupancy.yaml`, and a vertically extended `pointcloud_map.pcd` for planar localization.

## ESP32 wheel feedback and channel mapping

The ESP32 reports alternating cached centimetre encoder positions; odometry integrates reply pairs and rejects discontinuities. Command and encoder channel mappings are independent in **Vehicle Builder → I/O** (saved profile: `swap_command_wheels=false`, command signs `-1/-1`, `swap_wheels=true`, encoder signs `-1/-1`). `WheelRpm.left_rpm` / `right_rpm` always mean physical left/right forward-positive; the serial adapter handles wire translation.

## Topics and tests

| Topic | Type / description |
|---|---|
| `/localization/kinematic_state` | `nav_msgs/Odometry` (map-frame axle pose) |
| `/vehicle/status/velocity_status` | `agilex_msgs/VelocityReport` (encoder speed & yaw rate) |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` |
| `/planning/mission_planning/goal` | `geometry_msgs/PoseStamped` (axle goal + heading) |
| `/planning/differential/path` | Latched `nav_msgs/Path` (empty cancels motion) |
| `/planning/differential/costmap` | Latched footprint-inflated `nav_msgs/OccupancyGrid` |
| `/planning/differential/status` | Latched `std_msgs/String` |
| `/planning/differential/markers` | Latched green path, blue footprints, yellow goal |
| `/control/differential/status` | Latched `std_msgs/String` |
| `/control/differential/cmd_vel` | `geometry_msgs/TwistStamped` (linear speed & yaw rate) |
| `/vehicle/rpm_command` | `agilex_msgs/WheelRpm` (physical wheels) |
| `/control/predicted_path` | `nav_msgs/Path` (short constant-command preview) |

```bash
./scripts/test_software.sh differential
RUN_ROS_INTEGRATION=1 ROS_DOMAIN_ID=88 ./scripts/test_software.sh differential
```