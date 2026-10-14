# Record, create, inspect

## Record a new run

```bash
source /opt/ros/lyrical/setup.bash
./scripts/install_deps.sh sensors
./scripts/build.sh sensors
./scripts/can_up.sh can0
./scripts/test_hardware.sh all
./launch.sh mapping
```

The launcher opens TF, CAN telemetry, LiDAR, IMU and bag recording in separate
Terminator windows. The recorder waits for a sample from each required sensor
before recording. If a sensor fails its check, fix it and start a new session.

Drive manually with the RC transmitter. CAN is **receive-only**: the node
publishes velocity/steering/mode reports, has no engage service or command
subscriptions, and sends no frames even when shutting down. No planner,
controller or joystick publisher starts in this profile. Stop other driving
sessions first; receive-only mode does not disable an independently running
CAN command node.

Press **Ctrl+C in the original calling terminal** when finished. Shutdown
flushes the recorder before stopping the sensors. Do not close the recorder
with a forced kill while it writes metadata. A successful bag has
`metadata.yaml` and one or more `.mcap` files.

```bash
IMU_PORT=/dev/ttyUSB0 BAG_ROOT=/path/to/bags ./launch.sh mapping
./launch.sh mapping can_interface:=can1 imu_port:=/dev/ttyUSB1
```

For already-running sensors, use `./scripts/record_bag.sh` or
`./scripts/record_bag.sh /path/to/new-bag`. It refuses existing output paths.

Recorded topics: `/rslidar_points`, `/sensing/imu/imu_data`,
`/vehicle/status/{velocity_status,steering_status,control_mode}`, `/tf`,
`/tf_static`, `/rosout`. The explicit list prevents unrelated driving commands
from appearing in these bags. The current mapper uses only LiDAR; the other
sensors are retained for later fusion and diagnostics.

## Use the October 9 recordings

These were read directly from their MCAP files; the original bags remain untouched.

| Bag under `../agilex_old/allSensorLaunch/rosbags/` | LiDAR scans | Actual LiDAR span | LiDAR rate |
|---|---:|---:|---:|
| `lab_20261009_110656` | 797 | 79.59 s | 10 Hz |
| `lab_20261009_112049` | 706 | 70.50 s | 10 Hz |

The second bag's overall duration is 316 s, but LiDAR covers only the first
70.5 s. `inspect` reports actual per-topic coverage and gaps, rather than
assuming all sensors cover the bag's full duration. Both use
`/rslidar_points`, frame `lidar_link_top`, and XYZI point fields. The old IMU
topic is `/imu`; CAN is raw `/CAN/can0/receive`. The mapper handles these bags
without building the old `can_msgs` package because it deserializes only
PointCloud2. Those raw CAN frames are not directly compatible with the new
localization velocity topic when replaying a bag.

```bash
./scripts/install_mapping_deps.sh
./scripts/map.sh inspect ../agilex_old/allSensorLaunch/rosbags/lab_20261009_110656
./scripts/map.sh create ../agilex_old/allSensorLaunch/rosbags/lab_20261009_110656 lab_test
```

You can pass a single `.mcap` or `.db3` file, or a ROS 2 bag directory.
If the cloud topic differs, add `--topic /rslidar_points_front`. For an early
smoke test, add `--max-scans 50`. For a different calibration/configuration:

```bash
./scripts/map.sh create <bag> lab_calibrated --config /path/to/mapping.yaml
```

## What creation does

The backend is [KISS-ICP](https://github.com/PRBonn/kiss-icp), pinned to
v1.3.0. This wrapper reads scans offline without publishing to ROS or touching
CAN. It filters invalid/out-of-range points and the truck body, transforms
points into the configured rear-axle frame, registers the scans, and retains
one representative per 10 cm map voxel. The initial truck rear axle is the
map origin **if the configured sensor mounting is correct**. The effective
configuration and original sensor frame are stored with the result.

`scripts/mapping.yaml` defaults to the mounting from current bringup:
LiDAR at `(0.82, 0, 0.305)` m relative to the rear axle, aligned axes. An old
frame name cannot confirm those values. Verify height, translation and
orientation against the mounting used when recording before relying on the
map for localization.

If the trailer was attached, add `--trailer`. This conservatively excludes
points within 3.8 m behind the truck; it also removes nearby surroundings.
It does not estimate the trailer angle. A truck-only recording is preferable
for this first backend. The provided `lab_20261009_110656` draft used this
conservative filter because trailer presence was unconfirmed.

The mapper rejects large scan gaps, changing sensor frames, too-small scans,
non-finite poses and large pose jumps. A failed run does not leave a selectable
partial map. Existing names are never overwritten; use a new name to compare
settings.

## Review and use the result

Each `maps/generated/<name>/` contains:

- `pointcloud_map.pcd`: uncompressed binary XYZ, readable by current localization.
- `preview.png`: top view, with the estimated truck path in red.
- `trajectory.csv`: receive timestamps and complete estimated transform matrices.
- `map_metadata.yaml`: source, calibration, scan count, draft status and settings.
- `README.md`: limitations and review reminder.

Open the PNG first. Check for duplicated/bent walls and implausible height or
path changes. Then view the complete cloud in RViz:

```bash
./scripts/install_deps.sh localization
./scripts/build.sh localization
./scripts/map.sh preview generated/lab_test
```

Localization can independently use it with live sensors:

```bash
./launch.sh sensors
# Separate shell; the sensor terminals remain running:
./scripts/run_component.sh localization map:=generated/lab_test
./scripts/map.sh preview generated/lab_test
```

Use RViz's 2D Pose Estimate to seed alignment, and inspect matched scans.
This does not start a planner or controller.

This initial backend has no loop closure, IMU/wheel fusion, or per-point
deskew (the old XYZI scans have no point acquisition times). Its output is
an unreviewed localization map, not calibrated ground truth. Stationary
points, moving objects and accumulated drift can remain.

V5 needs `lanelet2_map.osm` as well as the cloud: reviewed drivable boundaries
and obstacles in the same coordinate frame. That geometry is a later mapping
step. Empty/unscanned space is not automatically marked drivable, and the
launcher rejects V5 maps missing the OSM file. Add loop closure and a
drivable-area editing workflow after reviewing this first result.
