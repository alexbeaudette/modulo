# Differential planning and control

```bash
./scripts/setup.sh differential   # dependencies + build, first installation
# With dependencies already installed:
./scripts/build.sh differential
./launch.sh
```

Select **Diff drive robot**, choose **Simulation → Autonomous driving**, select
a map, then **Start → Initial pose → Engage → Set goal**. The planner and
controller menus select **Differential straight-line / A*** and
**Differential Pure Pursuit**. Simulation uses differential kinematics, wheel
RPM limits, acceleration limits and a command watchdog; no hardware starts.
The reference is green, planned footprints are blue, and the short command
preview is magenta (the **Prediction** layer).

For the physical robot, choose **Robot → Autonomous driving**. Start the
session, wait for Base, Gamepad and Pose, place the axle midpoint with
**Initial pose**, and Engage. Release both bumpers, then hold the **ROS enable
bumper** (default right bumper) while following the goal. Releasing it stops
motion. Disengage inhibits autonomous commands; Stop closes the session.
**Robot → Manual driving** retains the existing left-bumper/stick operation.

## Measured geometry

The saved profile uses the user's drawing and measurements from 2026-11-04.
Dimensions are marked verified; wheel/encoder direction signs and sensor
connections still require live checks.

| Field | Measurement |
|---|---|
| Body length × width × height | 0.62 × 0.39 × 0.20 m |
| Track width, wheel centre to wheel centre | 0.20 m |
| Wheel radius / full width | 0.08 / 0.09 m |
| Wheel ground-contact width | 0.06 m (plus 0.015 m each side off the ground) |
| Rear overhang, axle midpoint to back of body | 0.24 m |
| Axle count | 1 |

The floor point directly below the axle midpoint is `base_link`; the one-axle model does not use wheelbase or
steering angle. **Limits** sets forward speed (0.8 m/s in the saved profile), yaw rate
(90°/s), and acceleration (0.5 m/s²). Turns and braking clearance can reduce
the commanded speed.
**I/O** sets the wheel RPM ceiling
(150 initially) and wheel mapping/signs. Stop and Start after saving changes.
The profile snapshot freezes geometry throughout a running session.
The Session card's **Max speed** control adjusts the autonomous limit before
Start or while running. A live change pauses motion, waits for standstill, and
replans the saved goal with the new limit; release both bumpers and hold ROS
enable again to resume. It works for AgileX Hunter sessions too. Changes are
recorded in `speed_limits.jsonl` and do not edit the saved vehicle profile.

Planner clearance, controller collision checks, wheel RPM conversion, odometry,
simulation and the displayed model all use this profile. Changing track width
changes turn calibration; changing wheel radius changes RPM-to-speed conversion.
The firmware reports encoder positions in centimetres, so their distance scale
is taken from the firmware rather than synthesized from commanded RPM.

## Planning and tracking

`differential_planner` tries a direct line first, then 8-connected 2D A* with
no diagonal corner crossing. It shortcuts the result using collision-checked
lines, then rounds corners with collision-checked quadratic curves. Inputs
are a reviewed `lanelet2_map.osm` or ROS map-server `map.yaml`;
unknown cells and space outside the map are blocked. Lanelets, parking lots
and free parking spaces are drivable; obstacles and occupied bays are blocked.
Goals can be behind the robot or outside the current LiDAR view: routing uses
the saved map, independently of the live scan. A mapped free goal can still be
rejected after footprint inflation. The saved robot needs about 0.58 m from
blocked space to the axle midpoint, including the margin and grid allowance.

Newly generated maps export `planning_occupancy.yaml` with physical observed
free space, separate from the clearance-filtered display/parking boundary.
Differential planning on these maps checks an oriented rectangle covering the
body, wheels and off-centre axle, plus the existing 8 cm margin. Translation
and the complete pivot sweep are checked against occupied and unknown cells.
The heading-aware planner permits a lengthwise passage without assuming the
robot can rotate there. These routes use measured stops at corners before
turning. Older maps without physical occupancy retain the enclosing-circle
planner and its conservative clearance.
New goals cancel the old path and wait for measured standstill before planning.
Planner and controller status are displayed separately; planning failures stay
visible while the controller is idle. Planner decisions and failures are saved
in the session's `planning.log`.
On a robot with LiDAR and physical planning occupancy, a session-local planning
grid adapts to fresh scans within 8 m. Repeated rays can clear saved obstacles
or reveal previously unknown free cells; repeated obstacle hits mark new
blocked cells. Floor/self returns still stop visibility rays. Hidden space,
the sensor's near blind zone and missing returns cannot be cleared by timeout.
Updates require a fresh accepted scan match, fresh odometry and TF at the scan
timestamp. Pose jumps reset the live grid. The localization map files stay
fixed. A changed route is cancelled and replanned from measured standstill;
the controller independently checks current LiDAR and its braking sweep.
The app shows live-cleared cells in green and new blocked cells in red.

The current robot profile includes an Airy floor plane and two narrow front-corner
self-return boxes, measured from `diff_drive_test_2` and a stationary scan.
They remove the same fixed returns seen through 8.55 m of recorded driving;
other nearby points still trigger the LiDAR collision stop. If the Airy or
its clamps move, check and recalibrate these values before autonomous driving.
The calibration record is in `config/calibrations/diff_drive_2026-11-04.json`.
The Airy decoder's horizontal angle correction was repaired on 2026-11-04.
Select `generated/diff_drive_test_2_calibrated` for autonomy; earlier generated
maps used the old cloud projection and are rejected at launch. The corrected
map was rebuilt from the existing recording without new driving.

`differential_controller` follows the continuous route with Pure Pursuit
(35 cm lookahead initially), commanding linear velocity and yaw rate together.
It looks through intermediate waypoints instead of stopping at each one.
At tight corners it tries shorter lookaheads and lower speeds, accepting only
collision-free motion. It pivots if the target lies substantially behind it.
At the final position it rotates to the goal heading and holds stopped.
The controller parameter `stop_at_corners:=true` selects stop-and-turn behaviour;
rectangular-footprint routes require it. Initial position/yaw tolerances are
4 cm / 0.04 rad. Driving is forward only; a goal behind the robot starts with
an in-place turn. These are geometric paths, without scheduled arrival times.

The controller limits speed, yaw rate, acceleration and physical wheel RPM.
The 0.8 m/s setting is a ceiling; curves and braking can request less. Startup
ramps from the previous applied command instead of restarting from each
coarse encoder sample. The ramp resets while the ROS bumper is released,
on input loss and on collision stops; enabling motion starts it from zero.
It checks both the requested and measured motion over a reaction/braking
sweep. Stale/malformed odometry, invalid paths/maps, session inhibit, pose
jumps, and missing configured LiDAR checks stop commands. Pose jumps invalidate
the path and require a new goal. The app's existing map/LiDAR stop switches
control the corresponding runtime checks; planning always checks the map.

## Airy, IMU and mapping

The profile configures **RoboSense Airy** and **WIT WT905** adapters.
Positions are relative to the
floor point directly below the drive-wheel axle midpoint (`base_link`):
x forward, y left, z up. Sensor z is height above the floor; mounting
roll/pitch/yaw are in degrees. The Airy is at `(0.38, 0, 0.28)` m and the IMU
at `(0.28, 0, 0.28)` m. Both are centered and forward-facing, but the Airy's
native cloud axes are not the robot axes. The 2026-11-04 recording exposed the
incorrect zero-rotation assumption: floor returns appeared on a tilted side
plane. Its current roll/pitch/yaw estimate is approximately
`(-105.255, 24.308, -96.406)` degrees, fitted from the recorded floor planes
with the forward hemisphere defining heading. This estimate needs live scan
alignment review; it is not a precisely measured mechanical mounting angle.
The IMU rotation remains zero. Fit evidence is saved in
`config/calibrations/diff_drive_2026-11-04.json`.
The Airy uses the driver's default IP `192.168.1.200` and ports
6699/7788; the IMU uses the Hunter-style WT905 USB ID at **9600 baud**, verified
from live gyro/angle packets on 2026-11-04. Confirm sensor readiness with
**Check sensors** before recording.

With connected sensors, autonomous sessions feed measured encoder velocity to
`agilex_localization`. Fresh IMU gyro data supplies yaw rate, rotated using the
profile's mounting. Airy scans correct drift against `pointcloud_map.pcd` using
planar scan matching. **Initial pose** seeds alignment; pose becomes available
after a successful match. Wheel/IMU data and accepted matches must stay fresh
(0.5 s / 0.3 s / 2 s respectively), otherwise pose publication stops and the
controller/session watchdogs inhibit motion. In-place turns are excluded from
stationary gyro-bias calibration. This is planar wheel/gyro dead reckoning
with scan-to-map correction, not full inertial SLAM.

Ordinary **Manual driving → Start** requires only the ESP32 base and gamepad;
the configured IMU and LiDAR are started by **Check sensors** and **Record
rosbag**, or by an autonomous session.

To create a new map using the app:

1. Build with `./scripts/build.sh differential`. Install the offline mapper
   once with `./scripts/install_mapping_deps.sh` if it is not already installed.
2. Select the calibrated profile and **Robot**, then use **Check sensors**.
3. From idle, choose **Record rosbag**. This starts the sensors, measured wheel
   velocity and manual driving without requiring an existing map. Release both
   bumpers and hold the manual enable bumper to drive. Remain still for the
   opening second, then drive slowly through the area.
4. Press **Stop** to flush the recording. Select it and choose **Make map**.
   The mapper uses the saved recording's `vehicle_profile.json` for LiDAR/IMU
   mounting, body filtering and width. Editing the current profile does not
   change an older recording's calibration.
5. Review the generated walls and free floor, choose **Autonomous driving**,
   then **Start → Initial pose → Engage → Set goal**. Hold the ROS enable
   bumper for autonomous motion; releasing it stops motion.

Use the app for differential map recording: its supervisor supplies the manual
permission heartbeat. The ordinary **Rec** button excludes raw LiDAR and is
not a mapping recording. Offline processing remains available via
`./scripts/map.sh create <bag> <new-name>` and automatically uses a saved profile
when present. Bags without a profile still require explicit calibration in the
mapper config. Sensor profiles with only an IMU use wheel/gyro dead reckoning;
profiles with no sensors retain wheel-only odometry. Neither corrects map drift.

## Live 2D mapping with SLAM Toolbox

Install the optional algorithm package in your terminal (sudo asks for your
computer login password):

```bash
sudo apt-get install ros-lyrical-slam-toolbox
./scripts/build.sh differential
./launch.sh
```

Replace `lyrical` with your ROS distribution when needed. The dependency setup
script includes SLAM Toolbox for differential/manual/localization/all installs.
An ordinary driving session can still run without this optional package.

1. Select the differential robot profile with a connected LiDAR adapter.
2. Select **Robot → 2D mapping (SLAM) → Start**. No existing map is required.
3. Wait for wheel feedback, LiDAR, gamepad and SLAM pose readiness. Release
   both bumpers, then hold the manual enable bumper to drive slowly.
4. Return through previously mapped areas so SLAM can find loop closures.
5. Release the bumper and click **Save SLAM map**, enter a new name, and wait
   for the saved message before pressing **Stop**. Stop discards the unsaved
   in-memory mapping session.
6. Inspect `maps/generated/<name>/map.pgm` and the live wall alignment. For
   autonomy, switch to **Autonomous driving**, select the saved map, Start,
   set Initial pose, then Engage as usual.

Mapping uses measured encoder odometry on `/odom` and `odom → base_link`;
SLAM Toolbox owns `map → odom`. The app receives the corrected map-frame pose
on its existing `/localization/kinematic_state` interface. Autonomous planners
and controllers cannot engage during mapping. Loss of required feedback or a
component exit inhibits manual commands until readiness recovers.

The bridge transforms LiDAR points using the frozen vehicle profile, excludes
the body and configured self-return boxes, and projects the 0.25–1.5 m height
band into `/slam/scan`. The virtual scanner is level and sits at the LiDAR's
configured x/y position. This is a flat-floor mapping mode. Its local odometry
uses wheel encoders; the IMU is launched if configured but is not fused into
this mapping odometry. Airy has no per-point timing, so no scan deskew is
applied. Wheel signs and distance calibration still need physical verification.
Parameters live in `agilex_localization/config/slam_toolbox.yaml`.

Saving writes standard `map.yaml`/`map.pgm`, physical `planning_occupancy.yaml`,
a vertically extended wall reference `pointcloud_map.pcd` for the existing
planar localizer, metadata and the frozen vehicle profile. Unknown cells remain
blocked for planning. Maps are marked draft/unreviewed and existing names are
never overwritten. This saves a map snapshot, not a resumable SLAM pose graph.
The existing **Record rosbag → Make map** workflow remains separate; its
KISS-ICP backend still has no loop closure.

Upstream: [SLAM Toolbox](https://github.com/SteveMacenski/slam_toolbox).

## Wheel feedback and hardware assumptions

The ESP32 alternates cached centimetre-position fields without wheel sample
timestamps. Odometry integrates pairs of replies and rejects discontinuities;
one serial-period sample skew remains. It publishes pose only with usable
`position_ok` feedback. That flag remains diagnostic for manual driving.

Command and encoder channel mappings are independent. The saved robot uses
`swap_command_wheels=false`, both command signs −1, `swap_wheels=true` for
feedback, and both encoder signs −1. The command correction follows the
2026-11-04 autonomous run: the user observed backward travel while the IMU
showed the requested turn direction. Negating and unswapping the command
channels reverses translation while retaining that turn direction. This
inference still needs a low-speed physical forward/turn check after restart.
The right encoder sign was
corrected from `diff_drive_map_test`: its old forward-speed estimate tracked
turning instead of translation; correcting the sign brings wheel yaw into
agreement with the IMU. Verify straight travel and turns before autonomy. Typed
`WheelRpm.left_rpm/right_rpm` commands mean physical left/right, forward
positive; only the serial adapter translates them to legacy wire labels.
Manual stick mixing is unchanged.

## Interfaces and verification

| Topic | Type / meaning |
|---|---|
| `/localization/kinematic_state` | `nav_msgs/Odometry`, map-frame axle pose |
| `/vehicle/status/velocity_status` | `agilex_msgs/VelocityReport`, measured encoder speed and yaw rate from paired replies |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped`, reset axle pose |
| `/planning/mission_planning/goal` | `geometry_msgs/PoseStamped`, axle goal including heading |
| `/planning/differential/path` | Latched `nav_msgs/Path`; empty cancels motion |
| `/planning/differential/costmap` | Latched footprint-inflated `nav_msgs/OccupancyGrid` |
| `/planning/differential/status` | Latched `std_msgs/String` |
| `/planning/differential/markers` | Latched green path, blue footprints, yellow goal |
| `/control/differential/status` | Latched `std_msgs/String` |
| `/control/differential/cmd_vel` | `geometry_msgs/TwistStamped`, linear speed / yaw rate |
| `/vehicle/rpm_command` | `agilex_msgs/WheelRpm`, physical wheels |
| `/control/predicted_path` | `nav_msgs/Path`, short constant-command preview (not an optimizer prediction) |

```bash
./scripts/test_software.sh differential
RUN_ROS_INTEGRATION=1 ROS_DOMAIN_ID=88 ./scripts/test_software.sh differential
```

Tests exercise obstacle routing, footprint inflation, wheel conversion,
alternating feedback, encoder resets, closed-loop tracking, final heading,
watchdog stopping, profile propagation, and a ROS planner/controller/simulator
chain. These tests use no robot hardware; wheel/encoder signs, live sensor
connections and localization alignment still need physical verification.
