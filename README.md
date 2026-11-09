# agilex_stack

A profile-driven ROS 2 robot app for simulation, manual driving and autonomous
path following. Every robot is a saved JSON profile in `config/vehicles/`.
The app starts without a vehicle selected; choose a profile or create one in
Vehicle Builder. Geometry, motion limits, connections and sensor mounting come
from that profile throughout the session.

```bash
./scripts/setup.sh          # install dependencies and build, first installation
./launch.sh                 # driving app
./launch_vehicle_builder.sh # standalone profile editor
```

The two supplied examples are **AgileX Hunter 2.0** and **Diff drive robot**.
Both use the same selection, validation, profile snapshot and supervision
workflow. Vehicle names and filenames do not select special behaviour.
Supported behaviour comes from kinematics and registered driver adapters.

## Configure a robot

1. Open **Vehicle Builder…** from the vehicle menu, or run its standalone launcher.
2. Create a profile, or edit/copy an existing saved profile.
3. Set body/wheel geometry, axle count, limits, base connection and sensors.
4. Save, then select the saved profile in the app.
5. Stop and Start after editing a profile; an active session uses a frozen snapshot.

New profiles have no connected base or sensors. A profile without a supported
hardware adapter can still use a compatible simulator. Unsupported combinations
show a reason before starting; an empty selection never falls back to hardware.

## Run a session

Choose **Simulation** or **Robot**, and a supported operation. For autonomy,
select an existing reviewed map, then **Start → Initial pose → Engage → Set goal**.
**Disengage** stops motion and keeps observation running. **Stop** closes the
session. The app checks the selected packages/devices and requires the profile's
feedback before allowing motion.

For differential manual driving, select **Robot → Manual driving**, Start,
release both bumpers and hold the manual enable bumper. Autonomous ESP32 driving
uses the ROS enable bumper after Engage. See [differential driving](docs/differential.md)
for the measured dimensions, wheel signs and measured wheel odometry.

The planned reference is green, planned footprints are blue and the controller
preview is magenta. The **Paths**, **Prediction** and **Debug** layers control
these overlays. **Rec** records session topics and saves the profile/runtime
snapshots with the bag. **Check sensors** resolves this profile's adapters and
checks their live feedback with motion inhibited.

## Current capabilities

| Kinematics / base | Simulation | Robot operation |
|---|---|---|
| Two-axle Ackermann | Hybrid A* with truck MPC or LQR | Hunter CAN adapter with configured LiDAR and IMU adapters |
| Single-axle differential | Geometric/A* planner and continuous Pure Pursuit | ESP32 serial adapter: manual or autonomous driving |
| Other base protocols | Compatible simulation can run without a base adapter | Implement/register the protocol adapter |
| Four-wheel steering / multi-axle Ackermann | Profile and preview | Runtime adapter still required |
| Trailer attachments | Profile-based trailer runtime still required | No privileged vehicle-specific fallback |

Airy, Helios and WT905 adapters are reusable sensor connections. Connected
unsupported sensors require an adapter; **Not connected** is placement only.
Differential sensor sessions use measured wheel speed, IMU yaw rate and LiDAR
scan-to-map correction. Profiles without sensors retain wheel dead reckoning.
With LiDAR and IMU configured, **Record rosbag → Stop → Make map** creates a map
using the recording's saved sensor calibration. Differential recording uses
manual gamepad control. Review the map before autonomy; see
[sensor setup and mapping](docs/differential.md). **Rec** records ordinary runs
without raw LiDAR.

For live 2D mapping on the ESP32 differential robot, select **Robot →
2D mapping (SLAM) → Start**. Drive with the manual enable bumper, revisit areas
for loop closure, then **Save SLAM map** before Stop. Install SLAM Toolbox with
`sudo apt-get install ros-lyrical-slam-toolbox` (substitute your ROS distribution).
See [2D mapping](docs/differential.md#live-2d-mapping-with-slam-toolbox).

## Build and test

```bash
./scripts/build.sh differential  # ESP32, differential planning/control/sim and app
./scripts/build.sh sim           # simulation packages and app
./scripts/build.sh all           # all workspace packages
./scripts/test_software.sh differential
RUN_ROS_INTEGRATION=1 ROS_DOMAIN_ID=88 ./scripts/test_software.sh differential
```

Build profiles select software only; they do not select a robot. Artifacts live
under `build/$ROS_DISTRO`, `install/$ROS_DISTRO` and `log/`. See
[building](docs/building.md) for dependency installation and selective builds.
The ROS target is Ubuntu 26.04 / ROS 2 Lyrical; the packages also support the
existing Humble/Jazzy environments described in their individual documentation.

Direct launch always requires a saved profile:

```bash
source /opt/ros/lyrical/setup.bash
source install/lyrical/local_setup.bash
ros2 launch agilex_bringup agilex.launch.py sim:=true \
  vehicle_profile:="$PWD/config/vehicles/diff_drive_robot.json"
./launch_terminals.sh sim vehicle_profile:="$PWD/config/vehicles/agilex_hunter_2.json"
```

`component:=tf|sim|planning|control|visualization|...` starts one resolved
component. It still requires a profile. The `rviz` component opens only a viewer
and can run before selection. Use the app/session manager for supervised robot
operation and permission heartbeats.

## Code boundaries

- `vehicle_profiles.py`: profile storage/validation, parameter adapters and generated URDF.
- `vehicle_runtime.py`: registered drivers and operation-specific capability/feedback plans.
- `session.py` / `session_node.py`: preflight, process ownership, snapshots, recording, permissions and watchdogs.
- `src/planning/`: ROS adapters and planning cores, selected by kinematics/capability.
- `src/control/`: controller cores and ROS adapters; differential commands use body twist and physical wheel RPM.
- `src/vehicle/`: protocol adapters, differential state estimation and vehicle descriptions.
- `src/gui/`: profile selection/editor and visualization, sharing the supervisor's API.

Details: [vehicles](docs/vehicles.md), [interfaces](docs/interfaces.md),
[differential planning/control](docs/differential.md), [run sequence](RUN_SEQUENCE.md),
and each planner/controller/driver package's README.
