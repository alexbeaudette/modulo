# Modular vehicles

The app selects a saved profile, resolves its supported operation, checks
packages/devices, then starts a supervised session. One vehicle runs per app
session. Stop before switching vehicles or applying saved profile changes.

## AgileX Hunter 2.0

`config/vehicles/agilex_hunter_2.json` is the saved Hunter tractor profile,
alongside `diff_drive_robot.json`. Select **AgileX Hunter 2.0** in the app,
then open **Vehicle Builder…** to edit its geometry, limits, CAN interface,
IMU device/baud and sensor mounting. Stop and Start after saving changes.
The profile uses the builder's generated vehicle model so edits also update
the displayed geometry and sensor transforms.

The Hunter uses Ackermann kinematics, the existing calibrated `hunter_can`
driver, Hybrid A* and truck MPC/LQR. Its CAN driver starts receive-only and
restarts on Engage, with the existing fresh-feedback requirements. The saved
connections are used for sensor checks, recording and launching; they are
independent of the legacy CAN/IMU fields. The Helios SDK currently retains its
`lidar` frame and 6699/7788 ports from `rslidar_helios.yaml`.

This profile supports the tractor in Robot and Simulation modes. The existing
**Hunter 2.0 (built-in)** option remains available for the trailer workflow.
Other Ackermann profiles can select the Hunter CAN adapter when using that
hardware; arbitrary custom base protocols still need their own adapter.

## Differential robot: first run

```bash
./scripts/setup.sh manual   # first install; sudo is needed for dependencies
# Or, with dependencies already installed:
./scripts/build.sh manual
./launch.sh
```

1. Select **Diff drive robot** in the vehicle menu.
   Stop the sibling workspace's launcher first; both copies use the same devices.
2. Open **Vehicle Builder… → I/O**, select **ESP32 differential base**, and
   check the USB device, baud rate, gamepad index/mapping and RPM ceiling.
   The supplied preset starts with `/dev/ttyACM0`, 115200 baud, gamepad 0,
   and the working stack's 150 RPM ceiling. Save the profile.
3. Use **Check sensors** to check the selected base/gamepad without enabling
   motion, or **Start** to open a manual session.
4. Wait for Base and Gamepad feedback. Release both bumpers, then hold the
   manual enable bumper (default left bumper) to drive. Both/neither bumper
   stops. **Stop** inhibits manual/autonomous input and closes the session.
5. **Rec** records commands, wheel feedback, gamepad, permissions and available
   sensor data (raw LiDAR excluded). Stop recording/session to flush the bag;
   the profile and resolved runtime are copied into the bag directory.

No map, planner, steering feedback or localization is required for manual
operation. The view uses `base_link`, so it shows the robot and available
LiDAR around it without inventing a world pose. The display is not an
obstacle-stop controller.

Base readiness means current, validated ESP32 communication and a live command
selector. The firmware's `motor_ok` and `position_ok` flags are shown under
**Base status** and recorded. They remain diagnostic in manual operation,
matching the original working driver; false flags do not block joystick input.
**Check sensors** checks communication, not whether the motors can move.

The preset is deliberately base-only: add the Airy/WT905 after checking their
connections and physical mounting. A sensor with **Not connected** is placement
only. The imported IMU protocol is identical to the existing WT905 driver, so
both robots use `agilex_vehicle/wt905_imu`. Airy uses its own retained Python
decoder; there is no second IMU package, external workspace overlay, or copied
build/install/log directory.

The body/wheel dimensions in this preset are unmeasured template values.
Manual commands are capped in RPM. Confirm geometry, motor/feedback signs,
wheel calibration and effective track width before adding metric motion
control. The existing feedback alternates wheel-position samples; converting
it to measured speed requires accounting for sample timing and resets.

## Implemented capabilities

| Vehicle | Operation | Simulation | Mapping/autonomous goals |
|---|---|---|---|
| Built-in Hunter | Existing observation/Engage workflow | Existing truck/trailer simulation | Existing workflow |
| Saved AgileX Hunter 2.0 | Hunter CAN observation/Engage workflow | Truck-only Hybrid A* + truck MPC/LQR | Existing tractor localization and goal driving |
| Custom two-axle Ackermann | Truck-only simulation | Hybrid A* + truck MPC/LQR | Custom hardware unavailable |
| Differential + ESP32 serial | Manual driving, live base/gamepad/sensors, sensor checks, run recording | Unavailable | Await calibrated odometry and differential planning/control |
| Four-wheel steering | Profile/preview | Unavailable | Unavailable |

Unsupported features stay disabled with a reason. Selecting an installed
package/executable alone cannot make an arbitrary driver compatible.

## Code responsibilities

- `vehicle_profiles.py`: profile storage, geometry/limits, schema validation
  and generated URDF. Existing version-1 profiles remain supported.
- `vehicle_runtime.py`: driver registry, typed adapter settings and resolved
  session plans. A plan declares component/node definitions, connections,
  operation-specific feedback, engage/restart behavior and feature limits.
- `session.py`: device/package preflight, process ownership, log/profile
  snapshots, recording and cleanup. Hardware-specific restart requirements
  come from the plan. The serial bridge is not restarted to Engage/Disengage.
- `session_node.py`: shared service/status API, live feedback and permission
  heartbeats. The required feedback comes from the resolved plan. The same
  plan drives status choices, sensor checks and launch construction.
- `vehicle_serial`: ESP32 wire protocol and one command selector. The selector
  owns manual/ROS source selection; the bridge owns the final RPM/timeout/
  feedback boundary. The GUI never writes directly to serial.
- `airy_lidar`: reusable Airy driver. Sensor geometry/frames come from the
  same profile used to build the displayed model.

The legacy empty profile path still selects Hunter. Its CAN/IMU UI fields
are normalized into its adapter configuration. Its existing receive-only
startup and engage-time CAN restart remain intact.

At Start, the profile and resolved plan are frozen under `log/gui_*/`.
Later component launches use the snapshot, so editing the saved profile cannot
change an active run. A valid profile, available software, accessible devices
and live feedback are checked separately.

## Adding another vehicle

For an existing supported combination, use New vehicle/Save as new in the
builder, set geometry and driver/sensor settings, save and select it. No source
changes or per-profile compilation are needed. Its drivers must be built.

For a new base protocol, implement a small ROS driver/adapter under
`src/vehicle/`, register its typed settings and node definitions in
`vehicle_runtime.py`, and declare its feedback and lifecycle behavior there.
Reuse sensors and kinematics independently. Extend the shared runtime tests;
do not add robot-name branches to the GUI/session supervisor.

A new kinematic arrangement also needs appropriate simulation and compatible
planning/control modules before autonomous operation can be advertised. The
next differential milestone is calibrated feedback/state estimation and
profile-based mapping, followed by differential simulation and goal driving.
