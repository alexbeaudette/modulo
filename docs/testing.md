# Test components independently

## PS4 gamepad without the robot

This checks the input part of stage 1 of the [bring-up order](../README.md#bring-up-order).
Connect the PS4 controller using a USB data cable. The ROS `joy` package is
required (included by `./scripts/install_deps.sh sim`). In a terminal at the
workspace root:

```bash
source /opt/ros/lyrical/setup.bash
export ROS_DOMAIN_ID=25
export ROS_LOG_DIR="$PWD/log/joy_check"
mkdir -p "$ROS_LOG_DIR"
ros2 run joy joy_enumerate_devices
ros2 run joy joy_node --ros-args -p device_id:=0 -p autorepeat_rate:=20.0 -p deadzone:=0.05
```

Select the controller's device ID from the enumeration if it is not `0`.
In a second terminal:

```bash
source /opt/ros/lyrical/setup.bash
export ROS_DOMAIN_ID=25
export ROS_LOG_DIR="$PWD/log/joy_check"
ros2 topic echo /joy sensor_msgs/msg/Joy --qos-reliability best_effort
```

Move one control at a time and record its zero-based index and sign:

| Control | Check |
|---|---|
| Left stick up/down | Speed axis; up should give positive speed, down negative |
| Right stick left/right | Steering axis; left should give positive steering |
| L1 | Intended manual deadman button |
| R1 | Intended autonomous-enable button, if enabled later |
| Options | Intended explicit engage button |
| Sticks released | Values return to zero within the deadzone |

Hold a stick steady and check that messages continue; the explicit 20 Hz
autorepeat keeps a held input fresh for the vehicle's 0.5 s joystick timeout.
Unplug the controller and observe whether publication stops or neutral input
arrives; confirm the resulting stop behaviour on the robot later.

The current vehicle configuration uses speed axis `1`, steering axis `3`,
deadman button `4`, autonomous-enable button `5` and engage button `7`.
These are existing defaults, **not a verified PS4 mapping**. Match the observed
indices to the `joy_*` settings in
`src/vehicle/agilex_vehicle/config/hunter_can.param.yaml` before robot use.

These commands launch only the joystick publisher and topic viewer. They do
not run CAN, mapping, localization, a planner or a motion controller. Passing
this check establishes input detection and mapping; it does not establish
vehicle steering direction, braking or e-stop operation. Ctrl+C stops each
command.

The existing software checks for arbitration, command timeouts and CAN-mode
supervision can run separately with `./scripts/test_software.sh hardware`.
With the default configuration, releasing the manual deadman can hand control
back to a fresh autonomous command. For the first live manual-driving test,
run without a planner/controller producing autonomous commands.

## Plug the laptop into the robot

The defaults target the Jetson (`can1`, `/dev/ttyUSB_IMU`). For sensors
connected directly to a laptop, first apply the
[laptop overrides](../RUN_SEQUENCE.md#sensors-plugged-directly-into-a-laptop).

These are optional independent diagnostics. Once `./scripts/setup.sh mapping` has
completed, `./scripts/map.sh record <name>` runs the normal recording/mapping
workflow; it already checks for incoming samples from all three sensors.


```bash
./scripts/build.sh sensors
./scripts/can_up.sh can0
./scripts/test_hardware.sh lidar
./scripts/test_hardware.sh imu imu_port:=/dev/ttyUSB0
./scripts/test_hardware.sh can
./scripts/test_hardware.sh all
```

Each check starts only its requested drivers, waits for a ROS sample, writes
the driver log and sample under `log/runtime_...`, reports PASS/FAIL, then
stops its processes. Missing/down CAN and inaccessible IMU ports fail with
setup instructions. No LiDAR message within 40 s fails the LiDAR check;
inspect its log, Ethernet address, and UDP ports configured in
`rslidar_helios.yaml` (2371/8311 for the Hunter LiDAR). Set
`SENSOR_TIMEOUT=60` to change the wait. A check refuses an already-running
driver with the expected name, so it cannot pass using that driver's sample.

CAN checks are receive-only: no chassis-mode requests, brake release, or
motion frames. A PASS means messages arrived; it does not validate axes,
units, calibration, emergency stops, or actuator behaviour. Do not run
another command-producing CAN session alongside these checks.

## Watch one component

```bash
./scripts/run_component.sh lidar
./scripts/run_component.sh imu imu_port:=/dev/ttyUSB0
./scripts/run_component.sh can receive_only:=true can_interface:=can0 # laptop
./scripts/run_component.sh tf
./scripts/run_component.sh localization map:=lab_T_map_oct_21
./scripts/run_component.sh hitch
./scripts/run_component.sh planning sim:=true
./scripts/run_component.sh control sim:=true
./scripts/run_component.sh sim sim:=true
./scripts/run_component.sh visualization
```

All are ordinary foreground commands; Ctrl+C stops the selected component.
Sensors, hitch, control and simulator can launch without loading a map or
resolving an unrelated package's configuration. These commands don't supply
their upstream inputs automatically. For planning/control tests, use
`./launch_terminals.sh sim` to supply localization, trailer state, map and trajectories,
then choose goals with RViz. Truck-only simulation uses
`./launch_terminals.sh sim trailer:=false planner:=straight_line_planner`; the existing
truck-only MPC now tracks the truck rear-axle reference and stops at its end.

## Software regression checks, without hardware

```bash
./scripts/test_software.sh hardware
./scripts/test_software.sh localization
./scripts/test_software.sh planner
./scripts/test_software.sh controller
./scripts/test_software.sh sim
./scripts/test_software.sh all
```

Build the relevant profile first and install its dependencies. `TEST_PYTHON`
can select an interpreter; by default the helper uses `.venv-mapping` when
it exists, otherwise system Python. Hardware node tests use a fake CAN bus.
The localization profile also runs the production localization process with
synthetic 50 Hz sensor feedback and 10 Hz scans on a private ROS domain. It
checks that active scan matching keeps pose feedback within the session's
0.5-second freshness limit; no vehicle driver is started. This test needs
local ROS communication to be available.
Workflow tests cover passive launch selection, map output compatibility,
sensor-frame filtering, map-independent components and process cleanup,
including flushing the recorder before stopping sensors. Localization tests
exercise scan matching with synthetic geometry.

Controller regression tests live in the top-level `tests/control/` directory,
separated into `truck_mpc`, `truck_trailer_mpc` (ROS adapter), `trailer_core`,
`truck_lqr` and `truck_trailer_lqr`.
The controller profile runs these against the source checkout. They cover
forward/reverse lines and curves, stopping, constraints, reference pairing and
invalid inputs. Controller folders contain no test suites, demos, or offline
parameter sweeps. Use the script above for controllers; `colcon test` only
collects tests that remain inside ROS packages.

For the lab T parking maneuver, replay the V5 planner, source MPC and simulated
steering/speed actuators together without ROS:

The C++ V5 option has native and ROS contract tests in the normal `planner`
profile. Its independent map/replay/reference audits are in
`tests/test_cpp_v5_planner.py`; `CPP_V5_OFFLINE` selects the built offline
executable. To exercise the same MPC/actuator diagnostic with native output,
pass `--native-reference /path/to/plan.reference.csv` to the command below.
The native solver and publisher remain entirely C++; this Python diagnostic
is development verification only.

```bash
OPENBLAS_NUM_THREADS=1 .venv-mapping/bin/python scripts/check_parking_mpc.py
```

The default truck start is `(2.89, -0.04, -2.9 deg)` and trailer goal is
`(6.07, 8.42, -82.5 deg)`, rounded from the Nov 8 runtime log. `--start`,
`--goal`, `--hitch-deg` and `--steer-delay-s` select another case; use
`--planner-params` and `--controller-config` to compare settings. The check fails
on a stall, jackknife, excessive path deviation, timeout, or final pose outside
the planner's existing 0.20 m / 5 deg tolerances. It does not run collision-stop
supervision or reproduce sensor noise. It stops at each reference endpoint and
requires completion without replanning.

The Nov 8 controller correction uses a matched planned preview and a stagewise
prediction along a feasible nonlinear rollout. The adapter anchors steering
command-rate limits to the previous command, with measured steering supplied
separately. The provisional tuning changes were removed: reverse weights remain
`[73, 205, 200]`, the whole-segment direction lock remains enabled, and the
planner's section steering remains `stop`.

The nominal offline replay finished with 0.058 m / 0.11 deg goal error; reverse
motion began 0.10 s after the segment handoff. The normal one-second stopped
hold before that handoff is separate. Regression tests also exercise a cusp
with wheels initially turned in the opposite direction and a stopped rig at
62.8 deg articulation through the measured actuator model. These are simulation
checks, not hardware validation. Restart the app session to reload the code.

Additional logged-pose checks passed without replanning: the later cusp case
(`--start 2.86 -0.20 1.5 --goal 5.84 8.76 -88.1`) finished within 0.099 m /
2.59 deg; recovery from `--start 6.89 -2.34 -18.4 --hitch-deg 62.8` finished
within 0.145 m / 0.52 deg. A run with `--start 3.39 -0.15 -2.2
--goal 5.97 8.39 -86.4 --steer-delay-s 0.15` finished within 0.019 m / 0.05 deg.

After pulling the LQR additions on the ROS machine:

```bash
./scripts/install_deps.sh sim
./scripts/build.sh sim
./scripts/test_software.sh controller
./launch_terminals.sh sim trailer:=false controller:=truck_lqr planner:=straight_line_planner
./launch_terminals.sh sim trailer:=true controller:=truck_trailer_lqr planner:=straight_line_planner
```

Run each simulation separately, inspect the reference and feedback, and send
a goal. Verify forward and reverse tracking, end stops, direction changes and
feedback-loss stops before using the robot. `controller:=auto` still selects
MPC. LQR ROS launch, topic communication and physical operation remain target
machine checks; offline Python checks alone do not establish robot performance.

For the ROS package test runner after a full build:

```bash
source install/lyrical/local_setup.bash
colcon --log-base log/test_lyrical test --build-base build/lyrical --install-base install/lyrical
colcon test-result --test-result-base build/lyrical --verbose
```

The launcher opens one maximized Terminator window with labeled panes in a
2-column grid (3 columns for larger robot sessions). It uses a private JSON
layout; your saved Terminator configuration is unchanged. Ctrl+C in the
original calling terminal flushes the recorder before stopping publishers.
Layout parsing was checked against the installed Terminator, and shutdown was
checked with a mocked terminal backend. Desktop appearance still needs a live
check.

RViz starts with a map-fixed top-down camera. Use the panel's **Top**/**3D**
and **Follow vehicle** controls, or select **Move Camera**, put the pointer over
the map and use the mouse wheel to zoom. The map and vehicle
are opaque, and the grid is slightly below the path plane to avoid overlapping
transparent/depth layers. On Wayland with an X display available, RViz defaults
to Qt's `xcb` backend (XWayland); an explicit `QT_QPA_PLATFORM` is preserved.
RViz keeps the computer's own OpenGL driver by default (`rviz_rendering:=auto`).
On the lab T14s (Wayland), Mesa's software renderer made the whole 3D view
flicker constantly while the GPU path was smooth, so software rendering is only
an explicit fallback; `LIBGL_ALWAYS_SOFTWARE` from the environment is still
honored. Software rendering also sets `__GLX_VENDOR_LIBRARY_NAME=mesa`: GLVND
otherwise hands GLX to NVIDIA's driver, which ignores `LIBGL_ALWAYS_SOFTWARE`
(checked on the Jetson: the renderer stayed `NVIDIA Tegra Orin` until Mesa was
selected). Choose explicitly with `rviz_rendering:=hardware` or
`rviz_rendering:=software`.

RViz always runs at one Qt pixel per screen pixel (`QT_ENABLE_HIGHDPI_SCALING=0`,
`QT_SCALE_FACTOR=1`). Under Qt's high-DPI scaling its pose and goal tools work in
the wrong pixel units: with a 1.5x scale the arrow landed 1.5x too far from the
view's corner, so it drifted away from the cursor, and the view looked zoomed
out. The AgileX panel sizes its text in points, so it still follows the
desktop's font settings.


```bash
./launch_terminals.sh sim trailer:=false rviz_rendering:=software
./launch_terminals.sh sim trailer:=false rviz_rendering:=hardware
```

The vehicle model's joint states (steering, wheel spin, hitch) are published
once per odometry sample, with the odometry timestamp, so the model follows
the same cadence as TF.

The GUI (`./scripts/gui.sh`) was exercised on the Jetson (Humble, Qt 5) in a
virtual X display: trailer and truck-only simulation runs from Start through
Engage, goal and arrival, recording, the 3D camera, layer toggles, robot-mode
preflight without CAN, and RViz from `./launch_terminals.sh` without the session manager.
`tests/test_gui_session.py` covers the session manager's configuration rules,
feedback gating and watchdog without ROS hardware.

The app (`./launch.sh`) was exercised the same way with PyQt5 (system) and
PySide6 6.8 (in a virtual environment): idle map preview, Start, the pose tool,
Engage and a V5 run with steering wheels and trailer articulation in view.
`tests/test_app.py` runs without a display (Qt `offscreen`) and covers the
model outlines, lanelet and map-cloud layers, pixel-to-metre mapping, the goal
tool and the panel's offline and idle states.
