# Testing components independently

## PS4 gamepad check (no robot)

Connect a PS4 controller over USB (requires the ROS `joy` package, included in `./scripts/install_deps.sh sim`). In a terminal at the workspace root:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
export ROS_DOMAIN_ID=25
export ROS_LOG_DIR="$PWD/log/joy_check"
mkdir -p "$ROS_LOG_DIR"
ros2 run joy joy_enumerate_devices
ros2 run joy joy_node --ros-args -p device_id:=0 -p autorepeat_rate:=20.0 -p deadzone:=0.05
```

Adjust `device_id` if enumeration reports a different index. In a second terminal:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
export ROS_DOMAIN_ID=25
export ROS_LOG_DIR="$PWD/log/joy_check"
ros2 topic echo /joy sensor_msgs/msg/Joy --qos-reliability best_effort
```

Move one control at a time and verify its zero-based index and sign:

| Control | Expected behaviour |
|---|---|
| Left stick up/down | Speed axis (up positive, down negative) |
| Right stick left/right | Steering axis (left positive) |
| L1 | Manual deadman button |
| R1 | Autonomous-enable button (if enabled) |
| Options | Explicit engage button |
| Sticks released | Returns to `0` within deadzone |

Confirm that holding a stick steady continues publishing at 20 Hz (required by the vehicle's `0.5 s` joystick timeout), and verify what happens when unplugging the controller. Match the observed indices to the `joy_*` parameters in `src/vehicle/agilex_vehicle/config/hunter_can.param.yaml` (defaults: speed axis `1`, steering axis `3`, deadman `4`, auto-enable `5`, engage `7`).

*Note: For your first live manual-driving test, run without a planner or controller producing autonomous commands, since releasing the manual deadman can hand control back to a fresh autonomous command.*

## Hardware sensor diagnostics

Defaults target the Jetson (`can1`, `/dev/ttyUSB_IMU`). For sensors plugged directly into a laptop, see the [laptop overrides](../RUN_SEQUENCE.md#sensors-plugged-directly-into-a-laptop).

```bash
./scripts/build.sh sensors
./scripts/can_up.sh can0
./scripts/test_hardware.sh lidar
./scripts/test_hardware.sh imu imu_port:=/dev/ttyUSB0
./scripts/test_hardware.sh can
./scripts/test_hardware.sh all
```

Each check launches only its requested driver, waits for a ROS sample, writes logs under `log/runtime_...`, reports `PASS`/`FAIL`, and stops its processes.

* **CAN checks are receive-only:** no chassis-mode requests, brake release, or motion commands are sent. Do not run another command-producing CAN session alongside these checks.
* **LiDAR timeout:** defaults to `40 s` (`SENSOR_TIMEOUT=60` to extend). If it fails, check the log, Ethernet IP, and UDP ports in `rslidar_helios.yaml` (`2371`/`8311` for Hunter).
* Each check refuses to run if a driver with the same name is already active.

## Running a single component

```bash
./scripts/run_component.sh lidar
./scripts/run_component.sh imu imu_port:=/dev/ttyUSB0
./scripts/run_component.sh can receive_only:=true can_interface:=can0
./scripts/run_component.sh tf
./scripts/run_component.sh localization map:=lab_T_map_oct_21
./scripts/run_component.sh hitch
./scripts/run_component.sh planning sim:=true
./scripts/run_component.sh control sim:=true
./scripts/run_component.sh sim sim:=true
./scripts/run_component.sh visualization
```

All commands run in the foreground (`Ctrl+C` stops them) and do not automatically start upstream dependencies. For full planning/control tests, use `./launch_terminals.sh sim` (or `./launch_terminals.sh sim trailer:=false planner:=straight_line_planner` for truck-only).

## Software regression tests

Build the relevant profile first, then run:

```bash
./scripts/test_software.sh hardware
./scripts/test_software.sh localization
./scripts/test_software.sh planner
./scripts/test_software.sh controller
./scripts/test_software.sh sim
./scripts/test_software.sh all
```

`TEST_PYTHON` overrides the Python interpreter (defaults to `.venv-mapping` if present, otherwise system Python).

* **Hardware & workflow tests:** use a fake CAN bus and verify arbitration, command timeouts, launch selection, map compatibility, and clean recorder shutdown.
* **Localization tests:** run the localization node on an isolated ROS domain with synthetic 50 Hz feedback and 10 Hz scans to verify scan matching stays within the `0.5 s` freshness limit.
* **Controller tests:** live in `tests/control/` (`truck_mpc`, `truck_trailer_mpc`, `trailer_core`, `truck_lqr`, `truck_trailer_lqr`). Use `test_software.sh controller` rather than `colcon test`, since `colcon` only collects tests inside ROS packages.
* **Planner tests:** `test_software.sh planner` runs native CTest and isolated ROS contract checks for C++ V5. Independent map/replay audits live in `tests/test_cpp_v5_planner.py` (`CPP_V5_OFFLINE` selects the offline binary).

### Offline parking MPC replay

To replay the V5 planner, MPC, and simulated steering/speed actuators without ROS:

```bash
OPENBLAS_NUM_THREADS=1 .venv-mapping/bin/python scripts/check_parking_mpc.py
```

Useful flags: `--start`, `--goal`, `--hitch-deg`, `--steer-delay-s`, `--planner-params`, `--controller-config`, and `--native-reference /path/to/plan.reference.csv` (to test C++ V5 output). The check fails on stalls, jackknifing, excessive path deviation, timeouts, or final pose error beyond `0.20 m` / `5 deg`.

### Testing LQR controllers in sim

```bash
./launch_terminals.sh sim trailer:=false controller:=truck_lqr planner:=straight_line_planner
./launch_terminals.sh sim trailer:=true controller:=truck_trailer_lqr planner:=straight_line_planner
```

### Standard `colcon test`

```bash
source install/$ROS_DISTRO/local_setup.bash
colcon --log-base log/test_$ROS_DISTRO test --build-base build/$ROS_DISTRO --install-base install/$ROS_DISTRO
colcon test-result --test-result-base build/$ROS_DISTRO --verbose
```

## Terminator, RViz, and display notes

* **Terminator layout:** `launch_terminals.sh` opens a maximized window with labeled panes using a private layout (your personal Terminator config is untouched). `Ctrl+C` in the calling terminal flushes the recorder before stopping publishers.
* **RViz rendering:** Defaults to `rviz_rendering:=auto` (uses hardware OpenGL; on Wayland with XWayland available, defaults to Qt `xcb`). Force a backend with:
  ```bash
  ./launch_terminals.sh sim trailer:=false rviz_rendering:=software
  ./launch_terminals.sh sim trailer:=false rviz_rendering:=hardware
  ```
  Software rendering sets `__GLX_VENDOR_LIBRARY_NAME=mesa` alongside `LIBGL_ALWAYS_SOFTWARE` so NVIDIA GLVND drivers don't ignore the fallback.
* **High-DPI scaling:** RViz runs at `QT_ENABLE_HIGHDPI_SCALING=0` / `QT_SCALE_FACTOR=1` so the 2D pose and goal tools align accurately with the cursor; panel text still scales with desktop font settings.
* **GUI tests:** `tests/test_gui_session.py` tests session rules and watchdogs without ROS hardware, and `tests/test_app.py` runs headless (`QT_QPA_PLATFORM=offscreen`) to verify map layers, vehicle outlines, and UI states.