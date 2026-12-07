# Testing components independently

## PS4 gamepad check (USB or Bluetooth)

Connect a PS4 controller over USB, or pair it over Bluetooth (hold **SHARE + PS** until the light bar flashes, then select **Wireless Controller** in Ubuntu **Settings → Bluetooth** before starting the app). Requires the ROS `joy` package (`./scripts/install_deps.sh sim`).

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
export ROS_DOMAIN_ID=25
export ROS_LOG_DIR="$PWD/log/joy_check"
mkdir -p "$ROS_LOG_DIR"
ros2 run joy joy_enumerate_devices
ros2 run joy joy_node --ros-args -p device_id:=0 -p autorepeat_rate:=20.0 -p deadzone:=0.05
```

For the differential robot, save the enumerated device ID under **Vehicle Builder → I/O → Gamepad device**, then Stop and Start the session. In a second terminal:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
export ROS_DOMAIN_ID=25
ros2 topic echo /joy sensor_msgs/msg/Joy --qos-reliability best_effort
```

Verify each control's zero-based index, sign, 20 Hz autorepeat while held, and disconnect behaviour (defaults in `hunter_can.param.yaml`: speed axis `1`, steering axis `3`, deadman `4`, auto-enable `5`, engage `7`). Always re-verify stick/button mapping when switching between USB and Bluetooth.

## Hardware sensor diagnostics & IMU baud probe

```bash
./scripts/build.sh sensors
./scripts/can_up.sh can0
./scripts/test_hardware.sh lidar
./scripts/test_hardware.sh imu imu_port:=/dev/ttyUSB0
./scripts/test_hardware.sh can
./scripts/test_hardware.sh all
```

* CAN checks are receive-only (no chassis-mode requests, brake release, or motion frames).
* LiDAR timeout defaults to `40 s` (`SENSOR_TIMEOUT=60` to extend); check UDP ports `6699`/`7788` if it fails.
* **WT905 baud probe:** If the IMU serial port opens but logs `no valid IMU packets`, stop the session and run the read-only probe to detect the baud rate:
  ```bash
  python3 scripts/probe_imu.py --port /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0
  ```
  Save the detected baud rate in Vehicle Builder (the driver requires `0x52` gyro and `0x53` angle packets).

## Running a single component

```bash
./scripts/run_component.sh lidar
./scripts/run_component.sh imu imu_port:=/dev/ttyUSB0
./scripts/run_component.sh can receive_only:=true
./scripts/run_component.sh tf
./scripts/run_component.sh localization map:=lab_T_map_oct_21
./scripts/run_component.sh hitch
./scripts/run_component.sh planning sim:=true
./scripts/run_component.sh control sim:=true
./scripts/run_component.sh sim sim:=true
./scripts/run_component.sh visualization
```

All commands run in the foreground (`Ctrl+C` stops them) and do not automatically start upstream dependencies.

## Software regression tests

Build the relevant profile first, then run:

```bash
./scripts/test_software.sh hardware
./scripts/test_software.sh localization
./scripts/test_software.sh planner
./scripts/test_software.sh controller
./scripts/test_software.sh differential
./scripts/test_software.sh sim
./scripts/test_software.sh all
```

* `TEST_PYTHON` overrides the Python interpreter (defaults to `.venv-mapping` if present).
* Controller tests live in `tests/control/` (`truck_mpc`, `truck_trailer_mpc`, `trailer_core`, `truck_lqr`, `truck_trailer_lqr`). Use `test_software.sh controller` rather than `colcon test`.
* Live speed-limit integration test (`tests/test_live_speed.py`) runs isolated simulated sessions for Hunter and the differential robot when `RUN_ROS_INTEGRATION=1` is set on a dedicated `ROS_DOMAIN_ID`.
* Standard `colcon test`:
  ```bash
  source install/$ROS_DISTRO/local_setup.bash
  colcon --log-base log/test_$ROS_DISTRO test --build-base build/$ROS_DISTRO --install-base install/$ROS_DISTRO
  colcon test-result --test-result-base build/$ROS_DISTRO --verbose
  ```

## Terminator, RViz, and display notes

* **Terminator:** `launch_terminals.sh` uses a private JSON layout (your personal Terminator config is untouched). `Ctrl+C` in the calling terminal flushes the recorder before stopping publishers.
* **RViz rendering:** Defaults to `rviz_rendering:=auto` (hardware OpenGL; Qt `xcb` under Wayland when XWayland is available). Force a backend with:
  ```bash
  ./launch_terminals.sh sim trailer:=false rviz_rendering:=software
  ./launch_terminals.sh sim trailer:=false rviz_rendering:=hardware
  ```
  Software rendering sets `__GLX_VENDOR_LIBRARY_NAME=mesa` alongside `LIBGL_ALWAYS_SOFTWARE` so NVIDIA GLVND drivers don't ignore the fallback.
* **High-DPI scaling:** RViz runs at `QT_ENABLE_HIGHDPI_SCALING=0` / `QT_SCALE_FACTOR=1` so the 2D pose and goal tools align accurately with the cursor.
* **GUI tests:** `tests/test_gui_session.py` tests session rules and watchdogs without ROS hardware, and `tests/test_app.py` runs headless (`QT_QPA_PLATFORM=offscreen`).