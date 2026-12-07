# Build only what you need

For one-time mapping setup, run `./scripts/setup.sh mapping`. It installs dependencies,
builds the sensor/localization subset and installs the offline backend.
`./scripts/setup.sh sensors`, `./scripts/setup.sh sim` and `./scripts/setup.sh all` cover other uses.
Normal runs need no repeated setup: `./scripts/map.sh record <name>` records
and creates a map with an explicitly calibrated offline mapping setup. Terminal simulation requires
`./launch_terminals.sh sim vehicle_profile:=/path/to/vehicle.json`. The app's Make map
uses the sensor calibration saved with a profile-based recording.

The table below is for selective builds and troubleshooting. Scripts source
ROS and their overlay automatically. For direct `ros2` commands, source
`/opt/ros/lyrical/setup.bash` and `install/lyrical/local_setup.bash` (substitute
your installed distribution). Run commands from `agilex_stack/`.

| What to test | Install dependencies | Build |
|---|---|---|
| CAN / IMU drivers | `./scripts/install_deps.sh sensors` | `./scripts/build.sh vehicle` |
| LiDAR only | `./scripts/install_deps.sh sensors` | `./scripts/build.sh lidar` |
| All sensors / recording | `./scripts/install_deps.sh sensors` | `./scripts/build.sh sensors` |
| Localization / map display | `./scripts/install_deps.sh localization` | `./scripts/build.sh localization` |
| Planner and controllers in simulation, the GUI | `./scripts/install_deps.sh sim` | `./scripts/build.sh sim` |
| Differential manual driving, Airy, WT905 and app | `./scripts/install_deps.sh manual` | `./scripts/build.sh manual` |
| Differential autonomy + simulation, geometric/A* and Pure Pursuit | `./scripts/install_deps.sh differential` | `./scripts/build.sh differential` |
| All four controllers and bringup | `./scripts/install_deps.sh sim` | `./scripts/build.sh controller` |
| Full robot stack | `./scripts/install_deps.sh all` | `./scripts/build.sh all` |
| Offline map creation | sensor dependencies, then `./scripts/install_mapping_deps.sh` | No workspace build needed to process an existing bag |

The scripts select each package's local dependencies too. The launch package
declares its own ROS/message dependencies; the optional components are selected
by the profile. The main launcher checks the selected packages, executables,
map files, and arguments before opening any terminal.

The `controller` and `sim` profiles include `truck_mpc`, `truck_trailer_mpc`,
`truck_lqr` and `truck_trailer_lqr`. LQR gains are calculated with SciPy in
Python; MATLAB and the thesis folders are not needed on the ROS machine.
Optional controllers remain outside the sensor-only build dependency closure.
The simulation build also includes native Truck Hybrid A*, the paired-reference
V5/straight-line planners and the differential runtime, so either supplied
vehicle profile can simulate after this build.
Rebuild after pulling the new packages, then run
`./scripts/test_software.sh controller`. The LQR additions have not been built
or run under ROS on the Windows development machine.

`vehicle` is the smallest build. It doesn't include the ROS launch package:
run its drivers with `ros2 run` after sourcing the overlay, or use `sensors`
if you want `test_hardware.sh` / `launch_terminals.sh` to manage them.

```bash
./scripts/build.sh vehicle
source install/lyrical/local_setup.bash
ros2 run agilex_vehicle wt905_imu --ros-args -p port:=/dev/ttyUSB0
ros2 run agilex_vehicle hunter_can --ros-args -p receive_only:=true
```

Artifacts are per distribution: `build/lyrical`, `install/lyrical`,
`log/build_lyrical`. Scripts source `/opt/ros/$ROS_DISTRO/setup.bash` and
`install/$ROS_DISTRO/local_setup.bash`. For direct `ros2` commands, source
that overlay yourself. The copied top-level `install/setup.bash` refers to
the previous Humble machine and must not be sourced on this laptop.

All profiles use `--symlink-install`. Build options can follow the profile:

```bash
./scripts/build.sh sensors --parallel-workers 2
./scripts/build.sh all --event-handlers console_direct+
```

The dependency installer uses apt and needs sudo. It adds the current user
to `dialout` for the IMU; log out/in after that membership changes. CAN
configuration is handled by the launcher when the interface is down;
`./scripts/can_up.sh can0` remains available for manual checks. Offline mapping uses
a workspace-local `.venv-mapping` with the ROS system packages visible.
Its pinned KISS-ICP source build needs Git, a C++ compiler, CMake, Python
development headers, and network access on the first installation. The helper
includes the build-backend compatibility fix and uses the upstream source tag
because the PyPI 1.3.0 source archive omits its pybind sources.

All 12 packages, including RoboSense and generated interfaces, built successfully
with Lyrical on this laptop. Runtime behaviour on hardware still needs the separate checks
in [testing.md](testing.md).
