# Building the workspace

For a one-time mapping setup, run `./scripts/setup.sh mapping`. This installs dependencies, builds the sensor/localization subset, and sets up the offline mapping backend. `./scripts/setup.sh sensors`, `./scripts/setup.sh sim`, and `./scripts/setup.sh all` cover the other workflows.

Once built, normal runs don't require repeated setup: `./scripts/map.sh record <name>` records and builds a map, and `./launch_terminals.sh sim` starts simulation.

## Selective builds

Scripts source ROS and the workspace overlay automatically. For direct `ros2` commands, source `/opt/ros/$ROS_DISTRO/setup.bash` and `install/$ROS_DISTRO/local_setup.bash` from the `agilex_stack/` root.

| What to build / test | Install dependencies | Build |
|---|---|---|
| CAN / IMU drivers | `./scripts/install_deps.sh sensors` | `./scripts/build.sh vehicle` |
| LiDAR only | `./scripts/install_deps.sh sensors` | `./scripts/build.sh lidar` |
| All sensors / recording | `./scripts/install_deps.sh sensors` | `./scripts/build.sh sensors` |
| Localization / map display | `./scripts/install_deps.sh localization` | `./scripts/build.sh localization` |
| Planner, controllers, sim, and GUI | `./scripts/install_deps.sh sim` | `./scripts/build.sh sim` |
| All four controllers and bringup | `./scripts/install_deps.sh sim` | `./scripts/build.sh controller` |
| Full robot stack | `./scripts/install_deps.sh all` | `./scripts/build.sh all` |
| Offline map creation | Sensor dependencies, then `./scripts/install_mapping_deps.sh` | No workspace build needed for existing bags |

Each build profile automatically pulls in its local package dependencies. The main launcher verifies that the required packages, executables, map files, and arguments exist before opening any terminals.

## Profile notes

* **`vehicle`** is the smallest build and omits the launch package. Run its drivers directly with `ros2 run`, or build `sensors` if you want `test_hardware.sh` or `launch_terminals.sh` to manage them:
  ```bash
  ./scripts/build.sh vehicle
  source install/$ROS_DISTRO/local_setup.bash
  ros2 run agilex_vehicle wt905_imu --ros-args -p port:=/dev/ttyUSB0
  ros2 run agilex_vehicle hunter_can --ros-args -p receive_only:=true
  ```
* **`controller` and `sim`** include `truck_mpc`, `truck_trailer_mpc`, `truck_lqr`, and `truck_trailer_lqr`. LQR gains are computed with SciPy in Python (no MATLAB required). Run `./scripts/test_software.sh controller` after rebuilding.
* **`sim`** also builds `cpp_v5_planner` (**Trailer parking (C++ V5)** in the GUI), which is the default trailer planner; Python V5 remains selectable. It uses the standard AgileX message types and runs natively without a Python planning process. Run `./scripts/test_software.sh planner` after building, or see [its package README](../src/planning/cpp_v5_planner/README.md).

## Build layout and options

Build artifacts are separated by ROS distribution (`build/$ROS_DISTRO`, `install/$ROS_DISTRO`, `log/build_$ROS_DISTRO`). All profiles use `--symlink-install`, and extra `colcon` flags can be passed after the profile name:

```bash
./scripts/build.sh sensors --parallel-workers 2
./scripts/build.sh all --event-handlers console_direct+
```

When switching Git branches, run `./scripts/build.sh all` before launching. The build
script records the branch and automatically clears generated build/install output
when it changes, including older output without a branch record. It also removes
broken generated symlinks on incremental builds. Logs, maps, recordings, and other
ROS distributions are preserved. Launch scripts reject output from another branch
or an unfinished build with a rebuild command. Stop running sessions before switching.

## System dependencies and permissions

* `install_deps.sh` uses `apt` (requires `sudo`) and adds your user to the `dialout` group for IMU serial access—log out and back in for group changes to apply.
* CAN bring-up is handled automatically by the launcher if the interface is down; `./scripts/can_up.sh can0` is available for manual checks.
* Offline mapping uses a workspace-local `.venv-mapping` environment with system ROS packages exposed. The first installation builds pinned KISS-ICP from its upstream Git tag (requiring Git, CMake, a C++ compiler, Python dev headers, and network access).

For hardware and runtime verification after building, see [testing.md](testing.md).
