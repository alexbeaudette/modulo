<p align="center">
  <img src="src/gui/agilex_app/agilex_app/assets/modulo-icon.svg" alt="modulo logo" width="112">
</p>

# modulo (Hunter 2.0 Thesis Branch)

An independent ROS 2 autonomous-driving stack for the **AgileX Hunter 2.0** truck (with or without its trailer), covering simulation, mapping, localization, sensor node integration, planning, and control in one self-contained workspace.

I built this branch specifically for my Master's thesis experiments on the Hunter 2.0. I wanted a clean, lightweight setup where I could build, test, and compare truck-trailer planners and controllers—both in simulation and on the real robot—from one folder, one `colcon` workspace, and one launch file, without wrestling with giant external frameworks.

I've tailored everything around what feels cleanest and easiest for my own research workflow, and I'm open-sourcing it so anyone working with a Hunter, truck-trailer autonomy, or ROS 2 can play with it, adapt it, and hopefully help it grow.

*(Looking for the general platform and vehicle builder? Use the [modulo branch](https://github.com/alexbeaudette/agileX/tree/modulo). This Hunter-specific version lives on [modulo-agileX](https://github.com/alexbeaudette/agileX/tree/modulo-agileX).)*

---

## Quick start

```bash
./scripts/setup.sh      # first time only: dependencies, build, and offline mapper
./launch.sh             # open modulo (recommended)
./launch_terminals.sh   # or run the stack in Terminator panes without the app
```

* **modulo (`./launch.sh`):** One window to run the simulator or robot, check sensors, record rosbags, and build maps. Click **Terminals** anytime to inspect live node output in Terminator panes.
* **Terminator launcher (`./launch_terminals.sh`):** Headless/pane-based launch without the app.
* **Gamepad:** `./scripts/gamepad.sh check` and `./scripts/gamepad.sh drive` for PS4/Xbox manual control.

Targeted for **Ubuntu 26.04 + ROS 2 Lyrical**, with support for **Humble** and **Jazzy** (developed and tested on the robot's Jetson). For the laptop-to-robot bring-up procedure, see [RUN_SEQUENCE.md](RUN_SEQUENCE.md).

---

## System architecture

```text
                planner  (cpp_v5_planner | v5_planner | your plan() slot | straight_line_planner)
                   │  /planning/planner/trajectory + /planning/planner/trailer_path
                   ▼
   trailer:=true   truck_trailer_mpc | truck_trailer_lqr | thesis_*
   trailer:=false  truck_mpc | truck_lqr
                   │  /control/command/control_cmd
                   ▼
sim:=false  hunter_can ── SocketCAN ──► Hunter chassis        sim:=true   agilex_sim
            rslidar_sdk (Helios) ─┐                                       (truck + trailer
            wt905_imu ────────────┼─► localization                         kinematics, measured
            hunter_can status ────┘   (dead reckoning + scan matching)     actuator delays)
            lidar_hitch_angle ──► /vehicle/trailer_state
            lidar_obstacles ────► /perception/obstacle_points (planner's collision stop)
                   │  /localization/kinematic_state, TF map → base_link
                   └──────────────► planner, controllers
```

---

## Packages

| Path | Package | What it does |
|---|---|---|
| `src/planning/cpp_v5_planner` | `cpp_v5_planner` | Default native C++ V5 trailer planner, map adapter, and ROS node. |
| `src/planning/truck_trailer_hybrid_astar` | `planner`, `planner_core` | Python V5 truck-trailer planner and vendored planning algorithms. |
| `src/planning/truck_hybrid_astar` | `truck_hybrid_astar` | Truck-only C++ Hybrid A* planner with signed-speed trajectories and rear-axle goals. |
| `src/control/truck_trailer_mpc` | `truck_trailer_mpc` | Truck-trailer MPC (OSQP) with its math in `core`. |
| `src/control/truck_mpc` | `truck_mpc` | Truck-only steering/acceleration MPC (`trailer:=false`). See [integration notes](src/control/truck_mpc/README.md). |
| `src/control/truck_lqr` | `truck_lqr` | Standalone Python truck-only LQR. See [integration notes](src/control/truck_lqr/README.md). |
| `src/control/truck_trailer_lqr` | `truck_trailer_lqr` | Standalone Python truck-trailer LQR for the Hunter's rearward hitch. See [integration notes](src/control/truck_trailer_lqr/README.md). |
| `src/control/thesis_controllers` | `thesis_controllers` | Thesis LQR and MPC cores (`thesis_lqr`, `thesis_baseline_mpc`, `thesis_new_mpc`). See [usage](src/control/thesis_controllers/README.md). |
| `src/vehicle/agilex_vehicle` | `agilex_vehicle` | `hunter_can` (SocketCAN interface) and `wt905_imu` (IMU driver). |
| `src/localization/agilex_localization` | `agilex_localization` | `localization` (dead reckoning + scan-to-map ICP) and `map_cloud_publisher`. |
| `src/sim/agilex_sim` | `agilex_sim` | Kinematic truck + trailer simulator with measured steering dead time and lag. |
| `src/perception/lidar_hitch_angle` | `lidar_hitch_angle` | Estimates trailer hitch angle from LiDAR → `/vehicle/trailer_state`. |
| `src/perception/lidar_obstacles` | `lidar_obstacles` | Publishes obstacle points (floor/truck/trailer removed) → `/perception/obstacle_points`. |
| `src/drivers/rslidar_sdk`, `rslidar_msg` | — | RoboSense driver (v1.5.16), configured for the Helios. |
| `src/msgs/agilex_msgs` | `agilex_msgs` | Local command, trajectory, and vehicle-state messages (standard ROS deps only). |
| `src/bringup/agilex_bringup` | `agilex_bringup` | `agilex.launch.py`, sensor transforms, configs, session manager, and safety/pedestrian modules. |
| `src/gui/agilex_app` | `agilex_app` | Standalone Python driving app with fast top-down map viewer. |
| `src/vehicle/agilex_description` | `agilex_description` | Hunter 2.0 and trailer URDF and meshes. |
| `maps/` | — | Default `lab_T_map_oct_21` map; generated maps go to `maps/generated/`. |
| `docs/interfaces.md` | — | Complete topic, frame, and convention contract. |

*Note: Optional live pedestrian supervision (slowdown, stop, detour, and automatic clear-route recovery) is also supported for protected planners and all seven controllers. See [docs/PEDESTRIAN_RUNTIME.md](docs/PEDESTRIAN_RUNTIME.md).*

---

## Bring-up order

Validate each stage before relying on it in the next:
1. **Manual driving (`/joy`):** Test the gamepad on a laptop first ([docs/testing.md](docs/testing.md#ps4-gamepad-check-no-robot)), then verify low-speed motion, deadman release, e-stop, and re-engagement on the robot.
2. **Mapping:** Drive manually to record a bag, generate the map, and review it.
3. **State estimation:** Verify wheel speed, IMU yaw sign, TF, scan matching, and hitch angle.
4. **Motion controller:** Test known reference paths in simulation, then on the robot.
5. **Planner:** Verify planned trajectories and integrate with the tested controller.

---

## The modulo app

```bash
./launch.sh         # fast top-down Python app
./scripts/gui.sh    # compatibility shortcut to ./launch.sh
```

![modulo driving app: trailer parking in simulation](docs/gui.png)

### Typical workflow
1. **Session:** Choose **Simulation** or **Robot**, toggle **Trailer**, and select a map, planner, and controller.
   * Trailer ON defaults to **Trailer parking (C++ V5)** + **Truck-trailer MPC**.
   * Trailer OFF defaults to **Truck parking (Hybrid A\*)** + **Truck MPC**.
2. **Start:** Launches the simulator or robot sensors/localization (CAN stays receive-only). Wait for the feedback chips to turn green.
3. **Initial pose:** Drag with **Set pose** if needed and wait for localization to settle.
4. **Engage & Set goal:** Click **Engage** to start planning and control, then drag **Set goal** (or type coordinates under **Exact**). Trailer goals specify the *trailer rear axle*; truck-only goals specify the *truck rear axle*.
5. **Disengage / Stop:** **Disengage** stops motion while keeping sensors/visualization live (CAN returns to receive-only). **Stop** closes the session.

### Handy features in the app
* **Live max speed:** Set **Max speed** (`0.05–0.50 m/s`, default `0.30 m/s`) before or during a run. Changing it while engaged pauses safely, updates limits, and replans to the saved goal.
* **Sensors & mapping (Robot mode):** Use **Check sensors**, **Record rosbag**, and **Make map** directly from the sidebar.
* **Hitch calibration (Robot + Trailer):** Use **Start calibration recording**, align the rig straight, hold still, and click **Set 0° (straight)**.
* **Ignore current obstacle (C++ V5):** After a local map or LiDAR collision stop, inspect the area and click to temporarily ignore the captured local patch (expires after `30 s`, `1 m` of travel, stale feedback, or clicking **Restore checks**). Never bypasses active pedestrian holds.
* **Rec & Logs:** **Rec** saves an MCAP rosbag (without raw LiDAR) under `rosbags/`; **Logs** opens `log/gui_<id>/`.

### How controllers handle overspeed

All seven controllers cap forward and reverse commands at **Max speed**.
While tracking, they lower the target by the measured excess and keep steering
through small speed fluctuations. With the default **0.30 m/s** setting,
feedback at **0.31 m/s** sets a target of at most **0.29 m/s**.

* An excess above 0.02 m/s for 0.20 seconds triggers a stop. Returning within
  0.02 m/s resets the timer.
* An excess above 0.04 m/s or 15% of the selected limit, whichever is smaller,
  triggers an immediate stop. So does exceeding the 0.50 m/s vehicle limit
  or overspeed with a zero or missing previous command.
* After an overspeed stop, controllers hold zero until measured speed falls to
  0.03 m/s or less by default. Pedestrian and endpoint stops still apply.

---

## Fused offline mapping

One-time setup:
```bash
./scripts/setup.sh mapping
```

Record and build a map in one command (uses **LiDAR + IMU yaw rate + wheel speed**):
```bash
./scripts/map.sh record my_lab_run
./scripts/map.sh record trailer_run --trailer   # applies conservative rear exclusion
```

Drive with the RC transmitter and press **Ctrl+C in the calling terminal** when done to flush the bag and generate the map under `maps/generated/<name>/`.

To build a map from an existing rosbag:
```bash
./scripts/map.sh create /path/to/rosbag my_lab_map
./scripts/map.sh preview generated/my_lab_map
```

See [docs/mapping.md](docs/mapping.md) for fusion details, sensor overrides, and output files.

---

## Running from the terminal

### Build profiles
```bash
./scripts/install_deps.sh all
./scripts/build.sh sim       # planner + controllers + simulator + GUI
./scripts/build.sh all       # everything, including perception and hardware
```
Profiles: `vehicle`, `lidar`, `sensors`, `localization`, `controller`, `sim`, `all`. Artifacts live in `build/$ROS_DISTRO` and `install/$ROS_DISTRO`.

### Terminator launcher
```bash
./launch_terminals.sh                   # sensors only (CAN receive-only)
./launch_terminals.sh mapping           # sensors + recorder
./launch_terminals.sh sim               # full simulation stack
./launch_terminals.sh robot             # full hardware driving stack
./launch_terminals.sh sim trailer:=false
./launch_terminals.sh robot joy:=true
```

### Direct ROS 2 launch (Simulation)
```bash
ros2 launch agilex_bringup agilex.launch.py sim:=true
ros2 launch agilex_bringup agilex.launch.py sim:=true steer_delay_s:=0.2
ros2 launch agilex_bringup agilex.launch.py sim:=true trailer:=false controller:=truck_lqr planner:=straight_line_planner
```
*(You can also adjust steering dead time live via `ros2 param set /agilex_sim steer_delay_s 0.2`, or in the app's Session card.)*

### Direct ROS 2 launch (Robot)

Hardware defaults target the Jetson (`can1`, `/dev/ttyUSB_IMU`). For laptop overrides, see [RUN_SEQUENCE.md](RUN_SEQUENCE.md#sensors-plugged-directly-into-a-laptop).

| Device | Connection | Notes |
|---|---|---|
| PCAN-USB → Hunter CAN | USB | Interface `can1` (`./scripts/can_up.sh can1`). |
| RoboSense Helios | Ethernet | Host `192.168.51.100/24`, LiDAR `192.168.51.50`, UDP `2371` / `8311`. |
| WT905 IMU | USB-serial | `/dev/ttyUSB_IMU` (115200 baud, continuous output). |

```bash
./scripts/can_up.sh can1
ros2 launch agilex_bringup agilex.launch.py
ros2 launch agilex_bringup agilex.launch.py localization:=dead_reckoning
ros2 launch agilex_bringup agilex.launch.py joy:=true
```

**CAN safety behaviour (`hunter_can`):**
* Commands older than `0.3 s` trigger an automatic stop.
* Speed is capped at `±0.5 m/s` and steering at `21°` (`557` raw CAN units).
* Holding the gamepad deadman (`LB`) overrides autonomous control.
* After an e-stop or RC takeover, CAN does **not** auto-reengage—release the e-stop and call `/vehicle/engage` (or press `START` on the gamepad).

---

## Plugging in your own planner or controller

* **Planners:** Implement `plan()` in `src/planning/truck_trailer_hybrid_astar/planner/planner/planner_node.py` and launch with `planner:=planner`, or subclass `PlannerNode` and register it in `PLANNERS` inside `agilex.launch.py`.
* **Controllers:** Put your algorithm under `src/control/` with a thin ROS adapter matching [docs/interfaces.md](docs/interfaces.md), and register it in `agilex.launch.py`. Available selections: `truck_mpc`, `truck_trailer_mpc`, `truck_lqr`, `truck_trailer_lqr`, `thesis_lqr`, `thesis_baseline_mpc`, `thesis_new_mpc` (`controller:=auto` picks MPC).

---

## Hardware & tuning notes

* **Shared geometry:** `0.65 m` truck wheelbase, `0.28 m` rearward hitch offset, `2.75 m` trailer wheelbase (`1.10 m × 0.74 m` truck body). See [docs/interfaces.md](docs/interfaces.md#conventions-and-hunter-geometry).
* **Steering cap:** Operating steering is capped at **21°** (`557` raw CAN units) across planners, controllers, and the simulator. Thesis controllers retain a `20°/s` command rate limit.
* **LiDAR yaw trial:** `agilex.launch.py` and `scripts/mapping.yaml` currently include a **-1.5°** LiDAR mounting yaw offset (reset both to `0` to revert). Hitch-angle calibration is unaffected as it operates in raw sensor frame.
* **Jackknife limit:** Driving forward with the trailer, a turn tighter than `R ≈ 2.74 m` (`> ~0.23 rad` steering) has no steady state; the simulator warns at `80°` hitch angle.
* **Localization:** `agilex_localization` fuses 50 Hz wheel/IMU dead reckoning with point-to-plane LiDAR ICP (`2d` wall-band mode for flat lab maps, `3d` for full maps).

---

## Tests

```bash
./scripts/test_software.sh hardware
./scripts/test_software.sh localization
./scripts/test_software.sh planner
./scripts/test_software.sh controller
./scripts/test_software.sh all
```

See [docs/testing.md](docs/testing.md) for hardware diagnostics, gamepad checks, and offline MPC replay.

---

## Contributing & feedback

If you try this out in simulation, run it on your own Hunter, or want to test a new planner or controller on top of it, feel free to open an issue or PR. Feedback on what works well or what could be cleaner is always welcome!

Built by [Alexandre Beaudette](https://github.com/alexbeaudette) · Licensed under [MIT](LICENSE)