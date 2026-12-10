<p align="center">
  <img src="src/gui/agilex_app/agilex_app/assets/modulo-icon.svg" alt="modulo logo" width="112">
</p>

# modulo

A visual, profile-driven ROS 2 platform for simulating, driving, and running autonomy on wheeled robots.

I built this hoping to make getting into robotics and ROS 2 a lot less painful. Instead of fighting with launch files and hardcoded parameters every time you want to try a different robot, everything here is driven by a saved JSON profile. You can design a robot in the GUI, test it in simulation, and run it on real hardware using the exact same workflow.

I’ve tailored this around what feels cleanest and easiest for me, and I’m open-sourcing it so anyone can play with it, adapt it to their own robots, and hopefully help it grow.

![modulo driving app: trailer parking in simulation](docs/gui.png)

*Trailer parking in simulation in the standalone modulo app.*

The Hunter-specific thesis version is on [modulo-agileX](https://github.com/alexbeaudette/agileX/tree/modulo-agileX).

---

## Quick start

```bash
./scripts/setup.sh          # install dependencies and build (first time)
./launch.sh                 # open the driving app
./launch_vehicle_builder.sh # open the standalone robot profile editor
```

The app starts with no robot selected—just pick one of the two included examples or build your own:

* **AgileX Hunter 2.0** (two-axle Ackermann)
* **Diff drive robot** (ESP32 single-axle differential)

Both examples run through the exact same selection, validation, profile snapshot, and supervision workflow. Vehicle names and filenames never trigger special behaviour; everything is resolved from the robot's kinematics and registered driver adapters.

---

## How it's structured

The stack is split into four layers so you can swap robots, sensors, or planners without rewriting launch files:

1. **Robot profiles (`config/vehicles/`, `vehicle_profiles.py`)**\
   Every robot is a saved JSON profile storing its geometry, motion limits, base connection, and sensor mounts. `vehicle_profiles.py` handles profile storage, validation, parameter adapters, and auto-generated URDFs so the rest of the stack reads from one source of truth.

2. **Runtime & capability resolution (`vehicle_runtime.py`)**\
   Holds the registry of hardware and sensor drivers. Given a profile and a chosen operation (sim, manual, SLAM, autonomy), it builds the capability and feedback plan—determining which planners, controllers, and live sensor checks are required before motion is allowed.

3. **Session supervisor (`session.py`, `session_node.py`)**\
   Owns the lifecycle of a run. It runs preflight checks, freezes a snapshot of the active profile, manages ROS process ownership, handles rosbag recording, and enforces motion permissions and watchdogs.

4. **ROS 2 packages (`src/`)**\
   * `src/planning/` – Planning cores and ROS adapters, selected automatically by kinematics and capability.
   * `src/control/` – Controller cores and ROS adapters (differential commands use body twist and physical wheel RPM).
   * `src/vehicle/` – Base/sensor protocol adapters, differential state estimation, and vehicle descriptions.
   * `src/gui/` – Profile selection, Vehicle Builder, and live visualization, all sharing the supervisor's API.

---

## Configure a robot

1. Open **Vehicle Builder…** from the vehicle menu, or run `./launch_vehicle_builder.sh`.
2. Create a new profile from scratch, or copy and tweak an existing one.
3. Set body/wheel geometry, axle count, motion limits, base connection, and sensors.
4. Save, then select your profile in the driving app.

**Good to know:**

* **No hardware required:** New profiles start with no connected base or sensors. Even without a hardware driver, you can still run any profile with supported kinematics in simulation.
* **Safe by default:** Unsupported combinations show a reason before starting, and an empty selection never falls back to hardware.
* **Live edits:** Active sessions run on a frozen snapshot of your profile. If you edit a profile, just **Stop** and **Start** to load the changes.

---

## Run a session

Pick **Simulation**, or select **Robot** and choose an operation, then hit **Start**. The app checks the required packages/devices and waits for your profile's live feedback before allowing motion.

### Autonomy

Load a reviewed map, then follow: **Start → Initial pose → Engage → Set goal**.

* **Disengage** stops motion while keeping visualization and observation running.
* **Stop** closes the session cleanly.

### Manual & autonomous driving (ESP32 diff-drive)

* **Manual driving:** Select **Robot → Manual driving**, hit **Start**, release both bumpers, then hold the **manual enable bumper** to drive.
* **Autonomous driving:** Uses the **ROS enable bumper** after clicking **Engage**.
* See [docs/differential.md](docs/differential.md) for measured dimensions, wheel signs, and measured wheel odometry.

### Mapping (Offline & Live 2D SLAM)

* **Offline mapping (rosbag):** With LiDAR and IMU configured, use **Record rosbag → Stop → Make map** (using manual gamepad control for diff-drive). This builds a map using the recording's saved sensor calibration. Review the map before using it for autonomy.
* **Live 2D SLAM (ESP32 diff-drive):** Select **Robot → 2D mapping (SLAM) → Start**. Drive with the manual enable bumper, revisit areas for loop closure, and hit **Save SLAM map** before stopping.
  * Requires SLAM Toolbox: `sudo apt-get install ros-lyrical-slam-toolbox` (swap `lyrical` for your ROS distro).
  * See [2D mapping](docs/differential.md#live-2d-mapping-with-slam-toolbox) for details.

### Viewer & tools

* **Overlays:** Planned reference path is **green**, planned footprints are **blue**, and controller preview is **magenta**. Toggle them with the **Paths**, **Prediction**, and **Debug** layers.
* **Check sensors:** Resolves your profile's adapters and verifies live feedback with motion inhibited.
* **Rec:** Records ordinary runs (without raw LiDAR) and saves your profile and runtime snapshots alongside the rosbag.

---

## Current capabilities & sensors

| Kinematics / base | Simulation | Robot operation |
|---|---|---|
| **Two-axle Ackermann** | Hybrid A* with truck MPC or LQR | Hunter CAN adapter with configured LiDAR & IMU adapters |
| **Single-axle differential** | Geometric/A* planner and continuous Pure Pursuit | ESP32 serial adapter (manual, SLAM, or autonomous) |
| **Other base protocols** | Compatible simulation runs without a base adapter | Implement and register your own protocol adapter |
| **4WS / multi-axle Ackermann** | Profile and preview | Runtime adapter still required |
| **Ackermann trailer attachments** | V5 or straight-line simulation with trailer MPC/LQR | Hunter CAN with configured trailer, LiDAR/IMU, and calibrated hitch feedback |

**Sensors & state estimation:**

* **Built-in reusable adapters:** Airy, Helios, and WT905.
* **Placement only:** Setting a sensor to **Not connected** lets you visualize its mounting on the robot without needing a driver. Connected unsupported sensors require a registered adapter.
* **Differential fusion:** Sessions with sensors fuse measured wheel speed, IMU yaw rate, and LiDAR scan-to-map correction. Profiles without sensors retain wheel dead reckoning.

---

## Build, test & CLI launch

Targeted for **Ubuntu 26.04 / ROS 2 Lyrical**, with support for **Humble** and **Jazzy** (see individual package docs). Build artifacts live under `build/$ROS_DISTRO`, `install/$ROS_DISTRO`, and `log/`.

```bash
# Selective builds (selects software only, not a specific robot)
./scripts/build.sh differential  # ESP32, diff-drive planning/control/sim, and app
./scripts/build.sh sim           # simulation packages and app
./scripts/build.sh all           # all workspace packages

# Software & ROS integration tests
./scripts/test_software.sh differential
RUN_ROS_INTEGRATION=1 ROS_DOMAIN_ID=88 ./scripts/test_software.sh differential
```

### Launching from the terminal

Direct launches always require a saved vehicle profile:

```bash
source /opt/ros/lyrical/setup.bash
source install/lyrical/local_setup.bash

ros2 launch agilex_bringup agilex.launch.py sim:=true \
  vehicle_profile:="$PWD/config/vehicles/diff_drive_robot.json"

./launch_terminals.sh sim vehicle_profile:="$PWD/config/vehicles/agilex_hunter_2.json"
```

* Start a single resolved component with `component:=tf|sim|planning|control|visualization|...` (still requires a profile).
* Run `python3 -m agilex_app` in a sourced terminal to view a session started elsewhere.
* For real hardware, use the GUI app/session manager for supervised operation and permission heartbeats.

**More docs:** [Vehicles](docs/vehicles.md) · [Interfaces](docs/interfaces.md) · [Differential planning & control](docs/differential.md) · [Building](docs/building.md) · [Run sequence](RUN_SEQUENCE.md) · plus individual package READMEs.

---

## Contributing & feedback

If you try this out, build a profile for your own robot, or want to add a new base or sensor adapter, feel free to open an issue or PR. I'd love to hear what works well, what feels clunky, or what would make this easier to get started with!

Created October 2026. Package-specific licenses and third-party notices remain applicable.

Built by [Alexandre Beaudette](https://github.com/alexbeaudette) · Licensed under [MIT](LICENSE)
