# agilex_stack

An independent autonomous-driving stack for the AgileX Hunter 2.0 truck (with or
without its trailer) that lets you test a planner and a controller, on the
robot or in a simulator. One folder, one colcon workspace, one launch file.
It needs a ROS 2 install plus a few Python packages: no Autoware and no other
workspaces.

Target: **Ubuntu 26.04 + ROS 2 Lyrical** on a laptop connected to the robot.
The code also runs on Humble/Jazzy; it was developed and tested on the
robot's Jetson (Humble), and the Python parts were also tested under numpy 2.

```
                planner  (v5_planner | your plan() slot | straight_line_planner)
                   │  /planning/planner/trajectory + /planning/planner/trailer_path
                   ▼
   trailer:=true   four_state_mpc_controller      trailer:=false   truck_controller (your slot)
                   │  /control/command/control_cmd
                   ▼
sim:=false  hunter_can ── SocketCAN ──► Hunter chassis        sim:=true   agilex_sim
            rslidar_sdk (Helios) ─┐                                       (truck + trailer
            wt905_imu ────────────┼─► localization                         kinematics, measured
            hunter_can status ────┘   (dead reckoning + scan matching)    actuator delays)
            lidar_hitch_angle ──► /vehicle/trailer_state
                   │  /localization/kinematic_state, TF map → base_link
                   └──────────────► planner, controllers
```

## Packages

| Path | Package | What it is |
|---|---|---|
| `src/planning/planner` | `planner` | Your planner slot (`planner_node.PlannerNode.plan()`), the V5 yard planner (`v5_planner`) and a straight-line smoke test. From `~/Alex/src/planner`. |
| `src/planning/planner_core` | `planner_core` | V5 planner core, vendored unchanged (see its `VENDORED.md`). |
| `src/control/four_state_mpc_controller` | `four_state_mpc_controller` | The four-state truck-trailer MPC (OSQP). From `~/Alex`, renamed from `autoware_four_state_mpc_controller`. |
| `src/control/truck_controller` | `truck_controller` | **Empty slot** for your truck-only controller (`trailer:=false`). Publishes a safe stop until `compute()` is implemented. |
| `src/vehicle/agilex_vehicle` | `agilex_vehicle` | `hunter_can`: CAN vehicle interface. `wt905_imu`: IMU driver. |
| `src/localization/agilex_localization` | `agilex_localization` | `localization`: dead reckoning + lidar scan-to-map matching. `map_cloud_publisher`: map for RViz. |
| `src/sim/agilex_sim` | `agilex_sim` | Kinematic truck + trailer simulator with the measured steering delay. |
| `src/perception/lidar_hitch_angle` | `lidar_hitch_angle` | Hitch angle from the lidar → `/vehicle/trailer_state`. From `~/Alex`. |
| `src/drivers/rslidar_sdk`, `rslidar_msg` | | RoboSense driver (v1.5.16), configured for the Helios. |
| `src/msgs/*` | `autoware_{control,planning,vehicle}_msgs` | Only the Autoware message definitions this stack uses (plus `TrailerState`), so the planner and MPC run unchanged. |
| `src/bringup/agilex_bringup` | `agilex_bringup` | `agilex.launch.py`, sensor transforms, lidar config, RViz config, footprint visualization. |
| `maps/` | | `tractor_trailer_rl_lab_parking_map` (default, made for V5), `tractor_trailer_rl_lab_map`, `tractor_trailer_rl_3d_map`. |
| `docs/interfaces.md` | | Every topic, frame and convention. Read this before swapping in your own nodes. |

## Start here: sensors and offline mapping

Start with the hardware subset; no planner, MPC, or simulator build is needed.
The shell launcher opens **separate Terminator windows** for each component.
It follows the sensor checks and clean bag shutdown in the newer
`agilex_old/allSensorLaunch/launch_updated.sh`.

```bash
source /opt/ros/lyrical/setup.bash
cd agilex_stack
./scripts/install_deps.sh sensors
./scripts/build.sh sensors
./scripts/can_up.sh can0
./scripts/test_hardware.sh all   # or lidar, imu, can individually
./launch.sh mapping             # LiDAR + IMU + receive-only CAN + TF + recorder
```

Drive with the robot's RC transmitter to record. Press **Ctrl+C in the calling
terminal** to flush the bag and stop the session. Bags go under `rosbags/`;
logs go under `log/`. Sensor/recording profiles never transmit CAN commands.
The default IMU port is the stable USB ID used by the working old launcher;
use `imu_port:=/dev/ttyUSB0` or `IMU_PORT=...` if your adapter differs.

Existing recordings can go straight into the offline mapper:

```bash
./scripts/install_mapping_deps.sh   # once; isolated .venv-mapping, no system pip changes
./scripts/map.sh inspect ../agilex_old/allSensorLaunch/rosbags/lab_20261009_110656
./scripts/map.sh create ../agilex_old/allSensorLaunch/rosbags/lab_20261009_110656 my_lab_map
./scripts/build.sh localization
./scripts/map.sh preview generated/my_lab_map
```

`create` writes `pointcloud_map.pcd`, `preview.png`, `trajectory.csv` and
`map_metadata.yaml` under `maps/generated/<name>/`. It refuses to overwrite
an existing map. Add `--trailer` for conservative trailer exclusion if one
was attached; verify `scripts/mapping.yaml` against the recorded mounting.
KISS-ICP supplies LiDAR odometry; these are **draft point-cloud maps**, without
loop closure or IMU/wheel fusion. V5 additionally needs reviewed drivable-area
geometry (`lanelet2_map.osm`); the mapper does not infer it from empty space.

A draft created from the first October 9 recording is available locally at
`maps/generated/lab_20261009_110656/preview.png`. It used conservative trailer
exclusion because trailer presence was unconfirmed. Generated maps and bags
are ignored by Git; source recordings are left untouched.

See [mapping instructions](docs/mapping.md), [build profiles](docs/building.md),
and [independent tests](docs/testing.md) for the complete workflow.

## Build other parts

```bash
./scripts/install_deps.sh all
./scripts/build.sh sim       # planner + controllers + simulator + map display
./scripts/build.sh all       # every package, including perception and hardware
source install/lyrical/local_setup.bash
```

Profiles: `vehicle`, `lidar`, `sensors`, `localization`, `sim`, `all`.
Build/install folders are separated by `ROS_DISTRO`, for example
`build/lyrical` and `install/lyrical`. The original copied Humble artifacts
are not used. Scripts source the current ROS distribution and this workspace
for you. For direct `ros2` commands, source the matching `local_setup.bash`.
Use `--symlink-install` (already set by the build helper) for Python/YAML edits.

## Terminator launcher

```bash
./launch.sh                  # default: sensors, CAN receive-only
./launch.sh mapping          # sensors + recorder
./launch.sh sim              # TF, simulator, planner, controller, visualization
./launch.sh robot            # full hardware driving stack
./launch.sh sim trailer:=false planner:=straight_line_planner
./launch.sh robot joy:=true imu_port:=/dev/ttyUSB0
./launch.sh mapping --dry-run # print each command, start nothing
```

The caller remains the supervisor: Ctrl+C there stops all managed processes.
Each terminal shows its own output and stays open after an error for inspection.
Robot mode retains the existing CAN-control behaviour described below.

The future GUI will build on the existing `trailer:=...`, `/initialpose` and
`/planning/mission_planning/goal` interfaces. RViz currently supplies the start/goal arrows; on real
hardware the start arrow seeds scan matching, and the resulting vehicle pose
comes from localization. An Autoware-like GUI and a start-arrow display that
snaps to that measured pose are follow-up work.

## Run in the simulator

```bash
ros2 launch agilex_bringup agilex.launch.py sim:=true
```

RViz opens with the map. The simulated robot starts at the map origin.

![V5 planner and four-state MPC in the simulator](docs/sim_v5_rviz.png)

*V5 on the lab parking map, goal (3.5, 7.0) facing north. The truck (blue) and
trailer (orange) follow the planned truck path (green) toward the goal
footprint (yellow).*

1. Optional: move it with **2D Pose Estimate**.
2. Give a goal with **2D Goal Pose**. For `v5_planner`, the goal is the
   *parked trailer's rear-axle pose*, not the truck's (see
   `src/planning/planner/README.md`, "Goals").

Other combinations:

```bash
ros2 launch agilex_bringup agilex.launch.py sim:=true planner:=straight_line_planner   # drives 5 m straight at once
ros2 launch agilex_bringup agilex.launch.py sim:=true trailer:=false planner:=straight_line_planner
ros2 launch agilex_bringup agilex.launch.py sim:=true planner:=planner                 # your plan() slot
```

## Run on the robot

Hardware, all into the laptop:

| Device | Connection | Notes |
|---|---|---|
| PCAN-USB adapter → Hunter CAN | USB | Shows up as `can0`. Bring it up with `./scripts/can_up.sh can0` (sudo, once per boot). |
| RoboSense Helios | Ethernet | Give the laptop's wired interface a static IP on the lidar's subnet. The old setup used host `192.168.1.102` for the lidar at `192.168.1.200`; ports 6699/7788. Check with `ros2 topic hz /rslidar_points`. |
| WT905 IMU (CH340 USB-serial) | USB | Usually `/dev/ttyUSB0`; pass `imu_port:=...` otherwise. It must already be in continuous-output mode at 115200 baud. |

```bash
./scripts/can_up.sh can0
ros2 launch agilex_bringup agilex.launch.py                 # trailer + V5 planner + scan matching
ros2 launch agilex_bringup agilex.launch.py trailer:=false planner:=straight_line_planner
ros2 launch agilex_bringup agilex.launch.py localization:=dead_reckoning
ros2 launch agilex_bringup agilex.launch.py joy:=true       # gamepad: hold LB to drive manually
```

Then:

1. **Initial pose.** Use **2D Pose Estimate** in RViz (Fixed Frame must be
   `map`). Within about 1 m and 30° is enough: localization tries several
   headings around your click and refines the pose against the map. Nothing is
   published on `/localization/kinematic_state` until that alignment succeeds,
   so the planner and controller hold still. Check that the green matched scan
   sits on the map. `/localization/scan_matching/score` gives the inlier ratio
   and RMSE.
2. **Chassis mode.** `hunter_can` asks the chassis for CAN control and keeps
   asking until it gets it, so starting with an e-stop pressed is fine.
   **After an e-stop or an RC takeover it does not re-engage by itself**:
   release the e-stop, then run `ros2 service call /vehicle/engage std_srvs/srv/Trigger`
   or press START on the gamepad. Set `auto_reengage: true` in
   `src/vehicle/agilex_vehicle/config/hunter_can.param.yaml` if you want the old
   behaviour of driving off on release.
3. **Goal.** Use **2D Goal Pose**.

Safety behaviour of `hunter_can`, beyond the old canbridge:

- A command older than 0.3 s becomes a stop. Before, a crashed controller left
  the robot executing its last command.
- Speed is capped at 0.5 m/s (it was 0.6), equal to the MPC's own bound.
- Holding the gamepad deadman (LB) overrides the controller.
  `require_deadman_for_auto: true` makes autonomous driving need RB held.

### Localization

`agilex_localization` integrates wheel speed and IMU yaw rate at 50 Hz (dead
reckoning) and corrects it with point-to-plane ICP of each lidar scan against
`pointcloud_map.pcd`. It's numpy/scipy only. It removes the truck, and the
trailer from the hitch angle, from the scan before matching. The launch picks
settings from the map's `map_metadata.yaml`:

- `localization_mode: 2d` (lab maps, walls only): x/y/yaw matching on the
  0–2 m wall band.
- `3d` (the 3D map with ramps): full 6-DoF.

Replay test on the 2026-07-30 recording (266 s, 271 m, up to 1.5 m/s) against
the 3D map:

| Measure | Result |
|---|---|
| Scans accepted | all of them |
| Inlier ratio | mean 0.94 |
| RMSE | mean 3.1 cm |
| ICP time per scan, Jetson | ~125 ms |
| Dead reckoning alone | 4.7 m off by the end |

Not yet checked live:

- The lab maps on real scans.
- The WT905's axis orientation. Its yaw rate must be positive turning left;
  see `/sensing/imu/imu_data`.
- The trailer filter.

There's no motion compensation, so expect lower scores in fast turns.

### Replaying a recording

For map creation, use `scripts/map.sh`; it processes the recording directly.
For localization replay, start these components in separate shells (no live
sensor or CAN nodes):

```bash
./scripts/run_component.sh tf use_sim_time:=true
./scripts/run_component.sh localization map:=tractor_trailer_rl_3d_map use_sim_time:=true
./scripts/run_component.sh visualization map:=tractor_trailer_rl_3d_map use_sim_time:=true
ros2 bag play <bag> --clock 100 --remap /rslidar_points_front:=/rslidar_points /imu:=/sensing/imu/imu_data
```

Use **2D Pose Estimate** in RViz to initialize. Replay needs compatible
`/vehicle/status/velocity_status` messages as well as LiDAR/IMU. The October 9
bags contain raw CAN frames instead; use the offline mapper for those until a
raw-CAN-to-status replay adapter is supplied.

## Plugging in your code

- **Planner:** implement `plan()` in
  `src/planning/planner/planner/planner_node.py` and launch with
  `planner:=planner`. The contract (exact pair, signed speed, latched QoS,
  ≤ 0.5 m/s) is in `src/planning/planner/README.md`. For a separate node,
  subclass `PlannerNode` as `straight_line_planner.py` does, and add it to
  `PLANNERS` in `src/bringup/agilex_bringup/launch/agilex.launch.py`.
- **Truck-only controller:** implement `compute()` in
  `src/control/truck_controller/truck_controller/truck_controller_node.py`. It
  runs whenever `trailer:=false`.
- **Trailer controller:** the four-state MPC. Tuning is in
  `src/control/four_state_mpc_controller/Four_State_MPC/configs/` and
  `config/four_state_mpc.param.yaml`. Its debug recorder:
  `ros2 run four_state_mpc_controller four_state_mpc_debug_plotter`.

## Things to know

- **Two wheelbases.** The CAN steering calibration
  (`STEER_SCALE` 0.657) was measured assuming a 0.65 m wheelbase, so
  `hunter_can` and the simulator use 0.65 m. Together they reproduce the
  curvature the robot actually drives for a commanded tire angle. The MPC and
  planner models use 0.70 m (`Four_State_MPC/configs/vehicle.yaml`, planner
  `l1`), as chosen in `~/Alex`. If 0.70 m is the true wheelbase, `STEER_SCALE`
  should be about 0.702. As it stands, the robot turns about 8% tighter than
  the MPC predicts. Measure the wheelbase, then make all of them agree.
- **The MPC doesn't remove a starting offset with its current tuning.**
  `Four_State_MPC/configs/controller.yaml` sets `gamma_reference_mode:
  planned`. In the simulator, a start 0.25 m and 0.08 rad off a straight
  16 m line drove the trailer error from 0.12 m to 0.57 m, and it never came
  back. Starting on the line, forward and reverse both tracked with no lateral
  error and stopped within 0.02 m of the end. With `gamma_reference_mode:
  lookahead`, the same offset converged (worst 0.12 m, final 0.01 m), and a
  reverse offset case converged too (worst 0.08 m). The likely cause is the
  short horizon: 40 × 0.05 s is about 0.6 m of travel, against a 2.75 m
  trailer. Nothing was changed. That's a tuning decision for you.
- **Jackknife.** Driving forward with the trailer, a circle tighter than about
  R = 2.74 m (steady tire angle above ~0.23 rad) has no steady state. The
  simulator logs a warning when the hitch angle reaches 80°.
- **Hitch-angle estimator.** Its region of interest is in the lidar frame
  (0.30–0.95 m behind the lidar). It was tuned on the earlier lidar mounting;
  check `/vehicle/trailer_state` against a known angle before trusting the MPC.
  The sign flip lives in `config/lidar_hitch_angle.param.yaml`.
- **Validation:** all 14 packages built under Lyrical on this laptop, including
  the RoboSense driver and generated messages. Hardware/workflow and localization
  regression tests passed. Hardware has not been connected or driven with these changes.

## Tests

```bash
./scripts/test_software.sh hardware
./scripts/test_software.sh localization
./scripts/test_software.sh all  # after a full build and dependency install
```

## Where things came from

| From | What |
|---|---|
| `~/Alex` (working tree, 2026-10-07) | planner, planner_core, four-state MPC, lidar_hitch_angle, maps, the calibrated canbridge's constants and encoding, Autoware message definitions |
| `~/agileX/agilex` | rslidar_sdk, rslidar_msg |
| `~/Electrans_project` | sensor mounting (sensors_calibration.yaml), measured actuator delays |
| new | agilex_vehicle, agilex_localization, agilex_sim, truck_controller, agilex_bringup |

Changes made to copied code are marked `agilex_stack:` in comments.
