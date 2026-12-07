# agilex_stack

An independent autonomous-driving stack for the AgileX Hunter 2.0 truck (with or
without its trailer) that lets you test a planner and a controller, on the
robot or in a simulator. One folder, one colcon workspace, one launch file.
It needs a ROS 2 install plus a few Python packages; its message interfaces
are defined locally and it needs no other driving framework or workspace.

## Quick start

```bash
./scripts/setup.sh      # first time only: dependencies, build and the offline mapper
./launch.sh             # the AgileX app
./launch_terminals.sh   # or the stack in Terminator panes, without the app
```

The app does everything from one window: it drives the simulator or the robot,
checks the sensors, records rosbags and makes maps ([The AgileX app](#the-agilex-app)).
Its **Terminals** button shows each part's live output in Terminator panes.
`./launch_terminals.sh` instead runs the stack from Terminator panes without a GUI
([Terminator launcher](#terminator-launcher)), and `./scripts/gui.sh` gives the
app's controls inside RViz ([The AgileX GUI](#the-agilex-gui)).
For the laptop-to-robot procedure, see [RUN_SEQUENCE.md](RUN_SEQUENCE.md).
Optional PS4/Xbox input checks and manual driving use
`./scripts/gamepad.sh check` and `./scripts/gamepad.sh drive`.

Target: **Ubuntu 26.04 + ROS 2 Lyrical** on a laptop connected to the robot.
The code also runs on Humble/Jazzy; it was developed and tested on the
robot's Jetson (Humble), and the Python parts were also tested under numpy 2.

The Hunter operating steering cap is **21 degrees** across robot controllers,
planners and the stack simulator. Stationary CAN tests on December 2 saturated
at +/-21.64 degrees with the existing calibration. The driver caps commands at
557 raw CAN units (about 20.97 degrees); feedback decoding is unchanged. Thesis
controllers retain their 20 degrees/s command rate. Restart the session after
updating so the new profiles are loaded.

LiDAR mounting yaw currently has a **-1.5-degree observation trial** in
`agilex.launch.py` and `scripts/mapping.yaml`. Fits to four labelled +/-30 and
+/-45 degree recordings imply -1.41 to -1.69 degrees. December 2 stationary
checks covered straight and approximately -43.6/+43.4 degree hitch poses;
visible-side/model angle differences were about 0.2/0.4 degrees in the angled
poses. A box beside the left side remained in all 100 validation scans with
128-139 filtered returns per scan. One pose still had isolated rear returns,
at most one per scan; these are not proof of clear space or an actual obstacle.
Moving tracking and collision-stop validation remain outstanding. Restart the
session to load changed profiles. Hitch-angle calibration is unchanged: it
operates on raw sensor-frame points and already has its own physical-angle
correction. Reset both LiDAR yaw values to zero to revert the trial.

```
                planner  (cpp_v5_planner | v5_planner | your plan() slot | straight_line_planner)
                   │  /planning/planner/trajectory + /planning/planner/trailer_path
                   ▼
   trailer:=true   truck_trailer_mpc | truck_trailer_lqr
   trailer:=false  truck_mpc | truck_lqr
                   │  /control/command/control_cmd
                   ▼
sim:=false  hunter_can ── SocketCAN ──► Hunter chassis        sim:=true   agilex_sim
            rslidar_sdk (Helios) ─┐                                       (truck + trailer
            wt905_imu ────────────┼─► localization                         kinematics, measured
            hunter_can status ────┘   (dead reckoning + scan matching)    actuator delays)
            lidar_hitch_angle ──► /vehicle/trailer_state
            lidar_obstacles ────► /perception/obstacle_points (planner's collision stop)
                   │  /localization/kinematic_state, TF map → base_link
                   └──────────────► planner, controllers
```

## Packages

| Path | Package | What it is |
|---|---|---|
| `src/planning/truck_trailer_hybrid_astar` | `planner`, `planner_core` | V5 truck-trailer planner: ROS adapters and the vendored planning algorithms together. |
| `src/planning/cpp_v5_planner` | `cpp_v5_planner` | Default native C++ V5 trailer planner, robot/map adapter and ROS node. |
| `src/planning/truck_hybrid_astar` | `truck_hybrid_astar` | Truck-only C++ Hybrid A* planner, native signed-speed trajectory and rear-axle goals. |
| `src/control/truck_trailer_mpc` | `truck_trailer_mpc` | Truck-trailer MPC (OSQP), with its math in the internal `core` subpackage. |
| `src/control/truck_mpc` | `truck_mpc` | Truck-only steering/acceleration MPC with a signed-velocity ROS adapter (`trailer:=false`), replacing the `truck_controller` placeholder. See its [integration notes](src/control/truck_mpc/README.md). |
| `src/control/truck_lqr` | `truck_lqr` | Self-contained Python truck-only LQR, signed speed and physical front steering; [integration notes](src/control/truck_lqr/README.md). |
| `src/control/truck_trailer_lqr` | `truck_trailer_lqr` | Self-contained Python truck-trailer LQR for the Hunter's rearward hitch; [integration notes](src/control/truck_trailer_lqr/README.md). |
| `src/control/thesis_controllers` | `thesis_controllers` | Standalone local LQR and MPC cores for `thesis_lqr`, `thesis_baseline_mpc`, `thesis_new_mpc`; [usage and parity](src/control/thesis_controllers/README.md). |
| `src/vehicle/agilex_vehicle` | `agilex_vehicle` | `hunter_can`: CAN vehicle interface. `wt905_imu`: IMU driver. |
| `src/localization/agilex_localization` | `agilex_localization` | `localization`: dead reckoning + lidar scan-to-map matching. `map_cloud_publisher`: map for RViz. |
| `src/sim/agilex_sim` | `agilex_sim` | Kinematic truck + trailer simulator with the measured steering delay. |
| `src/perception/lidar_hitch_angle` | `lidar_hitch_angle` | Hitch angle from the lidar → `/vehicle/trailer_state`. From `~/Alex`. |
| `src/perception/lidar_obstacles` | `lidar_obstacles` | Each lidar scan without floor, truck and trailer → `/perception/obstacle_points`, for the V5 planner's collision stop. |
| `src/drivers/rslidar_sdk`, `rslidar_msg` | | RoboSense driver (v1.5.16), configured for the Helios. |
| `src/msgs/agilex_msgs` | `agilex_msgs` | Local command, trajectory and vehicle-state interfaces; dependencies are standard ROS interfaces only. |
| `src/bringup/agilex_bringup` | `agilex_bringup` | `agilex.launch.py`, sensor transforms, lidar config, RViz config, the GUI session manager and the vehicle-model driver. |
| `src/gui/agilex_rviz` | `agilex_rviz` | The AgileX RViz panel: session controls, vehicle dashboard, goal tools, cameras and layers. |
| `src/gui/agilex_app` | `agilex_app` | The AgileX app: the same panel beside a top-down map, in Python without RViz. |
| `src/vehicle/agilex_description` | `agilex_description` | Hunter 2.0 and trailer model (URDF, meshes) shown in RViz. |
| `maps/` | | `lab_T_map_oct_21` (default: the lab T junction, recorded 2026-10-21). `scripts/map.sh` writes new maps to `maps/generated/`. |
| `docs/interfaces.md` | | Every topic, frame and convention. Read this before swapping in your own nodes. |

An opt-in pedestrian runtime now connects the lab HTTP positions to **Truck
Hybrid A* + Truck MPC**: checked slowdown, committed stop, retained mission,
bounded obstacle detours and automatic recovery after a fresh clear-route dwell.
Onboard obstacle-cloud points can enlarge person footprints. It requires a map-bound configuration and
verified alignment; ordinary launches retain their existing behaviour. See
[pedestrian runtime setup](docs/pedestrian_operation.md). Trailer/controller variants
are rejected when this option is selected. Linux/ROS and physical qualification
remain separate from the offline checks.

## Bring-up order

Validate each stage before relying on it in the next:

1. **Manual driving through `/joy`.** Check the gamepad on the laptop first,
   then verify low-speed forward/reverse, steering, deadman release, connection
   loss, e-stop and explicit re-engagement on the robot.
2. **Mapping.** Record while driving manually; generate and inspect the map.
3. **State estimation.** Check wheel speed, IMU signs, pose/TF and scan matching
   against that map, including trailer angle when attached.
4. **Motion controller.** Test known reference paths in simulation, then on the
   robot with validated state estimates.
5. **Planner.** Check planned paths and integrate them with the tested controller.

Without the robot, start with the [PS4 gamepad check](docs/testing.md#ps4-gamepad-without-the-robot).
Motion-controller simulation and recorded-data checks can also proceed before
live bring-up; they do not complete the hardware validation stages.

## Fused mapping in one workflow

One-time setup (dependencies, the small workspace build and offline mapper):

```bash
cd agilex_stack
./scripts/setup.sh mapping
```

Normal recording and map creation need **one command**:

```bash
./scripts/map.sh record my_lab_run
```

This opens one Terminator window with labeled panes for LiDAR, IMU,
receive-only CAN, TF, and recording. Drive with the RC transmitter. Press **Ctrl+C in the calling
terminal** when finished; it flushes the recording, stops the sensors, then
creates the map offline using **LiDAR + IMU yaw rate + encoder wheel speed**.
The launcher brings up a down CAN interface at 500 kbit/s (sudo may prompt).
The Jetson defaults are IMU port `/dev/ttyUSB_IMU` and CAN interface `can1`.
For sensors plugged directly into a laptop, use the
[laptop overrides](RUN_SEQUENCE.md#sensors-plugged-directly-into-a-laptop).
Add `--trailer` if one was attached; this applies a conservative rear filter.

To record only, use `./launch_terminals.sh mapping`. To map an existing bag:

```bash
./scripts/map.sh create ../agilex_old/allSensorLaunch/rosbags/lab_20261009_110656 my_lab_map
```

The top-down `preview.png` shows **green candidate drivable floor**, recorded
wall outlines, the fused path, the start, metre axes, and a distance scale.
`lanelet2_map.osm` contains the V5 parking-region boundary and excluded holes.
`pointcloud_map.pcd` supplies localization geometry. Outputs go under
`maps/generated/<name>/`; bags go under `rosbags/`. Names are never overwritten.
Unobserved floor is excluded rather than treated as free. Review inferred
boundaries before robot use; this initial fusion is planar and has no loop closure.

The replacement map from the first October 9 recording is at
`maps/generated/lab_20261009_110656_fused/preview.png`. The earlier LiDAR-only
map is superseded. Source bags remain untouched. Verify sensor mounting and
fusion uncertainties in `scripts/mapping.yaml` against your hardware.

Hardware checks are optional diagnostics, not steps to repeat on every run:
`./scripts/test_hardware.sh all` (or `lidar`, `imu`, `can`). The recording
workflow already waits for incoming samples from all three sensors.

See [mapping instructions](docs/mapping.md), [build profiles](docs/building.md),
and [independent tests](docs/testing.md) for details and individual commands.

## Build other parts

```bash
./scripts/install_deps.sh all
./scripts/build.sh sim       # planner + controllers + simulator + GUI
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
./launch_terminals.sh                   # default: sensors, CAN receive-only
./launch_terminals.sh mapping           # sensors + recorder
./launch_terminals.sh sim               # TF, simulator, planner, controller, visualization
./launch_terminals.sh robot             # full hardware driving stack
./launch_terminals.sh sim trailer:=false
./launch_terminals.sh robot joy:=true
./launch_terminals.sh mapping --dry-run # print each command, start nothing
```

The caller remains the supervisor: Ctrl+C there stops all managed processes.
Each pane shows its own output and stays open after an error for inspection.
Robot mode retains the existing CAN-control behaviour described below.

## The AgileX GUI

```bash
./scripts/gui.sh
```

One window for the simulator and the robot: RViz with the AgileX panel, the
Hunter model on the map and the planner and controller output.

![The AgileX GUI: V5 parks the trailer in simulation](docs/gui.png)

*V5 on the lab parking map. The truck-trailer follows the planned truck path
(blue) and trailer path (green: V5 forward segments) toward the translucent
goal preview; the MPC's predicted horizon is pink.*

1. **Session.** Choose **Simulation** or **Robot**, switch **Trailer** on or
   off, and pick the map, planner and controller. Only combinations that work
   together are offered:

   | Trailer | Controller | Default planner |
   |---|---|---|
   | on | Truck-trailer MPC | Trailer parking (C++ V5) |
   | off | Truck MPC | Truck parking (Hybrid A*) |

   Robot mode adds the CAN interface and IMU port.
2. **Start** brings up the simulator or the robot's sensors and localization,
   the map and the vehicle model. The robot's CAN stays receive-only. The chips
   under the buttons show the feedback that **Engage** waits for.
3. Set the initial pose with **Set pose** (drag on the map) if needed. On the
   robot, wait for localization to settle.
4. **Engage** starts the planner and controller. Then **Set goal**, or type a
   pose under **Exact**. Trailer goals are the trailer's rear axle; truck-only
   goals are the truck's rear axle. A translucent copy of the vehicle marks it.
   The message under the buttons confirms the goal and then follows the
   planner: planning, each segment, goal reached or why it stopped. A goal set
   before **Engage** is not planned, and the message says so.
5. **Disengage** stops the planner and controller and keeps observing; on the
   robot, CAN returns to receive-only. **Stop** ends the session.

The **Vehicle** card shows speed, direction, the chassis control mode,
steering (the white tick is the command), the hitch angle (amber from 50°,
red at V5's 68.75° limit; 80° is a jackknife), the planner's status and the
controller's command. **View** switches between the **Top** and **3D**
cameras, follows the vehicle, and toggles layers. The view follows the vehicle
by default and frames it (about 14 m across, on any screen) when a session
starts or **Top** is pressed; zoom with the mouse wheel. The full RViz display
list is under **Panels → Displays**.

**Rec** records the run to `rosbags/run_<time>_<mode>_<planner>/` (MCAP, every
planning, control and vehicle topic, but not raw LiDAR). **Logs** opens the
session's log folder, `log/gui_<id>/`, with one log per part (`sim.log`,
`planning.log`, ...).

In the app, **Rec** and **Record rosbag** ask for an optional recording name;
leave it blank for the automatic timestamp. **Make map** lets you edit the
new map's name, initially the selected recording's name. Recordings are saved
under `rosbags/<name>/` and maps under `maps/generated/<name>/`. Use letters,
digits, underscores or hyphens; existing names are rejected.

Motion stops on its own when required feedback goes stale or a session
process exits. These stops are software controls; the robot's physical
e-stop stays independent. Closing RViz or pressing Ctrl+C in the terminal
stops the session. Change the setup only while stopped.

Do not run `./launch_terminals.sh` alongside a GUI session. Robot mode
brings CAN up if it is down (asking for your password in a dialog) and expects
the IMU port to be accessible. RViz started by `./launch_terminals.sh`
shows the same model and dashboard but no session controls.
RViz uses the computer's own graphics driver. If a machine's GPU misbehaves,
`./scripts/gui.sh rviz_rendering:=software` falls back to Mesa's software
renderer, which is slower and flickers under Wayland. Physical experiment
operation still needs validation at the lab.

## The AgileX app

```bash
./launch.sh
```

The same panel and session as the [GUI](#the-agilex-gui), beside a fast
top-down map instead of RViz: the lanelet map and map cloud, the Hunter and
trailer drawn from the same model (wheels steer, the trailer swings on the
hitch), the planned paths, the MPC prediction, a translucent goal preview,
planner debug markers and, on the robot, the LiDAR. It works for the simulator
and the robot, and the session behaves exactly as in the GUI: Start, Engage,
Disengage and Stop, the feedback watchdog, recording and logs.

Set **Max speed** in the Session card before Start or while observing/engaged.
Press Enter or leave the field to apply a limit from **0.05 to 0.50 m/s**
(default **0.30 m/s**). An engaged session pauses, waits for stationary feedback,
updates the planner/controller and vehicle limits, then replans the saved goal
from the current pose. The simulator keeps its pose and the sensors keep running.
Lower configured reverse limits still apply. A failed update leaves motion
stopped; its message explains the failure. The selection lasts until the app
session manager exits. Rebuild after updating (`./scripts/build.sh sim`) and
restart the app to load the new session messages.

The map uses green reference paths and a **Prediction** layer for controller
previews. A **Recording start** marker appears when the map has a saved base
pose. Simulation hides the hardware-only LiDAR controls and chassis-mode badge;
session messages wrap and can be selected and copied.

With **Trailer parking (C++ V5)**, the Session card offers **Ignore current
obstacle** directly below the planner/stop message after a collision stop, or
after a mapped obstacle rejects the starting pose. Once stopped, inspect the area and click to resume
the retained path or retry the retained goal. The button captures only the
first affected body's local map cells or LiDAR points; the other source and
other locations keep their checks. A countdown shows the active exception;
**Restore checks** ends it immediately. It also ends after 30 seconds or 1 metre
of accumulated travel, on stale pose/hitch feedback, a new goal or planner
restart. The saved map and the Map/LiDAR stop switches are unchanged.

The exception is spatial, not object tracking: LiDAR points within 10 cm of
captured points are ignored, including anything entering that same patch.
Map exceptions cover occupied cells intersecting the affected body's footprint
at the first predicted collision (up to 0.3 m ahead). Unknown/out-of-map space
is not cleared. One exception can be active at a time. This action is disabled
with other planners. With pedestrian supervision enabled, it requires fresh
clear permission; an active pedestrian stop or stale supervision still blocks
it. Person occupancy is added after the map exception, so even a person in
the ignored cells remains an obstacle during planning and validation. Physical e-stop,
feedback watchdogs and chassis controls remain independent. The override has
automated synthetic-feedback tests; it still needs a controlled hardware test.

- **Map.** Mouse wheel zooms, dragging pans. **Set pose** and **Set goal** work
  like RViz's tools: press at the position, drag towards the heading, release.
  Esc or a right click cancels.
- **View.** While idle the whole map is shown; a session starts with the view
  following the vehicle, about 14 m across. **Fit map** and **Center** switch
  between the two, and the layer chips hide or show each layer.
- **Sensors and mapping** (Robot only), with no session running:
  1. **Check sensors** runs the hardware check (`./scripts/test_hardware.sh all`).
     Each chip turns green once its sensor sends data, red if it stays silent,
     and **Logs** opens the drivers' output.
  2. **Record rosbag** starts the LiDAR, IMU and CAN (receive-only) and records
     them, as `./launch_terminals.sh mapping` does. Recording starts
     once all three send data. The view then shows the live LiDAR around the
     vehicle, since there is no map yet. Drive with the RC remote, then press **Stop** to save the
     bag to `rosbags/mapping_<time>/`.
  3. **Make map** makes `maps/generated/<recording>/` from the recording chosen
     beside it, as `./scripts/map.sh create` does (with `--trailer` when
     **Trailer** is on). It takes a few minutes, then selects the new map under
     **Map** and draws it. Recordings made in a terminal are listed too.

  During a robot session the chips show the sensors live.

With **Robot + Trailer**, **Hitch calibration** sits directly below Session
while idle, observing or recording. **Start calibration recording** starts the
sensors in receive-only mode and records them. Align the truck and trailer,
hold still, and press **Set 0° (straight)** when the readout says it is ready.
The button remains visible while collecting samples, with the blocking reason
beside it. Rejected or unstable estimates need their detection points/region
checked; they cannot be zeroed. Recording or stopping a bag alone does not save
a calibration. Zeroing needs the live sensors, including stationary CAN feedback.

**Terminals** opens a Terminator window with a pane per part (simulator or
sensors, localization, planner, controller, recorder), each following its
output live. Panes for the planner and controller wait until **Engage**. The
panes only watch: closing them stops nothing, and the app stays in charge.

If CAN is down, **Start**, **Check sensors** and **Record rosbag** bring it up at
500 kbit/s and ask for your password in a dialog.

It needs Qt for Python (PySide6, or PyQt5 on Ubuntu 22.04), which
`./scripts/install_deps.sh sim` installs. Closing the window or Ctrl+C in the
terminal stops the session. Logs are in `log/gui_app.log` and `log/gui_<id>/`.

## Run in the simulator

```bash
ros2 launch agilex_bringup agilex.launch.py sim:=true
```

RViz opens with the map and the AgileX panel, as in the [GUI](#the-agilex-gui);
the simulated robot starts at the map origin.

The simulator already models 0.09 s of steering dead time, followed by a
0.11 s first-order lag and a steering rate limit. In the app, select
**Simulation** and edit **Steering delay** in the Session card. Press Enter or
leave the field to apply it; it works before Start and while running. The
selected value is reused for the next simulation in that app session.
Override the dead time at
launch, or change it while running (including sessions started in the app):

```bash
ros2 launch agilex_bringup agilex.launch.py sim:=true steer_delay_s:=0.2
ros2 param set /agilex_sim steer_delay_s 0.2
```

Use `0.0` to disable the dead time; the steering lag and rate limit still apply.
Live changes affect pending and future steering commands. Set the value before
starting a maneuver for comparable runs. Persistent defaults are in
`src/sim/agilex_sim/config/sim.param.yaml`; live edits reset when the simulator
restarts. Simulated hitch feedback is immediate and does not model the robot's
LiDAR estimator/filter delay.

1. Optional: move it with **2D Pose Estimate**.
2. Give a goal with **2D Goal Pose**. For `v5_planner`, the goal is the
   *parked trailer's rear-axle pose*, not the truck's (see
   `src/planning/truck_trailer_hybrid_astar/planner/README.md`, "Goals").

Other combinations:

```bash
ros2 launch agilex_bringup agilex.launch.py sim:=true planner:=straight_line_planner   # drives 5 m straight at once
ros2 launch agilex_bringup agilex.launch.py sim:=true trailer:=false planner:=straight_line_planner
ros2 launch agilex_bringup agilex.launch.py sim:=true planner:=planner                 # your plan() slot
```

## Run on the robot

Hardware connected to the Jetson (the default). For sensors plugged directly
into a laptop, use the overrides in [the run sequence](RUN_SEQUENCE.md#sensors-plugged-directly-into-a-laptop).

| Device | Connection | Notes |
|---|---|---|
| PCAN-USB adapter → Hunter CAN | USB | Jetson interface `can1`. Bring it up with `./scripts/can_up.sh can1` (sudo, once per boot). |
| RoboSense Helios | Ethernet | Configure the Jetson's wired interface as `192.168.51.100/24` for the Hunter LiDAR at `192.168.51.50`. The driver listens on UDP `2371` (scan) and `8311` (configuration). Check with `ros2 topic hz /rslidar_points`. |
| WT905 IMU (CH340 USB-serial) | USB | Jetson port `/dev/ttyUSB_IMU`; pass `imu_port:=...` otherwise. It must already be in continuous-output mode at 115200 baud. |

```bash
./scripts/can_up.sh can1
ros2 launch agilex_bringup agilex.launch.py                 # trailer + C++ V5 planner + scan matching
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
- `3d` (a full 3D map, ground and ramps kept): full 6-DoF.

Replay test on the 2026-07-30 recording (266 s, 271 m, up to 1.5 m/s) against
the 3D map of that drive (no longer in the repo):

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
./scripts/run_component.sh localization map:=lab_T_map_oct_21 use_sim_time:=true
./scripts/run_component.sh visualization map:=lab_T_map_oct_21 use_sim_time:=true
ros2 bag play <bag> --clock 100 --remap /rslidar_points_front:=/rslidar_points /imu:=/sensing/imu/imu_data
```

Use **2D Pose Estimate** in RViz to initialize. Replay needs compatible
`/vehicle/status/velocity_status` messages as well as LiDAR/IMU. The October 9
bags contain raw CAN frames instead; use the offline mapper for those until a
raw-CAN-to-status replay adapter is supplied.

## Plugging in your code

- **Planner:** implement `plan()` in
  `src/planning/truck_trailer_hybrid_astar/planner/planner/planner_node.py` and launch with
  `planner:=planner`. The contract (exact pair, signed speed, latched QoS,
  ≤ 0.5 m/s) is in `src/planning/truck_trailer_hybrid_astar/planner/README.md`. For a separate node,
  subclass `PlannerNode` as `straight_line_planner.py` does, and add it to
  `PLANNERS` in `src/bringup/agilex_bringup/launch/agilex.launch.py`.
- **Truck-only MPC:** `truck_mpc` is the default when `trailer:=false`.
  Its ROS adapter is `src/control/truck_mpc/truck_mpc/node.py`; configuration
  is `config/truck_mpc.param.yaml`. It uses the MPC's next-step velocity
  setpoint and front steering angle; acceleration stays inside the optimizer.
- **Trailer controller:** the truck-trailer MPC. Tuning is in
  `src/control/truck_trailer_mpc/config/core/` and
  `config/truck_trailer_mpc.param.yaml`. Its debug recorder:
  `ros2 run truck_trailer_mpc truck_trailer_mpc_debug_plotter`.
- **LQR options:** select `truck_lqr` without the trailer, or
  `truck_trailer_lqr` with it. Each package includes its Python mathematics,
  ROS adapter and configuration; neither imports the thesis `LQR/` folder.

`controller:=auto` retains the MPC defaults for `trailer:=...`. Explicit
`controller:=truck_mpc`, `controller:=truck_trailer_mpc`,
`controller:=truck_lqr` and `controller:=truck_trailer_lqr` are accepted;
an incompatible trailer/controller combination is rejected before startup.
Only the selected controller launches. For example:

```bash
./launch_terminals.sh sim trailer:=false controller:=truck_mpc planner:=straight_line_planner
./launch_terminals.sh sim trailer:=false controller:=truck_lqr planner:=straight_line_planner
./launch_terminals.sh sim trailer:=true controller:=truck_trailer_lqr planner:=straight_line_planner
```

The trailer menu also offers `thesis_lqr`, `thesis_baseline_mpc` and
`thesis_new_mpc`. Their standalone Python implementations live under
`src/control/thesis_controllers/thesis_controllers/core/`, following the
existing MPC's local-core structure. They use the measured Hunter geometry
and explicit robot limits. The normal controller build includes them.
See [thesis controller usage](src/control/thesis_controllers/README.md).

The stagewise robot profile (`thesis_new_mpc`) retains its four-second preview
and now uses a Riccati terminal cost, batched assembly and a condensed active-set
QP solver. The local dependency setup installs quadprog. Configuration bags
record the effective constructor and solver version. Restart the session to
load the profile; its delayed-model tracking tests still require robot validation.
The robot profile also increases the planned-steering and steering-change
weights to reduce hunting observed in the follow-up recording; both costs
are recorded in the effective controller configuration.

The app and RViz controller menus expose the same compatible options. Start
with the simulation examples above after building; the LQR ROS runtime and
hardware operation must still be checked on the target ROS machine.

Controller folders contain the algorithm, ROS adapter, configuration, and package
metadata. Controller checks live centrally in `tests/control/`; standalone demos
and offline experiments are excluded. Run `./scripts/test_software.sh controller`
to check the controllers, or `./scripts/build.sh controller` to build them.
The scripts load ROS and the workspace environment automatically.

To integrate a standalone controller, put its algorithm under `src/control/`,
keep ROS message conversion in a thin adapter, and expose a ROS executable with
package metadata and configuration. Match [the shared interface](docs/interfaces.md).
The current launch supports the four original and three thesis selections above; a new controller
also needs a selection entry in `agilex_bringup/launch/agilex.launch.py`.
Planners follow the same core/adapter boundary, with their registration described
above. A folder alone is not discovered and launched automatically.

## Things to know

- **Shared vehicle geometry.** The CAN interface, simulator, planners and
  controllers use a 0.65 m truck wheelbase, 0.28 m rearward hitch offset,
  and 2.82 m trailer wheelbase. The RViz truck body matches the planner:
  0.74 m wide, with 0.30 m front and 0.15 m rear overhang (1.10 m total).
  Raw CAN steering uses its measured calibration, with the same wheelbase
  in the command interface and the kinematic models. See [geometry](docs/interfaces.md#geometry).
- **The MPC doesn't remove a starting offset with its current tuning.**
  `config/core/controller.yaml` sets `gamma_reference_mode:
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
- **Validation:** all 12 packages built under Lyrical on this laptop, including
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
| `~/Alex` (working tree, 2026-10-07) | planner, planner_core, truck-trailer MPC, lidar_hitch_angle, maps, the calibrated canbridge's constants and encoding |
| `~/agileX/agilex` | rslidar_sdk, rslidar_msg |
| Sensor-kit calibration | sensor mounting (sensors_calibration.yaml), measured actuator delays |
| `~/Ben/rl_sim_to_real` | the Hunter meshes in agilex_description (originally from a `hunter_description` package) |
| new | agilex_vehicle, agilex_localization, agilex_sim, truck_mpc, truck_lqr, truck_trailer_lqr, agilex_bringup, agilex_rviz, agilex_app, agilex_description |

Changes made to copied code are marked `agilex_stack:` in comments.

Created October 2026. Package-specific licenses and third-party notices remain applicable.

Built by [Alexandre Beaudette](https://github.com/alexbeaudette) · Licensed under [MIT](LICENSE)
