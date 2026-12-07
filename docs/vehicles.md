# Vehicle profiles

Every app vehicle is a JSON file under `config/vehicles/`. The catalogue contains
only saved files. An empty selection means no robot is selected; Start is
unavailable until a valid supported profile is chosen. Deleting all profiles
leaves an empty catalogue and a usable Vehicle Builder.

The supplied `agilex_hunter_2.json` and `diff_drive_robot.json` are ordinary
examples. Their names have no effect on capability resolution. Copy either,
rename it, or create a fresh profile without changing application code.

## Appearance

**Vehicle Builder → Appearance** selects visual assets independently of motion
settings. Choose primitive geometry or a saved appearance preset, change body
and wheel colours, or import COLLADA (`.dae`) body/wheel meshes. Imported meshes
are fitted to the current dimensions; they should use X forward, Y left, Z up,
with Z as a wheel mesh's axle. The tab previews the top and side views.

The Hunter example selects its original body/wheel meshes and silver/black
colours through its saved `appearance` data, and retains its configured hitch.
No vehicle name is checked to select those visuals. Body/wheel mesh calibration
and colours survive edits and Save/Save as new. Geometry changes scale the visual
assets while the planner/controller continue using the profile's dimensions.

Appearance presets are JSON files under `config/appearances/`. **Load…** reads
an appearance or another vehicle profile; **Export…** writes a reusable preset.
Each vehicle stores its own copy, so editing a preset does not change a running
or saved vehicle. Local mesh files remain referenced by file URI; package assets
use `package://` URIs. A fresh profile still has no connected hardware or sensors.

## Configure and select

```bash
./launch_vehicle_builder.sh
./launch.sh
```

Create a profile or open a saved one. Set kinematics, axle count, body/wheel
geometry, motion limits, base connection and sensor placement/connections.
**Save as new…** creates another independent profile. Select it in the app
while stopped. Start freezes its contents under `log/gui_*/vehicle_profile.json`;
later component launches and recordings use that snapshot until Stop.

Saving an edit during a session shows **Profile updated · Stop and Start to
apply** below the vehicle selector. The supervisor compares the saved profile
with the source loaded at Start; temporary session speed and steering-delay
adjustments do not trigger this notice. Formatting-only saves also leave it
clear. Missing or invalid saved files show a repair notice while the current
session continues using its frozen snapshot. Stop hides the notice, and a
successful new Start captures the saved profile again.

New profiles use editable estimated dimensions and have no connected hardware,
sensors, hitch or trailer. The app does not substitute a vehicle model or device path
when a profile is missing.

## Automatic motion parameters

For a two-axle Ackermann vehicle, edit the profile in Vehicle Builder and select
it before Start. No robot-specific planner/controller YAML is needed:

| Profile setting | Applied to |
|---|---|
| Wheelbase | Hybrid A* turning radius, MPC/LQR bicycle model, simulator and CAN odometry |
| Body dimensions, wheel dimensions/track, rear overhang, hitch | Planner footprint and localization/obstacle self filters |
| Steering angle and rate | Planner curvature/speed profile, controller limits and simulated steering |
| Forward and reverse speeds | Separate directional caps in planner, controllers, simulator and CAN commands |
| Acceleration | Planner acceleration/braking and controller acceleration constraints |
| Steering delay | Simulated actuator delay |
| Trailer wheelbase, body/wheel dimensions and hitch angle | Trailer simulator, V5/paired references, MPC/LQR, display and self filters |

The rectangular footprint encloses the body, straight wheels and optional hitch;
planner collision margin adds clearance. Vehicle parameters are applied after
package/map tuning, so a map cannot substitute another robot's wheelbase or limits.
The adapter lives in `vehicle_profiles.parameter_overrides`; each controller
computes its model from these values. Unsupported kinematics never falls back to
Ackermann parameters.

Model dynamics and LQR gains follow the configured geometry. Search resolution,
tracking tolerances, cost weights and actuator time constants remain tuning settings;
qualify them for substantially different robots.
Hardware still needs a compatible driver adapter. Save changes and Stop/Start to
apply them; an active session keeps its frozen profile.

## Drivers and capabilities

Kinematics and registered adapters determine available operations. A valid
profile, a supported runtime, installed software, accessible devices and live
feedback are checked separately.

| Configuration | Supported operation |
|---|---|
| Two-axle Ackermann | Simulation with Hybrid A* and truck MPC/LQR |
| Two-axle Ackermann + configured hitch/trailer | Trailer simulation with V5 and trailer MPC/LQR; straight-line simulation with either attachment setting |
| Ackermann + Hunter CAN adapter | Robot autonomy with configured LiDAR/IMU adapters; RC handles manual driving |
| Single-axle differential | Differential simulation with geometric/A* planning and continuous Pure Pursuit |
| Differential + ESP32 serial adapter | Robot manual/autonomous driving, sensor checks and run recording |
| Four-wheel steering, multi-axle Ackermann, differential trailers | Compatible runtime adapter still required |

## Trailers

In **Vehicle Builder → Trailer**, enable **Configure a trailer** and set its
coupling-to-axle distance, body overhangs, width, wheels and maximum hitch angle.
The builder fits a rear hitch when a trailer is added; its offset and height
remain editable under **Geometry**. The Trailer tab previews the complete rig.
Save and select the profile, then turn **Trailer** on in the Session card to
attach it. Turning it off keeps the configured coupling and runs the base alone.

The Hunter example includes the committed main branch's measured trailer:
2.82 m from coupling to axle, 0.46 m behind the axle, and a 21° steering limit.
Older profiles without a `trailer` object remain valid and run without a trailer;
add its dimensions before attaching one. New profiles have `trailer: null`.

Trailer autonomy uses V5 with trailer MPC or LQR. Simulation also offers the
straight-line smoke test and the empty planner slot, with or without a trailer.
The straight-line reference retains its configured forward/reverse direction
and is capped by the profile's directional speed limit. It publishes a fixed
line when engaged; it does not plan around obstacles or use the selected goal.
Trailer goals and the goal preview refer to the trailer rear axle.

On a Hunter CAN base, the existing hitch estimator supplies trailer feedback
alongside the configured LiDAR and IMU. Its geometry priors and the localization
and obstacle self filters use the same profile. This estimator requires a level,
forward-facing LiDAR. Calibrate it for the physical mounting before driving.
Sensor recording also starts the hitch estimator for calibration. The mapper's
conservative trailer exclusion radius follows the recorded trailer dimensions.
Other base/kinematics adapters still need
explicit trailer support.

The Hunter protocol is one explicit base adapter. Its CAN wheelbase/speed caps,
model, planner/controller geometry, sensor transforms and self filters come
from the saved profile. It has no alternate application startup path.

Helios, Airy and WT905 connections resolve through the same sensor registry for
all vehicle types. The Helios SDK adapter currently requires its configured
`lidar` frame and 6699/7788 ports. A sensor with **Not connected** is placement
only. Unknown connected protocols require a driver adapter.

For ESP32, **I/O** sets the USB device, baud rate, gamepad mapping, RPM limit,
physical/wire wheel swap and command/encoder signs. Manual driving requires
Base and Gamepad feedback. Autonomy additionally requires measured Pose and
configured LiDAR feedback. The serial bridge remains the only USB writer.
See [differential driving](differential.md) for the current estimates, wheel
odometry limitations and bumper controls.

## App workflow

**Simulation:** Start, place Initial pose, Engage, Set goal. Operation is implicit.
**Robot / Autonomous driving:** check the profile's devices, Start, wait for its
required feedback, place Initial pose, Engage, Set goal. ESP32 requires the ROS
enable bumper while driving. **Robot / Manual driving:** Start, release both
bumpers, then hold the manual enable bumper.

Disengage inhibits autonomous input and stops planning/control. Stop inhibits
motion before shutting down the session. Feedback/heartbeat loss stops commands.
A goal is not carried across a change to a different vehicle profile.

**Check sensors** uses the same profile and resolved runtime as normal operation,
with motion inhibited. **Rec** stores commands, state, feedback and profile/runtime
snapshots. Raw LiDAR is excluded from ordinary run recording. **Record rosbag**
includes the mapping sensors; **Make map** uses the saved profile's sensor
mounting and geometry. Both LiDAR and IMU adapters are required. Differential
mapping runs manual gamepad control and encoder velocity without a localizer;
autonomy uses the completed, reviewed map.

## Extend the app

Implement a protocol adapter under `src/vehicle/`, register its settings/node
specifications in `vehicle_runtime.py`, and declare its feedback and lifecycle
requirements. Reuse sensor adapters and kinematics independently. A new motion
model also needs compatible simulation, planning and control before autonomy is
advertised. Add checks covering profiles with arbitrary names and dimensions;
do not add manufacturer/name branches to the GUI or supervisor.

Direct launch requires `vehicle_profile:=/path/to/profile.json`. Connections are
read from that file; legacy CAN/IMU message fields do not override a profile.
The terminal launcher derives its panes and device checks from the same runtime.

The GUI panel assembles dedicated profile, session, mapping, vehicle feedback,
goal, view and calibration widgets. The ROS supervisor owns shared session
state and delegates command dispatch to `supervisor_commands.py`, readiness and
watchdogs to `supervisor_feedback.py`, and background work to `supervisor_jobs.py`.
`profile_changes.py` compares saved edits independently of runtime overrides.
