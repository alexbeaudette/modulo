# agilex_app

The AgileX app: the AgileX panel beside a top-down map, in Python without RViz.

```bash
./launch.sh
```

`launch.sh` runs the GUI session manager (`agilex_bringup/session_node.py --app`)
and this window, so the session behaves exactly as in `./scripts/gui.sh`: the
same commands, feedback watchdog, recording and logs, and closing the window
stops the session. Run alone (`python3 -m agilex_app`), the window shows the
vehicle and dashboard of a session started elsewhere.

**Clear map** in **Pose and goal** removes the displayed goal, paths and past
pose/debug markers, and cancels an unfinished pose drag. The map, live LiDAR
and current vehicle stay visible. Old periodically published overlays remain
hidden until a new goal arrives. This display action does not cancel an active
driving goal or reset localization; use the session controls to stop driving.
It also clears the session manager's saved goal. Feedback loss and Disengage
retain the goal; after feedback recovers, **Engage** resends it to the restarted
planner to plan from the current vehicle pose. Goals placed before Engage are
saved too. You do not need to place the goal again after a watchdog stop.

In Robot mode the app adds a **Sensors and mapping** card, used with no
session running. **Check sensors** runs the manager's sensor check
(`scripts/test_hardware.sh`). A leftover local LiDAR driver owned by the same
user in the same ROS domain is stopped and restarted for a fresh check.
**Record rosbag** records the sensors for a map
(`scripts/record_bag.sh`), with the view showing the live LiDAR around the
vehicle. **Make map** runs `scripts/map.sh create` on a recording.
**Terminals** opens `scripts/watch_logs.sh`: Terminator panes following each
part's log live.

With **Robot** and **Trailer** selected, **Hitch calibration** adds:

- **Start calibration recording**: starts the sensors and filtered hitch estimator,
  records a bag, and opens a close top-down view of the detection region.
- **Show trailer detection points**: green points are the actual LiDAR points
  selected by the estimator; the dashed green box shows its current region,
  including when too few points are found.
- Live raw/calibrated angles, selected point count and stationary variation.
- **Set straight / zero**: after physically aligning the truck and trailer,
  hold still for 3–5 seconds. Zero requires fresh stationary CAN feedback,
  at least 25 estimates spanning 3 seconds, and variation no greater than 2°.
  These checks establish repeatability, not accuracy against ground truth.
- Expand **Detection region and direction** to adjust the ROI in LiDAR-frame
  metres or reverse the output sign. **Apply and save region** saves the settings;
  set zero again afterwards. Calibration controls are disabled while engaged.

Settings are saved atomically in `config/hitch_calibration.yaml`, ignored by Git,
and loaded on subsequent launches. The runtime `calibration_file` parameter selects
the path. Default ROI bounds assume the configured LiDAR mounting and trailer
front overhang; check the selected points against the real trailer before zeroing.
The filtered estimator uses sensor-data QoS and the same sign convention as
the planner: hitch angle = truck heading minus trailer heading.
The estimator fits front and side segments about the physical hitch, using the
configured LiDAR mounting and trailer dimensions. This avoids fitting a diagonal
across a short visible corner when articulation passes 45°. Sparse or poorly
supported geometry withholds feedback. Five consistent fits spanning at least
0.4 seconds can restore tracking after a gate lockout; a correction beyond 40°
requires support from the anchored face fit. Unsupported 90° axis switches,
missing detections and out-of-range angles still withhold feedback.

Use **Stop** to flush the calibration recording and stop its sensors. Trailer
sensor recordings include `/vehicle/trailer_state`, `/hitch_angle_raw`,
`/hitch_angle_kalman`, `/hitch/calibration_status`, `/hitch/selected_points` and
`/hitch_visualization`. Truck-only recordings do not start an estimator.
Check independent measured angles on both sides before using trailer autonomy.

Newly generated maps retain vehicle-width reachable floor and include a
`display_mask.npz` file. The app crops the displayed wall cloud to that floor
plus nearby walls before rasterizing it. Localization receives the full map
cloud. Older maps keep their original display until regenerated under a new name.

| Module | Contents |
|---|---|
| `window.py` | Main window and entry point; the 30 Hz map and 10 Hz panel timers |
| `panel.py` | The AgileX panel, ported from `agilex_rviz` |
| `map_view.py` | Top-down map: lanelet areas and lines, map cloud raster, paths, markers, LiDAR, the vehicle model and goal preview, or the live LiDAR around the vehicle while recording; zoom, pan, pose and goal tools |
| `model.py` | agilex_description's URDF as filled outlines: boxes and cylinders from their dimensions, meshes from their convex hull, placed with TF |
| `ros.py` | One node in a background thread: subscriptions, TF, the session-command client, pose publishers |
| `theme.py`, `qt.py` | The shared dark theme; PySide6 or PyQt5 |

The vehicle is drawn from the same `/robot_description` and TF as RViz, so its
geometry, steering and hitch always match the model there. Wheels are drawn
through the body so the steering stays visible from above.

## Vehicle builder and profiles

Launch `./launch_vehicle_builder.sh` from the workspace, or choose **Vehicle
Builder…** in the main app's top-left vehicle selector. The standalone builder
uses the source tree and Qt; it needs no ROS session or colcon build.

1. Choose **New vehicle**, or use the built-in Hunter as a starting template.
2. Set the profile name and robot type: Ackermann, differential drive, or
   four-wheel steering. The motion-model selector shows the current adapter
   for that type.
3. Edit **Geometry** and **Limits**. The side and top views update immediately.
   You can also click any dimension label on the drawing and type a value
   directly: Enter applies it, Escape cancels it, and leaving the field applies
   it. All eight geometry dimensions share the same values as the inspector.
   **Rear hitch** toggles a coupling and exposes its rear-axle offset and height,
   also editable on the drawing. The Hunter template includes it by default
   (0.28 m behind the axle; the 0.408 m display height matches the existing
   trailer kingpin visual). New generic vehicles start without a hitch.
   Body length includes both overhangs; front overhang is length minus wheelbase
   minus rear overhang. Body height is measured above the wheel-centre height.
4. In **Sensors**, add Helios, Airy, camera, IMU, or a generic sensor. Select an
   entry to edit its frame name and position/orientation; remove it with **Remove**.
   Clicking a sensor in either drawing opens its entry in the Sensors tab.
   Positions use metres relative to `base_link`: the rear-axle centre on the
   ground, x forward, y left, z up. Rotations use degrees. The top-view arrow
   shows sensor yaw.
5. **Save** creates an independent profile when editing the built-in template,
   or updates an existing custom profile. **Save as new…** makes another copy.
   Profiles live in `config/vehicles/*.json` and appear in the main app's menu.
6. Stop the main app's session and select the profile. Custom Ackermann profiles
   use **Simulation**, no trailer, Hybrid A*, and truck MPC/LQR. Differential
   profiles select **Robot / Manual driving**; choose **ESP32 differential base**
   in I/O to run one. The supplied **Diff drive robot** profile already selects
   this adapter. See [modular vehicles](../../../docs/vehicles.md) for setup.

The built-in Hunter continues to use the original mesh, parameters and robot /
trailer drivers. Custom profiles use dimensioned box/cylinder URDFs shared by
the main app, RViz, and the goal preview. For custom Ackermann simulation,
geometry/limits override map-specific planner values and feed the simulator,
truck controller and wheel visualization. Sensor geometry and mounting transforms
are included in the URDF. Each run snapshots the profile in its log directory,
so saving edits cannot alter components started later in that same run.
Profile changes are accepted only while the session is stopped.

The builder shares the main app's dark controls, cards and status chips. Its
plan/elevation illustrations show a shaped chassis, equipment deck, wheel arches,
treaded tires and hubs; dimensions still describe the saved physical envelope.
Hitches persist in custom profiles and appear in runtime and goal URDFs. Custom
Ackermann collision envelopes conservatively include the rear coupling. The
built-in Hunter also displays its coupling with the trailer detached.

Current capabilities and limits:

- Differential ESP32 profiles support manual driving, sensor checks with motion
  inhibited, live wheel feedback, optional Airy/WT905 drivers, and run recording.
  Their view uses base_link, without fabricated pose, speed or steering. Manual
  readiness requires Base and Gamepad. Differential simulation, mapping and
  autonomous goals await their adapters/calibration.
- Four-wheel steering, custom trailers, other base protocols and camera drivers
  remain unavailable. Connected sensors need a registered adapter. Select
  **Not connected** for placement only. Custom profiles cannot invoke the
  Hunter-specific sensor-recording/mapping scripts.
- The current Ackermann simulator/controller use one speed cap: the smaller of
  forward and reverse limits. Acceleration configures planning/control; the
  simulator retains its existing first-order speed response. The yaw-rate field
  is reserved for the differential-drive adapter.
- Visual geometry is editable primitives. Importing arbitrary meshes and
  interactive sensor dragging are not implemented.

After pulling these changes into another workspace, rebuild the app, bringup,
message interfaces and RViz panel (for example `./scripts/build.sh sim`). The
session status and command interfaces now include `vehicle_profile`. A direct
ROS launch can use `vehicle_profile:=/absolute/path/to/profile.json sim:=true
trailer:=false`; the empty default selects the built-in Hunter.

### Axles, drive types and connections

The **Vehicle** tab now sets the robot type and axle count (up to six).
Differential drive supports a single axle or multiple driven axles (skid steer).
Ackermann and four-wheel steering require at least two axles. Axles are evenly
spaced across the wheelbase/axle span; adding axles expands the initial span and
body length when needed to leave room for the tires. Dimensions remain editable.
The single-axle drawing and Geometry tab omit wheelbase entirely. Differential
profiles show yaw-rate limits and hide steering angle/rate/delay. Switching drive
type starts an appropriate axle layout and turns off the previous hitch; it can
be enabled again in Geometry. Existing profiles retain their saved axle count,
or two axles if written before this feature.

The illustrations and generated URDF use the same axle positions and wheel
count. Differential profiles have a rounded rover body; steered axle pairs are
marked blue in plan view. Custom Ackermann runtime simulation remains limited to
two axles. Differential profiles support the ESP32 manual runtime; multi-axle
Ackermann and four-wheel-steering runtime remain unavailable.

Use **I/O** for the base connection, and the **Sensors** tab for each sensor's
connection. Available transports are SocketCAN, serial/USB serial, USB device,
UDP, TCP, an existing ROS topic, or not connected. Relevant fields appear for
that transport: device/interface/topic or host, network port, or serial baud rate.
Registered drivers expose typed settings, including ESP32 joystick mapping/RPM
limits and Airy's DIFOP port. Their package/executable metadata is automatic;
unregistered metadata does not enable a driver. For
example, a serial base can use `/dev/ttyACM0`, while a camera uses a USB device
such as `/dev/video2`. The main app hides its built-in Hunter CAN/IMU fields when
a custom profile is selected.

These settings are validated and persisted. Supported runtime adapters launch
the selected base/sensors; unsupported combinations report a reason before
launch. Sensor frames/mounts are shared by drivers and URDF. The app separates
runtime support, installed packages, device access and live readiness. Runs
snapshot both the profile and resolved runtime, including driver settings.
