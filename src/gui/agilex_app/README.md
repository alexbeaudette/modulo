# modulo (`agilex_app`)

modulo: session controls beside a top-down map, built with Python and Qt.

```bash
./launch.sh
```

`launch.sh` runs the GUI session manager (`agilex_bringup/session_node.py`)
and this window. It manages commands, the feedback watchdog, recording and
logs; closing the window stops the session. `scripts/gui.sh` is a compatibility
shortcut to the same app. Run alone (`python3 -m agilex_app`), the window shows
the vehicle and dashboard of a session started elsewhere.

**Max speed** in **Session** accepts 0.05–0.50 m/s (default 0.30 m/s) before
Start and while observing or engaged. Press Enter or leave the field to apply.
While engaged, the manager pauses motion, waits for fresh stationary feedback,
updates the simulator or CAN limits and restarts planning/control at the new
limit, replaying the saved goal. The simulator retains its current pose and the
observation processes remain running. Lower configured reverse limits remain
in force. Failed updates leave motion stopped and show an error. The selection
is reused for subsequent runs until this session manager exits. Rebuild with
`./scripts/build.sh sim` and restart the app after pulling these changes.

Reference paths are violet, trailer paths lavender and predictions beige; the **Prediction** layer shows any controller's
predicted path. Maps with `recording_start` metadata or a `trajectory.csv`
show the recorded base pose as **Recording start**. Simulation hides hardware
LiDAR controls, the chassis-mode badge and the hardware stop note. Session
messages wrap fully and support selecting/copying their text.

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

**Lab pedestrians** connects to a read-only node 3 status server, including
without a robot session. For the selected deployment, the app runs on the
robot's **Jetson** and connects directly to the lab computer. Transfer the
updated source and build the app on the Jetson using its installed ROS 2
distribution. Enter the lab address, for example
`http://192.168.50.84:8765`, and click **Connect**. The saved address is reused
next time; connection is explicit. The card shows **Person detected**,
**No person detected**, or **Data unavailable**. Both observation receipt age
and source-header age must be under 0.5 seconds, including the HTTP request
duration. A live HTTP server cannot keep a silent sensor looking fresh.
Network errors, invalid data and disconnects show unavailable.

**Pedestrian protection** is optional in Robot and Simulation modes. With it
off, Engage remains available once the ordinary sensor feedback is ready;
pedestrian detections are display only. Stop the session to change this toggle.

The updated lab helper also sends pedestrian XY positions. After loading a
measured alignment with **Load map alignment…**, the **People** layer draws a
person silhouette and **Person** tag at each fresh map position. The card shows
source coordinates in metres for calibration; hovering over the map shows map
coordinates at the lower right. An alignment is specific to the selected map
and source frame. The app saves the file location separately for each map and
restores it when that map is selected again or the app restarts. Keep the file
at that location. A file for another map is rejected; generate an alignment
against the active map rather than editing its map name. Old Boolean-only
helpers still show status, without markers.
To calculate an alignment in the app, select the map and click **Generate map
alignment** in **Lab pedestrians**. It matches the bundled node 3 capture to
that map in the background and saves a new result folder. Use **Open alignment
results** to inspect `alignment_overlay.png`, then **Load generated alignment**
to apply it. The current alignment stays in place until you load the result.
If the node 3 sensor mounting or calibration changed, a fresh capture is needed.
After checking person markers against actual positions in the lab, stop the
session and click **Verify alignment…**. Confirming saves `physical_validation:
verified` and a dated operator confirmation with the map hash, preserving the
transform and cloud provenance. It does not measure a new error bound or enable
protection. Then use **Configure protection…** to save and enable protection.
See [person markers and calibration](../../../docs/sensor_node_integration.md#map-calibration-aligning-node-3-to-an-agilex-map)
for measuring correspondences and generating the alignment file.

For cloud alignment on the Jetson after a Git pull, the node 3 capture is
already included. Rebuild the app in its normal ROS 2 environment, then run
`./scripts/align_pedestrians.sh --map EXACT_SELECTED_MAP` from the workspace
root, using the Session card's map name. The command prints the new output
folder; load its candidate JSON into the running app. See
[the Jetson calculation workflow](../../../docs/sensor_node_integration.md#option-a-automatic-cloud-alignment-recommended).

This first integration is display-only. It does not update map occupancy,
publish vehicle commands, slow/stop the robot, or certify a clear crossing.
The lab-side helper reads node 3 directly using its already installed ROS 1
message definitions; AgileX adds no Autoware or ROS 1 dependencies. See
[lab setup and status protocol](../../../docs/sensor_node_integration.md#node-3-http-helper-agilex-connection)
for installation, optional crossing bounds and tests.

For a marked bay with **Face left** and **Face right**, choose the final
heading on the map. The arrow previews the heading. The app rotates the
trailer axle goal around the bay centre so the rig occupies the same space
in either orientation. V5 can use either gear on the final leg.

For these bays, set `facing_yaw_rad` on the named parking space and omit
`entry_yaw_rad` and `arrival_direction`. Keep the planner's arrival setting
at `any`. A bay with an explicit `entry_yaw_rad` still uses **Forward in**
and **Reverse in** to specify which end enters first.

**Map stop** and **LiDAR stop** currently work with the Python V5 and C++ V5
planners. With another planner, including Truck parking (Hybrid A*), the app
hides these switches and explains that those collision stops are not
implemented for the selection. These switches do not connect lab pedestrian
detections to vehicle control.

With **Robot** and **Trailer** selected, **Hitch calibration** adds:

- **Start calibration recording**: starts the sensors and filtered hitch estimator,
  records a bag, and opens a close top-down view of the detection region.
- **Show trailer detection points**: beige points are the actual LiDAR points
  selected by the estimator; the dashed violet box shows its current region,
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
Measured-angle calibration can also store paired `hitch_angle_correction_input_deg`
and `hitch_angle_correction_output_deg` arrays in that file. Inputs are angles
after applying sign and zero. Both arrays must increase and include `(0, 0)`.
The estimator interpolates linearly between references and continues the end
segment outside them; accuracy outside the measured range needs separate checking.
The same correction applies to the app's calibrated angle and trailer feedback,
including the corresponding rate. Zeroing and saving the detection region retain
the curve. Calibration changes on disk load when the estimator next starts.
The estimator fits front and side segments about the physical hitch, using the
configured LiDAR mounting and trailer dimensions. This avoids fitting a diagonal
across a short visible corner when articulation passes 45°. Sparse or poorly
supported geometry withholds feedback. Five consistent fits spanning at least
0.4 seconds can restore tracking after a gate lockout; a correction beyond 40°
requires support from the anchored face fit. Unsupported 90° axis switches,
missing detections and out-of-range angles still withhold feedback.
When a broad front face is visible, its robustly fitted direction refines the
hinged estimate so small surface-position errors do not bias the angle. Short
corners continue to use the anchored fit.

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
| `panel.py` | Assembles the panel and dispatches state refreshes |
| `session_controls.py` | Session setup, maximum speed, simulation delay and lifecycle controls |
| `mapping_controls.py`, `hitch_controls.py` | Sensor checks, recordings, map creation and hitch calibration |
| `pedestrian_controls.py` | Lab presence, map alignment and pedestrian protection |
| `vehicle_status.py`, `goal_controls.py`, `view_controls.py` | Telemetry, collision controls, pose/goal tools and map layers |
| `widgets.py`, `panel_state.py` | Shared widgets, layouts, state labels and feedback tones |
| `map_view.py` | Top-down map: lanelet areas and lines, map cloud raster, paths, markers, LiDAR, the vehicle model and goal preview, or the live LiDAR around the vehicle while recording; zoom, pan, pose and goal tools |
| `model.py` | agilex_description's URDF as filled outlines: boxes and cylinders from their dimensions, meshes from their convex hull, placed with TF |
| `ros.py` | One node in a background thread: subscriptions, TF, the session-command client, pose publishers |
| `human_presence.py` | Read-only node 3 HTTP status client; bounded requests in a background thread |
| `theme.py`, `qt.py` | The shared dark theme; PySide6 or PyQt5 |

The vehicle is drawn from `/robot_description` and TF, so its geometry,
steering and hitch match the stack model. Wheels are drawn
through the body so the steering stays visible from above.


modulo uses a dark theme only. `agilex_app/assets/modulo-tokens.json` is the
single palette source; `modulo.qss` uses semantic role placeholders resolved by
`theme.py`. The supplied SVGs, small-size icons, generated PNGs and licensed
Jost font faces are bundled as package data with their OFL license. The app loads Jost directly from `assets/fonts/`, without requiring a system
font installation. Master artwork, app icons and generated icon sizes live in
`assets/`; the original font archive and temporary task files are not needed
to build or run the app. Vehicle models and ghost goals
retain their original URDF material colors, including wheel shading. Planner
debug series use violet, lavender, beige and stone; collision/fault overlays
retain red.
Vehicle material colors are an intentional exception to the UI palette. Planner
marker colors use the app palette.

On startup, modulo registers `modulo.desktop` in the user’s applications folder
so GNOME can match the running window to the new logo. The launcher opens
`launch.sh`, preserving session controls. It also works from the applications
menu and can be pinned to the dock. To register it without starting the app,
run `python3 scripts/install_desktop.py` from the workspace. Restart an existing
modulo window after stopping its session to pick up the desktop identity.


Cards and outlined controls use 2 px borders. Session action buttons share the
same height. The map keeps a matching modulo logo card in the bottom-right
corner, with coordinates above it; map gestures pass through the logo card.
