# Robot app

```bash
./launch.sh
./launch_vehicle_builder.sh
```

The app starts with **Select a vehicle…**. Its catalogue contains saved JSON
profiles only. Choose one, or open **Vehicle Builder…** to create/edit a profile.
The supplied Hunter and differential examples use the same selection/runtime
workflow; their names and filenames do not select special application logic.

## Configure a vehicle

New vehicle creates an unconnected editable profile. Set kinematics, axle count,
body/wheel geometry, limits, base adapter and sensor mounting/connections. Click
a dimension on the drawing to edit it directly; click a sensor to select its
inspector. Save updates the opened file; Save as new creates an independent
profile. A sensor with Not connected is placement only.

The **Appearance** tab chooses primitive geometry or a saved mesh preset, edits
body/wheel colours, imports COLLADA meshes and previews the resulting model.
Load/Export shares appearance JSON files between profiles. The supplied Hunter
profile uses its original meshes and keeps its hitch. Saving geometry or I/O
changes preserves that appearance. Appearance affects display only; runtime
adapters and collision geometry still come from the vehicle's motion settings.

Select the saved profile in the app while stopped. An active session uses a
frozen profile snapshot, so Stop and Start after editing settings. Switching to
a different vehicle clears the supervisor's saved goal. Changing between
profiles preserves the selected simulation/robot mode.

Saving edits during a run displays **Profile updated · Stop and Start to apply**
under the vehicle selector. The running session keeps its loaded geometry and
connections. Runtime speed/delay adjustments and formatting-only file saves do
not produce this notice. Missing or invalid saved profiles show a repair notice.

## Drive and observe

Choose Simulation, or choose Robot and an available operation. Simulation always
runs autonomy and hides hardware controls. For autonomy, select an
existing reviewed map, then **Start → Initial pose → Engage → Set goal**.
Engage requires the selected runtime's feedback. Disengage stops motion while
observation continues; Stop closes the session. Feedback loss stops commands.
A watchdog stop or Disengage retains the same vehicle's goal for replanning on
Engage. Clear map clears displayed overlays and the saved goal without resetting
localization.

**Max speed** in the Session card sets the autonomous speed limit in m/s for
both the differential robot and AgileX Hunter. Use the step buttons or type a
value and press Enter. It also works while running: motion pauses, the new
limit is applied to the controller and planner, and the saved goal is replanned
from the stopped pose. On the ESP32, release both bumpers and hold ROS enable
again after the change. The selection applies to this session; the saved vehicle
profile is unchanged. Decreases also cap reverse speed without raising its
separate profile limit. Simulator and Hunter CAN limits follow the selection.

ESP32 manual driving uses Robot / Manual driving: Start, release both bumpers,
then hold the manual enable bumper. ESP32 autonomy uses the ROS enable bumper
after Engage. See [differential driving](../../../docs/differential.md) for the
measured dimensions, wheel/encoder signs and sensor localization.

The reference path is green, planned footprints are blue and the command
preview is magenta. Paths, Prediction and Debug control these overlays.
On maps with physical planning occupancy, the Map layer shows live LiDAR
changes: green cells were observed clear, red cells contain new obstacles.
The saved map remains the localization reference. Updates require fresh,
accepted localization; hidden space stays blocked.
Differential Pure Pursuit looks through waypoints and turns while moving,
retaining collision stopping and final-heading alignment.

Check sensors resolves this profile's drivers and checks live feedback with
motion inhibited. Rec records the run with profile/runtime snapshots. Logs and
Terminals follow this session's component logs. Record rosbag and Make map use
the configured LiDAR/IMU and the recording's saved sensor calibration.
Differential map recording uses manual gamepad driving. Configure a trailer in
Vehicle Builder's **Trailer** tab, save the profile, then attach it using the
session's **Trailer** switch. Ackermann trailer sessions use V5 and trailer
MPC/LQR; simulation also offers the existing straight-line smoke test. Geometry
is shared with the simulator and goal preview. Unsupported combinations show a reason.

Generated maps show a cyan **Recording start** marker and initial-heading arrow
on the Map layer. It stays at the first recorded base pose independently of
live localization. Existing maps use their saved `trajectory.csv`; maps without
a recorded start pose have no start marker. Red filled map polygons are saved
obstacle/excluded regions, not the start location.

For live 2D SLAM on the ESP32 differential base, select **Robot → 2D mapping
(SLAM) → Start**. Drive with the manual enable bumper and revisit mapped areas
for loop closure. **Save SLAM map** saves a new named map before **Stop**.
See [setup and mapping details](../../../docs/differential.md#live-2d-mapping-with-slam-toolbox).

The GUI uses the shared session service/status API. It never writes directly
to a device. Vehicle connections, sensor transforms, geometry and motion limits
come from the selected saved profile; supported operations come from kinematics
and registered adapters. See [vehicle profiles](../../../docs/vehicles.md) and
[interfaces](../../../docs/interfaces.md) for extension contracts.

## Code layout

`panel.py` assembles widgets and distributes the latest session state. Each
section owns its controls and callbacks: `profile_bar.py`, `session_controls.py`,
`mapping_controls.py`, `vehicle_status.py`, `goal_controls.py`, `view_controls.py`
and `hitch_controls.py`. Common card layouts, switches and gauges live in
`widgets.py`; display constants live in `panel_state.py`.

`ros.py` owns ROS subscriptions and service clients. The GUI reads the
supervisor's `profile_changed` and `profile_change_message` status fields to
display pending profile edits.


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

The vehicle builder uses the same theme, bundled Jost fonts, icon and lowercase
modulo window identity. Saved vehicle materials and custom colors remain unchanged.
