# Mapping: one recording command

For profile-based recording in the app, select the robot with its calibrated
LiDAR and IMU, then **Record rosbag → Stop → Make map**. On the differential
robot, recording starts manual gamepad driving and measured encoder velocity;
release both bumpers and hold the manual enable bumper to drive. No existing
map or initial pose is needed. Use this app workflow for differential recording
so the session manager supervises manual permission.

App recordings save `vehicle_profile.json`. The offline mapper automatically
uses that snapshot's LiDAR position/orientation, IMU orientation, body bounds
and width, overriding those fields in the mapper YAML. Other mapping tuning
still comes from the YAML. Bags without a snapshot retain the explicit YAML
calibration workflow below. Differential recordings also use measured wheel
yaw rate to prevent an in-place turn being learned as stationary gyro bias.

If a recording's sensor mounting or differential encoder calibration was wrong,
reprocess it under a new name with an explicit corrected profile:

```bash
./scripts/map.sh create rosbags/diff_drive_map_test diff_drive_map_test_recovered \
  --vehicle-profile config/vehicles/diff_drive_robot.json
```

This leaves the bag and its saved profile untouched. The map metadata includes
the applied profile and any encoder conversion. For differential VelocityReport
bags, the mapper reconstructs individual wheel velocities using the recorded
track/signs, then reapplies the corrected swap/signs/track before fusion.
Ordinary app **Make map** still uses the recording's original snapshot; new
recordings use the corrected current profile. Select the recovered map for
review after the command completes.

An Airy facing forward does not imply zero rotation of its native cloud frame.
If floor estimation fails, first check that transformed floor returns lie near
the ground. Forcing `ground_z_m` or widening filters cannot repair an incorrect
sensor rotation. The 2026-11-04 differential recovery corrected this rotation
and one encoder sign without reducing the existing filter/clearance settings.

Run this once to install dependencies and build the mapping subset:

```bash
./scripts/setup.sh mapping
```

For each new map:

```bash
./scripts/map.sh record my_lab_run
```

This opens one Terminator window with labeled panes for LiDAR, IMU,
receive-only CAN, TF and recording. Drive with the RC transmitter. Press **Ctrl+C in the original
terminal** to finish: the bag is flushed, the sensors stop, and offline map
creation starts automatically. The launcher brings up a down CAN interface
at 500 kbit/s; sudo may prompt. An inaccessible IMU fails with instructions.
The recorder waits for a sample from each of the three sensors.

In the app, recording with **Trailer** enabled also starts the filtered hitch
estimator and records its estimates, selected points and calibration diagnostics.
The **Hitch calibration** card can start this recording and save a straight-ahead
zero and detection region. This does not change offline mapping's conservative
`--trailer` exclusion: it still uses the fixed exclusion rather than articulated
trailer geometry.

```bash
IMU_PORT=/dev/ttyUSB0 ./scripts/map.sh record my_lab_run
./scripts/map.sh record trailer_run --trailer
```

The default IMU port is the stable USB ID from the working old launcher.
`CAN_INTERFACE`, `BAG_ROOT` and `ROS_DOMAIN_ID` can also be set in the
calling shell. Map names use letters, digits, underscores and hyphens. Existing
bags or maps are never overwritten. No rebuild is needed for another run.

`./launch_terminals.sh mapping` still records only, if you prefer to create the map
later. `./scripts/test_hardware.sh all` is an optional diagnostic, not a
mandatory step on every recording. Sensor and recording profiles transmit no
CAN commands, request no chassis control, and release no brakes. Stop any
independent driving session before recording.

The hardware test also brings up a down CAN interface at 500 kbit/s (sudo
may prompt), so manual `ip link set` commands are unnecessary. It leaves an
already-up interface alone and prints recent driver logs for failed sensors.
Before checking LiDAR it stops any local `rslidar_sdk_node` owned by the same
user in the same ROS domain, waits for it to exit, and launches a fresh driver.
This also applies to the app's **Check sensors** button. IMU/CAN drivers from
another session still need that session stopped first.

## Map an existing recording

```bash
./scripts/map.sh create ../agilex_old/allSensorLaunch/rosbags/lab_20261009_110656 lab_test
./scripts/map.sh preview generated/lab_test
```

`create` performs registration, sensor fusion, point-cloud rebuilding,
free-floor extraction and V5 export in one command. `preview` opens the
finished green map in the image viewer. Add `--rviz` to preview the
localization cloud in RViz instead:

```bash
./scripts/map.sh preview generated/lab_test --rviz
```

Map generation excludes returns within 1.5 m of the truck rear axle during
the first and last five seconds, so the operator using the onboard laptop
does not become a start/stop obstacle. Registration and fusion still use all
scans. Nearby walls can be retained from observations outside those windows.
Adjust `operator_exclusion_radius_m` and `operator_window_s` in the mapping
config for your setup; set either to zero to disable this filter.

Optional inspection and configuration commands:

```bash
./scripts/map.sh inspect <bag>
./scripts/map.sh create <bag> quick_test --max-scans 50
./scripts/map.sh create <bag> other_map --topic /rslidar_points_front --config /path/to/mapping.yaml
```

A ROS 2 bag directory or individual `.mcap` / `.db3` file is accepted.
New stack bags need the built AgileX velocity message; `scripts/setup.sh mapping`
builds it. The old recordings are handled without building the old CAN package.

## What is fused

LiDAR, IMU and wheel speed all contribute to the estimated map trajectory:

1. KISS-ICP estimates relative LiDAR motion from successive filtered scans.
2. Signed encoder speed and IMU gyro measurements are synchronized to each
   LiDAR interval using message header timestamps for modern VelocityReport
   bags, or bag receive timestamps for legacy raw CAN bags, selected by
   `timestamp_source: auto`. All three sensors use the same source. Header stamps must be within
   two seconds of the recorder clock; use `timestamp_source: receive` in a
   custom config for device-clock recordings. Header timing avoids treating
   recorder queue delays as sensor outages. The gyro vector is rotated
   into the truck frame, and wheel/gyro motion is integrated over the interval.
3. A robust weighted least-squares solve combines LiDAR translation/yaw,
   wheel displacement and integrated gyro yaw. Uncertainties and slip allowance
   control the contribution of each sensor; the resulting increments form the
   fused trajectory.
4. The original scans are transformed again using that fused trajectory,
   so the exported point cloud and free-space map use the fusion result.

This is **loosely coupled planar motion fusion**. The IMU supplies yaw rate;
this is not a full six-degree-of-freedom inertial SLAM implementation. For
flat V5 floor maps, `fusion.flat_ground: true` fixes z, roll and pitch, avoiding
accumulated LiDAR tilt/elevation drift. Use this profile for flat lab floors;
ramps need a different model. Missing, stale or non-finite wheel/gyro data
causes an error; the mapper never silently falls back to LiDAR-only.

A constant gyro bias is estimated only when the first second is stationary
according to wheel speed and gyro variation. Otherwise the configured bias
is used. The solver reports sensor counts, selected topics, wheel and fused
travel, gyro bias and LiDAR-versus-motion disagreement in the metadata.
Fusion can reduce drift when sensors are calibrated; its accuracy has not
been measured against ground truth. Loop closure and per-point deskew remain
future work; the old XYZI scans lack point acquisition times.

The backend uses [KISS-ICP v1.3.0](https://github.com/PRBonn/kiss-icp/tree/v1.3.0)
for LiDAR measurements and [SciPy least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
for the robust motion solve. It processes the bag directly, without replaying
commands to ROS or opening CAN hardware.

## Green floor, walls and distance scale

The preview follows the supplied V5 example: recorded walls in black, a
light green floor region with a green outline, the fused recorded path in
blue, a red start marker, axes in metres, and a labelled distance scale.

The mapper estimates the dominant floor height, or uses
`parking.ground_z_m` when supplied. It extracts walls between 0.25 and 1.5 m
above that floor, then traces observed LiDAR rays up to the first mapped wall.
Only observed cells with at least 0.20 m wall clearance are eligible for green
floor. Occupied/free votes are counted once per scan; repeated free
observations can remove temporary object returns from the wall map. This is
map cleanup, not real-time dynamic-obstacle avoidance.

The mapper then retains connections wide enough for the 0.74 m truck plus
0.10 m margin on each side (`parking.vehicle_width_m` and
`parking.vehicle_margin_m`). Both walls and unknown cells limit clearance.
Only the region connected to the initial pose through those connections is
retained. Its edges are expanded back by the filter radius, clipped to observed
floor and the wall-clearance limit. This preserves the main floor's shape while
removing thin branches and rooms behind narrow openings. Grid resolution affects
the exact cutoff. A wide, reachable side area remains included; use a manually
reviewed boundary if it should be excluded for operational reasons.

This width filter does not check turning radius, truck length or trailer
articulation. V5 still checks the complete truck/trailer footprint and its
collision margin. An initial pose without sufficient observed clearance fails
with a diagnostic rather than choosing another region.

The preview and app display walls only within 0.50 m of the retained floor
(`parking.display_wall_margin_m`). The app uses `display_mask.npz` to crop its
map cloud before rasterizing, reducing clutter and raster size. Localization
still receives all persistent walls in the selected height band, and
`pointcloud_full.pcd` retains the full rebuilt cloud. Raw registration still
uses 3D scans; the height limit applies to floor/wall extraction. Existing maps
need to be regenerated under a new name to get the new boundary and display mask;
older maps remain readable with their original display.

The outer green boundary is exported as a V5 `parking_lot` polygon;
excluded holes become `obstacle` polygons. Green represents **candidate
free floor**, not a guarantee of safe terrain or traversability. Review walls,
openings, obstacles and clearance before using the result on the robot.

The current vehicle geometry matches the planner/MPC: 0.65 m truck wheelbase,
0.28 m hitch offset and 2.75 m trailer wheelbase. The truck body is 1.10 m
long and 0.74 m wide, with 0.30/0.15 m front/rear overhang. Sensor mounting is
separate: `scripts/mapping.yaml` defaults to the LiDAR at `(0.82, 0, 0.305)` m
relative to the rear axle, with aligned axes. Verify it against the recorded
mounting. IMU orientation, sensor uncertainties, floor band and clearance are
also configurable there.

`--trailer` applies a conservative exclusion within 3.8 m behind the truck
because these old bags have no measured hitch angle. That also removes
nearby environmental points. The October 9 recordings were truck-only;
the replacement map uses **no trailer filter**.

## Output files

Wall evidence is capped by `parking.wall_evidence_limit` (default 10). Later
observed clear rays can therefore remove a person who stood in one place during
part of a recording, even after many earlier hits. Cells without new observations
retain their evidence; this does not make unknown floor drivable. Existing maps
need regeneration to use this temporal filtering.

Outputs live under `maps/generated/<name>/`:

- `preview.png` and `preview.svg`: green map, wall outlines and distance scale.
- `lanelet2_map.osm`: V5 parking boundary and excluded obstacle regions.
- `pointcloud_map.pcd`: wall cloud for planar localization; `pointcloud_full.pcd`
  retains the full rebuilt cloud, and `walls.pcd` records the selected wall band.
- `occupancy.pgm` / `occupancy.yaml`: free, occupied and unknown raster.
- `display_mask.npz`: presentation crop for the app, including nearby walls.
- `map_projector_info.yaml`: local map coordinates.
- `trajectory.csv`: fused transforms with header or receive timestamps, identified
  in the column name and metadata's `fusion.timestamp_source`.
- `fusion_diagnostics.npz`: both LiDAR and fused trajectories for comparison.
- `map_metadata.yaml`: sources, sensor coverage, fusion configuration, estimated
  floor height, free area, review status and processing settings.

For generated 2D maps, bringup reads `parking.wall_band_m` from this metadata
and crops localization scans to the same heights as `pointcloud_map.pcd`.
Including floor or ceiling returns absent from that cloud can reject an
otherwise well-aligned initial pose by lowering the matching-point fraction.
Legacy 2D maps without this field retain their 0–2 m crop; 3D maps keep their
full height range. Restart the robot session after changing these settings.

The Airy decoder's horizontal angle calibration was fixed on 2026-11-04.
The existing `diff_drive_test_2` bag was projected by the older decoder;
`generated/diff_drive_test_2_calibrated` rebuilds its points with the captured
DIFOP calibration and the revised sensor mount. Use this map with the current
robot profile. Bringup rejects older maps whose projection version does not
match that profile. The original bag and older maps remain available for review.

A failed run does not become a selectable partial map. Large LiDAR gaps,
changing frames, insufficient points, large registration jumps and missing
motion coverage produce errors. An origin outside observed free floor also
fails rather than expanding the map into unknown space.

## October 9 recordings

| Bag under `../agilex_old/allSensorLaunch/rosbags/` | LiDAR scans | LiDAR coverage | Rate |
|---|---:|---:|---:|
| `lab_20261009_110656` | 797 | 79.59 s | 10 Hz |
| `lab_20261009_112049` | 706 | 70.50 s | 10 Hz |

The second bag lasts 316 s overall, but only has LiDAR for 70.5 s. `inspect`
reports actual coverage of every topic. The clouds use frame `lidar_link_top`;
IMU is `/imu`, and encoder speed is decoded from Hunter motion-state CAN
frames on `/CAN/can0/receive`. The raw-frame adapter validates the bag's embedded
message definition before decoding; it supports the old workspace's specific
Frame layout. New recordings use `/sensing/imu/imu_data` and decoded
`/vehicle/status/velocity_status` instead.

The current replacement is `generated/lab_20261009_110656_fused`. The earlier
LiDAR-only draft is superseded. Source recordings are untouched. Generated
maps and bags are ignored by Git.

For localization alone after map review:

```bash
./launch_terminals.sh sensors
# Separate shell while sensors remain running:
./scripts/run_component.sh localization map:=generated/lab_test
./scripts/map.sh preview generated/lab_test --rviz
```

Use RViz's 2D Pose Estimate to seed alignment and inspect matched scans. These
commands do not start a planner or controller. In simulation, a reviewed map
can be used with `./launch_terminals.sh sim map:=generated/lab_test`.
