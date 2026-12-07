# Mapping

The stack supports two mapping workflows:
* **Live 2D SLAM (differential robot):** Real-time mapping with loop closure directly in the app.
* **Offline mapping (all robots):** Record a rosbag and fuse LiDAR, IMU, and wheel odometry offline.

---

## Live 2D mapping with SLAM Toolbox (differential robot)

With your ROS environment sourced, install the optional SLAM package, build the differential packages, and launch the app:

```bash
sudo apt-get install "ros-${ROS_DISTRO}-slam-toolbox"
./scripts/build.sh differential
./launch.sh
```

1. Select a calibrated differential robot profile with a connected LiDAR adapter (verify wheel signs, distance calibration, and LiDAR mounting).
2. Choose **Robot → 2D mapping (SLAM) → Start** (no existing map or initial pose needed).
3. Wait for wheel feedback, LiDAR, gamepad, and SLAM pose readiness. Release both bumpers, then hold the manual enable bumper to drive slowly.
4. Revisit previously mapped areas to trigger loop closures, watching the live map for doubled walls or drift.
5. Release the bumper, click **Save SLAM map**, and enter a new name. Wait for save confirmation before clicking **Stop** (stopping discards unsaved in-memory data).
6. Inspect `maps/generated/<name>/map.pgm`. To run autonomy, switch to **Autonomous driving**, select the saved map, then **Start → Initial pose → Engage → Set goal** (hold the ROS enable bumper to move).

**How it works:**
* The bridge transforms LiDAR points using the frozen vehicle profile, removes body/self-returns, and projects the `0.25–1.5 m` height band into `/slam/scan` (flat-floor mode, no scan deskew).
* Wheel encoder odometry publishes `/odom` (`odom → base_link`), SLAM Toolbox publishes `map → odom`, and the app reads the corrected pose on `/localization/kinematic_state`. (The IMU starts if configured, but mapping odometry uses wheel encoders.)
* Autonomous planners and controllers are locked out during mapping; losing required feedback inhibits manual motion.
* **Outputs (`maps/generated/<name>/`):** Saves `map.yaml`/`map.pgm`, `planning_occupancy.yaml`, a vertically extended `pointcloud_map.pcd` for planar localization, `map_metadata.yaml`, and `vehicle_profile.json`. Existing names are never overwritten, maps are marked draft/unreviewed, and unknown cells remain blocked for planning. *(Saves an occupancy snapshot, not a resumable SLAM pose graph.)*

Tuning lives in [`slam_toolbox.yaml`](../src/localization/agilex_localization/config/slam_toolbox.yaml). See [differential.md](differential.md#live-2d-mapping-with-slam-toolbox) for related sensor and driving setup.

---

## Offline mapping (app workflow — recommended)

1. Select your robot profile (with calibrated LiDAR and IMU) in the app.
2. Click **Record rosbag**. On the differential robot, this starts manual gamepad driving—stay still for the first second, then release both bumpers and hold the manual enable bumper to drive.
3. Click **Stop**, select the recording, and click **Make map**.

App recordings save `vehicle_profile.json` alongside the bag, and the offline mapper automatically uses that snapshot's LiDAR/IMU mounting, body bounds, and width.

### Reprocessing a bag with a corrected profile
If a recording's sensor mounting or differential encoder calibration was wrong, reprocess it under a new name without modifying the original bag:

```bash
./scripts/map.sh create rosbags/diff_drive_map_test diff_drive_map_test_recovered \
  --vehicle-profile config/vehicles/diff_drive_robot.json
```

*Note: An Airy facing forward does not imply zero rotation of its native cloud frame—if floor estimation fails, verify that transformed floor returns lie near the ground.*

---

## Terminal mapping workflow

One-time setup:
```bash
./scripts/setup.sh mapping
```

Record and build a map in one command:
```bash
./scripts/map.sh record my_lab_run
IMU_PORT=/dev/ttyUSB0 ./scripts/map.sh record my_lab_run
./scripts/map.sh record trailer_run --trailer
```

Drive with the RC transmitter, then press **Ctrl+C in the original terminal** to flush the bag, stop the sensors, and run offline mapping. `CAN_INTERFACE`, `BAG_ROOT`, and `ROS_DOMAIN_ID` can be overridden in the shell. Existing bags and maps are never overwritten.

To map or preview an existing bag:
```bash
./scripts/map.sh create /path/to/rosbag lab_test
./scripts/map.sh preview generated/lab_test         # 2D image preview
./scripts/map.sh preview generated/lab_test --rviz  # 3D localization cloud in RViz
./scripts/map.sh inspect <bag>
```

By default, points within `1.5 m` of the rear axle during the first and last `5 s` are excluded from the map so the operator isn't mapped as an obstacle (`operator_exclusion_radius_m` and `operator_window_s` in `scripts/mapping.yaml`; set to `0` to disable).

---

## Offline sensor fusion pipeline

The offline mapper performs **loosely coupled planar motion fusion** (without loop closure) using [KISS-ICP v1.3.0](https://github.com/PRBonn/kiss-icp/tree/v1.3.0) and [SciPy `least_squares`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html):

1. KISS-ICP estimates relative LiDAR motion between successive scans.
2. Signed wheel speed and IMU gyro measurements are synchronized to each LiDAR interval (`timestamp_source: auto` uses header stamps for `VelocityReport` bags and receive stamps for legacy raw CAN bags).
3. A robust weighted least-squares solve fuses LiDAR translation/yaw, wheel displacement, and integrated gyro yaw.
4. Original scans are transformed using the fused trajectory to rebuild the point cloud and free-space map.

* `fusion.flat_ground: true` fixes `z`, roll, and pitch for flat lab floors.
* Missing, stale, or non-finite wheel/gyro data triggers an error rather than silently falling back to LiDAR-only.
* Constant gyro bias is estimated automatically if the first second is stationary (in-place differential turns are excluded).

## Floor extraction, walls, and output files

* **Walls & floor:** Extracts walls `0.25–1.5 m` above the estimated floor and ray-traces free space (requiring `≥ 0.20 m` wall clearance). Wall evidence is capped (`parking.wall_evidence_limit`, default `10`) so repeated clear rays can erase temporary obstacles.
* **Width filtering:** Retains regions connected to the start pose through passages wide enough for the vehicle (`parking.vehicle_width_m` + `2 × parking.vehicle_margin_m`).
* **Display crop:** `display_mask.npz` crops display walls to within `0.50 m` of the retained floor, while `pointcloud_map.pcd` keeps all persistent walls for localization. Bringup reads `parking.wall_band_m` from `map_metadata.yaml` to crop localization scans to the same height band.

Outputs live under `maps/generated/<name>/` (ignored by Git):
* `preview.png` / `preview.svg` – Green free-floor map, walls, fused path, and scale.
* `lanelet2_map.osm` – V5 parking boundary and obstacle polygons.
* `pointcloud_map.pcd` / `pointcloud_full.pcd` / `walls.pcd` – Localization and full clouds.
* `occupancy.pgm` / `occupancy.yaml` & `display_mask.npz` – Occupancy raster and display crop.
* `trajectory.csv`, `fusion_diagnostics.npz`, `map_projector_info.yaml`, `map_metadata.yaml`.