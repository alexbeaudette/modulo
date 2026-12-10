# Offline mapping

## Recording and building a map

Run once to install dependencies and build the mapping subset:

```bash
./scripts/setup.sh mapping
```

To record and build a new map:

```bash
./scripts/map.sh record my_lab_run
```

This opens a Terminator window with panes for LiDAR, IMU, receive-only CAN, TF, and bag recording. Drive with the RC transmitter, then press **Ctrl+C in the original terminal** to flush the bag, stop the sensors, and automatically build the map.

* The launcher brings up a down CAN interface at 500 kbit/s (`sudo` may prompt) and waits for samples from all three sensors.
* Recording never sends CAN motion commands or releases brakes. Stop any active driving session before recording.
* Jetson defaults are `CAN_INTERFACE=can1` and `IMU_PORT=/dev/ttyUSB_IMU`. For a laptop, override them in the shell:
  ```bash
  CAN_INTERFACE=can0 IMU_PORT=/dev/ttyUSB0 ./scripts/map.sh record my_lab_run
  ./scripts/map.sh record trailer_run --trailer
  ```
* `BAG_ROOT` and `ROS_DOMAIN_ID` can also be overridden. Existing bags and maps are never overwritten.
* Use `./launch_terminals.sh mapping` if you only want to record a bag and build the map later.

In the GUI app, recording with **Trailer** enabled also runs the filtered hitch estimator and records calibration diagnostics. Offline mapping with `--trailer` uses a conservative fixed `3.8 m` exclusion behind the truck.

## Mapping an existing bag

```bash
./scripts/map.sh create /path/to/rosbag lab_test
./scripts/map.sh preview generated/lab_test         # 2D image preview
./launch.sh  # select generated/lab_test to inspect its map in modulo
```

`create` runs registration, sensor fusion, point-cloud rebuilding, free-floor extraction, and V5 map export in one step. It accepts a ROS 2 bag directory or individual `.mcap` / `.db3` files.

Useful options:
```bash
./scripts/map.sh inspect <bag>
./scripts/map.sh create <bag> quick_test --max-scans 50
./scripts/map.sh create <bag> other_map --topic /rslidar_points_front --config /path/to/mapping.yaml
```

By default, points within `1.5 m` of the truck rear axle during the first and last `5 s` are excluded from the map so the operator doesn't appear as a start/stop obstacle (registration still uses all scans). Adjust `operator_exclusion_radius_m` and `operator_window_s` in `scripts/mapping.yaml`, or set either to `0` to disable.

## Sensor fusion pipeline

The mapper performs **loosely coupled planar motion fusion** using [KISS-ICP v1.3.0](https://github.com/PRBonn/kiss-icp/tree/v1.3.0) and [SciPy `least_squares`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html):

1. KISS-ICP estimates relative LiDAR motion between successive filtered scans.
2. Signed wheel speed and IMU gyro measurements are synchronized to each LiDAR interval (`timestamp_source: auto` uses header stamps for `VelocityReport` bags and receive stamps for legacy raw CAN bags; use `timestamp_source: receive` for unsynchronized device clocks).
3. A robust weighted least-squares solve fuses LiDAR translation/yaw, wheel displacement, and integrated gyro yaw.
4. Original scans are transformed using the fused trajectory to rebuild the point cloud and free-space map.

**Notes:**
* `fusion.flat_ground: true` fixes `z`, roll, and pitch to prevent elevation/tilt drift on flat lab floors (not suitable for ramps).
* Missing, stale, or non-finite wheel/gyro data triggers an error rather than silently falling back to LiDAR-only.
* Constant gyro bias is estimated automatically if the first second is stationary; otherwise the configured bias is used.
* Loop closure and per-point deskew are not currently implemented.

## Floor extraction, walls, and filtering

* **Walls & floor:** The mapper estimates the dominant floor height (or uses `parking.ground_z_m`), extracts walls between `0.25 m` and `1.5 m` above the floor, and ray-traces free space. Cells need at least `0.20 m` wall clearance to qualify as green floor.
* **Temporal cleanup:** Wall evidence is capped (`parking.wall_evidence_limit`, default `10`) so repeated clear rays can erase temporary obstacles (like a person standing briefly during recording).
* **Width filtering:** Only regions connected to the start pose through passages wide enough for the truck (`parking.vehicle_width_m` + `2 × parking.vehicle_margin_m`, default `0.74 m + 0.20 m`) are kept. This does not check turning radius or trailer articulation—the planner handles full footprint collision checking.
* **Display crop:** The preview and GUI display walls within `0.50 m` of the retained floor (`display_mask.npz`), while localization still receives all persistent walls in `pointcloud_map.pcd`.
* **Exports:** The outer green boundary is exported as a V5 `parking_lot` polygon; interior holes become `obstacle` polygons. Always review the generated map before running autonomy.

Sensor mounting defaults live in `scripts/mapping.yaml` (LiDAR at `(0.82, 0.0, 0.305)` m relative to rear axle).

## Output files

Generated maps are saved under `maps/generated/<name>/` (ignored by Git):

* `preview.png` / `preview.svg` – Green free-floor map, wall outlines, fused path, and distance scale.
* `lanelet2_map.osm` – V5 parking boundary and obstacle polygons.
* `pointcloud_map.pcd` – Wall cloud for planar localization (`pointcloud_full.pcd` holds the full cloud; `walls.pcd` holds the wall band).
* `occupancy.pgm` / `occupancy.yaml` – Free, occupied, and unknown raster.
* `display_mask.npz` – Presentation crop for the GUI.
* `map_projector_info.yaml` – Local map projection metadata.
* `trajectory.csv` & `fusion_diagnostics.npz` – Fused and LiDAR-only trajectories.
* `map_metadata.yaml` – Sources, coverage, fusion config, floor height, and review status.

## Testing a map in localization or sim

Open modulo with `./launch.sh`, select the map (for example
`generated/lab_test`), then select **Robot** or **Simulation** and press
**Start**. In Robot mode, use **Set pose** to seed localization on the map.

For a terminal-managed simulation:

```bash
./launch_terminals.sh sim map:=generated/lab_test
```

In a separate terminal with the ROS and stack environments sourced, run
`python3 -m agilex_app` to view that session.
