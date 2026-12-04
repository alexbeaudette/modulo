# IndoorPerception startup and AgileX connection

Source inspection: 30 November 2026, sibling `IndoorPerception` checkout at
`6bc1882` with existing deleted bed-controller files preserved. The user selected
the **lab/MEC computer** for perception, with **sensor nodes 1 and 3** active.
These instructions were checked against source, not executed under ROS or on
the lab computers. No perception, broker or robot processes were started.

## What is actually supplied

This is a ROS 1/catkin MEC aggregation workspace. The launched fusion and
tracking scripts import `rospy`. AgileX is ROS 2; the two workspaces must remain
separate. The physical sensor/detector startup scripts `launch_sensors.sh` and
`launch_perception_pose.sh` are referenced by the remote launcher but are absent
from this checkout. Their installed copies and dependencies on nodes 1 and 3
must be checked with the labmate.

The active processing chain is:

```text
node 1 detectors ---- MQTT ---- /node1/lidar_euclidean/objects --+
                                                            +--> Python fusion
node 3 detectors ---- MQTT ---- /node3/lidar_euclidean/objects --+
                                                                |
                                             /mec/lidar_euclidean/objects
                                                                |
                                                   MOTWithFeedback.py
                                                                |
                                             /mec/lidar_euclidean/tracked
```

Both input streams and the fused-object stream use
`autoware_perception_msgs/DynamicObjectWithFeatureArray`. Tracked output uses
`autoware_perception_msgs/DynamicObjectArray`, with frame `mec_1`.

The defaults in [`online_fusion_node.py`](../../IndoorPerception/src/global_perception/online_fusion/online_fusion_node.py)
already select nodes **1 and 3**. The C++ tracker and object-merger commands in
[`launch_fusion.sh`](../../IndoorPerception/launch_fusion.sh) are commented out;
the active tracker is [`MOTWithFeedback.py`](../../IndoorPerception/src/global_perception/online_fusion/MOTWithFeedback.py).
Do not substitute the C++ tracker without checking its different conventions.

## Perception-only startup on the lab computer

Use the labmate's working ROS 1 environment and built `devel/setup.bash`.
The exact ROS 1 distribution and reproducible installation are not documented
in this checkout. Do not assume a fresh catkin build or a ROS 2 colcon build of
the entire folder will work. Relevant Python imports include NumPy, SciPy and
Shapely; ROS imports include message_filters, TF/TF2, sensor_msgs and the custom
Autoware/UUID messages. The MQTT node also needs its declared Paho libraries.

First check the existing ROS 1 master/network configuration and that the broker
is running and reachable. This workspace does not launch a broker. The supplied
non-5G configuration uses **`indoormec-pc:1883`**, MQTT client ID **`mec1`**;
do not launch another copy with the same client ID. Only MEC1 configuration is
provided. `use_5g:=true` selects a different supplied broker configuration and
is not needed for the selected initial setup.

In each separate terminal, set the actual lab workspace path and source it:

```bash
export INDOOR_WS="$HOME/Documents/IndoorPerception"  # adjust if installed elsewhere
cd "$INDOOR_WS"
export MEC_ID=1
source devel/setup.bash
```

Then run one command per terminal, in this order:

```bash
# 1: infrastructure transforms, node TF relay, MQTT receiver, ROI marker, RViz
roslaunch transform_publisher_infra launch_mqtt.launch mec_id:=1 use_5g:=false
```

```bash
# 2: fuse node 1 and node 3 detections into mec_1
python3 src/global_perception/online_fusion/online_fusion_node.py
```

```bash
# 3: object tracking, including IDs and estimated motion
python3 src/global_perception/online_fusion/MOTWithFeedback.py
```

Optional object visualization, in another sourced terminal:

```bash
roslaunch dynamic_object_visualization dynamic_object_visualizer.launch
```

The sensors/detectors on nodes 1 and 3 must also be running, using their installed
lab startup procedure. `launch_nodes_and_mec.sh` currently selects nodes 1 and 2,
so it does not match this selected setup. Its shutdown routine kills remote
GNOME terminals indiscriminately. Use the individual installed startup commands
and stop only the processes started for this session.

**Do not run `launch_fusion.sh` or `launch_fusion_offline.sh` wholesale for
AgileX.** They also start bed-control and motion-planning programs. The copied
checkout has existing deleted bed-planner files; restoring them is not needed
for perception. Do not launch `bed_control.launch` or connect
`/perception_to_mpc`: that adapter removes a detected class-1 bed from obstacles,
requires initialized bed pose, and includes MQTT bed actuator control.

For bag replay, `launch_mqtt_offline.launch` supplies TF/ROI/RViz without the
MQTT receiver. Run fusion/tracking separately as above. Select `/use_sim_time`
and bag clock consistently on the ROS 1 host; do not mix replay timestamps with
live robot inputs.

## Verify the data before connecting motion

From a sourced ROS 1 terminal on the lab computer:

```bash
rostopic type /node1/lidar_euclidean/objects
rostopic type /node3/lidar_euclidean/objects
rostopic hz /node1/lidar_euclidean/objects
rostopic hz /node3/lidar_euclidean/objects
rostopic echo -n 1 /node1/lidar_euclidean/objects/header
rostopic echo -n 1 /node3/lidar_euclidean/objects/header
rosrun tf tf_echo mec_1 ground_aligned_1
rosrun tf tf_echo mec_1 ground_aligned_3
rostopic type /mec/lidar_euclidean/tracked
rostopic echo -n 1 /mec/lidar_euclidean/tracked
```

Check object poses against a known stationary object, then a moving pedestrian.
Track output rate is callback-driven and may disappear completely when the room
is empty; `rostopic hz` on tracked output is not an independent health check.
Record raw node headers/messages, fused and tracked objects, TF, clock mode and
source/broker configuration before diagnosing robot behaviour. Keep the run
data in the owning component's output/recording location.

The static transforms in
[`tf_info.launch`](../../IndoorPerception/src/transform_publisher_infra/cfg/MEC1/tf_info.launch)
are dated April 2025. Verify them against the current installation; they do not
register `mec_1` into AgileX's `map`.

## Node 3 status in the AgileX app

The first implemented connection is a read-only pedestrian indicator. It uses
**node 3 alone**, as accepted for the initial experiment, and bypasses the
fusion/tracker by reading `/node3/lidar_euclidean/objects` directly. The existing
shared processes keep running. This avoids the fusion's empty-input silence,
rewritten timestamps and tracker crop; if the raw source itself goes silent,
the status becomes unavailable. The previously recorded tracked messages do
not establish how the raw source behaves when its scene is completely empty.

Copy `scripts/lab_human_presence.py` from this AgileX checkout to the private
`IndoorPerception_AgileX` folder on the ROS 1 lab host. For the currently reported
lab address, run from whichever computer holds this updated checkout (adjust
SSH username if needed):

```bash
scp scripts/lab_human_presence.py mvslab@192.168.50.84:/home/mvslab/Documents/IndoorPerception_AgileX/
```

In an unused Terminator pane on the lab host, source the **known working ROS 1
environment** used by the running perception processes. Then:

```bash
cd /home/mvslab/Documents/IndoorPerception_AgileX
python3 lab_human_presence.py --bind 192.168.50.84
```

There is no new broker or MQTT configuration. The helper opens one read-only
HTTP endpoint. It imports the source's existing message class dynamically on
the lab host; no Autoware or ROS 1 dependencies enter AgileX. It needs Python 3
and the existing ROS 1 `rospy`/`roslib` installation. Its standalone `--help`
does not require ROS. Ctrl+C stops only this helper. It creates no ROS
publishers and does not start sensors, fusion, tracking, bed or robot software.

Without `--roi`, any class-6 detection in the **whole node 3 detection scene**
sets `human_present=true`. To monitor a crossing, supply measured bounds:
`--roi XMIN YMIN XMAX YMAX`, in metres in `ground_aligned_3` (or the explicitly
selected `--frame`). Inclusion uses the pedestrian's reported **centre**,
including the rectangle's edges. Do not reuse `mec_1` bounds without transforming
them. No crossing coordinates are supplied or guessed here.

The selected robot runtime is the **Jetson**. Transfer the updated AgileX source
to its own `agilex_stack` checkout and build there using the Jetson's installed
ROS 2 distribution. The laptop build does not install these changes on the
Jetson. Source `/opt/ros/<jetson-distro>/setup.bash` in the Jetson terminal first;
the scripts otherwise default to `lyrical`, which may differ from the Jetson's
installation. The repository's earlier Jetson deployment used Humble; inspect
the current installation rather than assuming it has not changed.

On the Jetson, in its `agilex_stack` folder and ROS 2 environment, rebuild only
the app if the rest of the stack is already built, then launch normally:

```bash
./scripts/build.sh all --packages-select agilex_app
./launch.sh
```

Run the app in the Jetson's graphical desktop, locally or through an existing
remote desktop session. In **Lab pedestrians**, enter
`http://192.168.50.84:8765` and click **Connect**.
The app saves the address but does not automatically connect on startup.
No robot session is required. A network check **from the Jetson** is:

```bash
curl --max-time 2 'http://192.168.50.84:8765/human-presence?request_id=manual-check'
```

If this times out, check the Jetson-to-lab-host network route and port 8765
before changing ROS settings. The app does not use ROS 1 discovery or a custom
message bridge for this connection.

The HTTP response is versioned JSON. Every GET must supply a `request_id` query
parameter, which the server echoes; the app generates a new value per request
to reject cached replies. Example fields:

```json
{
  "schema": "agilex.human_presence.v1",
  "request_id": "manual-check",
  "source": "node3",
  "session_id": "publisher-session-id",
  "sequence": 42,
  "frame_id": "ground_aligned_3",
  "scope": "full_scene",
  "roi": null,
  "human_present": true,
  "pedestrian_count": 1,
  "pedestrians": [{"x": 1.2, "y": 3.4}],
  "batch_age_s": 0.02,
  "source_age_s": 0.06,
  "source_stamp_s": 1796060000.0,
  "acquisition_age_s": null,
  "coverage_verified": false
}
```

`sequence` increments only for valid new source batches. Repeated/reversed
headers, unexpected frames, malformed detections, stale/future source headers
and absent observations withhold a Boolean. An explicit fresh empty batch can
produce false; silence cannot. The helper evaluates source-header age using
the lab host's ROS clock and elapsed monotonic time. Verify the sensor/host
clocks; a clock mismatch can make the indicator unavailable. Simulation time
is rejected for this live helper. The app counts the entire request duration
and time since receiving a response toward the 0.5-second display timeout.
The timeout is not a qualified motion-control parameter. Acquisition age remains
unknown because the source header's relationship to acquisition has not been
verified; no clock registration or verified detection coverage is claimed.

The display states are **Person detected**, **No person detected**, and
**Data unavailable**. False means no pedestrian centre was detected in the
selected scope, not verified free space. Test entering/leaving the region,
then stopping this helper or disconnecting the Jetson: the last Boolean must
not remain displayed as current.

This milestone does **not** modify the occupancy grid or motion command path.
For actual robot yielding, retain the route, wire an intentional hold/speed
request through the selected controller and guarded command owner, and validate
freshness and coverage. A Boolean supports a fixed crossing hold; distances,
moving-obstacle prediction and map occupancy need spatial observations and
measured map registration as described below.

## Person markers and map calibration

The lab helper now sends the detected pedestrian centres as `pedestrians`, an
array of `{x, y}` in its reported `frame_id`. Positions use the same ROI and
freshness checks as the Boolean. A valid empty batch sends `[]`; unavailable
data sends `null`. The app still accepts the earlier Boolean-only helper, but
cannot place a map marker from that response. Recopy `lab_human_presence.py`
using the command above and restart only that helper on the lab host. Transfer
the updated app source, including `pedestrian_alignment.py`, and rebuild the
app on the Jetson as above.

The app draws a person silhouette and **Person** tag for every fresh position
in the **People** layer. **Load map alignment…** selects a JSON calibration
file. Markers require an exact match between that file's map name, the selected
map and the response's source frame. They disappear on expired data, empty
observations, disconnect, a mismatched map/frame, or the live vehicle-frame
view used for sensor recording. The app remembers the loaded file separately
for each selected map and restores it after a restart or map change. Keep the
file at its saved location; a missing/invalid saved file is reported and no
markers are drawn. Loading a file for a different selected map is rejected.
This visualization does not add
tracking IDs, occupancy or vehicle-control behavior.

### What transform is needed

For node 3's ground-aligned coordinates and the planar AgileX map, fit
`map <- ground_aligned_3` as yaw plus XY translation:

```text
[map_x]   [cos(yaw) -sin(yaw)] [node_x]   [tx]
[map_y] = [sin(yaw)  cos(yaw)] [node_y] + [ty]
```

Both frames must use metres and parallel vertical axes. This is a planar
display calibration; it does not estimate height, pitch or roll. The map origin
is **not its visual centre**: for `lab_T_map_oct_21`, it is the truck rear axle
at the start of recording, as recorded in that map's metadata. The existing
ROS 1 `mec_1 <- ground_aligned_3` transform does not establish the remaining
alignment to AgileX's map. A new map or moved sensor requires new calibration.

### Measure matching points

No robot-recognition training is needed. Use at least three spread-out,
noncollinear positions in the node's scene whose XY coordinates are known in
the map. Four to six positions plus independent check positions are useful.
Choose fixed physical references or have one person stand at marked positions
whose map coordinates have been measured. Use the **same physical centre** in
both coordinate sets; the edge of a wall is not the planner's inset drivable
boundary. With a stationary person, collect several fresh source readings and
average them to reduce centre jitter. Keep other people out of the scene when
identifying which detection belongs to a mark.

The **Lab pedestrians** card shows fresh node-frame positions in metres.
Hovering over a physical feature in the app's map shows map-frame XY at the
lower right; zoom in to identify the feature accurately. Record measurements
in a CSV, one correspondence per row, without a header:

```text
sensor_x,sensor_y,map_x,map_y
```

The line above describes the columns, not literal CSV input. Use only measured
numbers; no installation-specific coordinates are supplied. From the AgileX
checkout, generate a new alignment file:

```bash
python3 scripts/calibrate_pedestrians.py measured_points.csv node3_alignment.json \
  --map-name lab_T_map_oct_21
```

Use the exact selected map name (including `generated/` if shown). The command
requires NumPy, fits a rigid rotation and translation, prints the residuals,
and refuses insufficient/collinear points, nonfinite values and any individual
residual above 0.25 m. `--max-error` explicitly changes that fit limit. It never
overwrites an existing output. A small fit residual alone does not verify the
chosen physical correspondences or establish accuracy away from those points.

Load the JSON with **Lab pedestrians → Load map alignment…**. Check the icon
at additional measured positions and while walking between them; verify both
axes and the distance scale. Check two people, an empty batch and helper/network
dropout. A stale person must disappear. Keep the file with the map it calibrates.

LiDAR cloud registration is another way to estimate the transform: match the
node's static cloud to the robot's map cloud using shared walls/corners. ICP
refines an initial alignment and depends on overlapping geometry; the
[Open3D ICP tutorial](https://www.open3d.org/docs/release/tutorial/pipelines/icp_registration.html)
documents its initial transform and residual evaluation. The current HTTP
connection contains objects, not the node's raw cloud. Before implementing
cloud alignment, obtain that cloud and its exact frame, a rough initial pose,
and useful overlap with the map. The default map contains a wall-height band,
so matching floor-only points would not supply that overlap.

### Node 3 cloud alignment from the November 30 capture

The exported node 3 raw cloud and recorded TF have now been processed offline.
The original capture remains on `indoornode3`; the compact input, original
metadata, overlay, diagnostic report and candidate alignment are saved under
[`maps/calibration/node3_20261130T205448Z`](../maps/calibration/node3_20261130T205448Z).
The cloud checksum matches its metadata. Its 15,040 finite points are transformed
from local `rslidar_front` to `ground_aligned_3` using the full recorded 4×4 TF,
including the upside-down sensor mounting. The generic raw frame is used only
within this single-node export; it is not merged with another sensor's alias.

The repeatable offline command is:

```bash
MPLCONFIGDIR=/tmp/agilex-mpl .venv-mapping/bin/python scripts/align_pedestrian_cloud.py \
  /path/to/node3_geometry_raw_xyz_0p10m.npz \
  /path/to/node3_geometry_metadata.json \
  maps/calibration/a_new_output_name \
  --map maps/lab_T_map_oct_21
```

The script checks the export hash, units, frame direction and rigid TF, then
searches all headings at 3° spacing and translation peaks by raster correlation.
It refines 100 candidates with robust planar ICP, compares distinct solutions
with point-to-plane matching, and repeats the selected fit over three height
bands. NumPy, SciPy, Matplotlib and PyYAML are required; no ROS runtime or Open3D
is required. Output directories are never overwritten. Weak or ambiguous fits
produce diagnostics but no app alignment file. The numerical candidate checks
are diagnostic heuristics, not a proof that the physical correspondence is right.

For `lab_T_map_oct_21`, the leading **candidate** converts `ground_aligned_3`
coordinates to `map` with translation **(7.0231, 8.1508) m** and yaw
**94.3147°** (1.64610124 rad). Its 4×4 diagnostic matrix fixes z to the map
metadata's floor height, −0.325 m; only XY and yaw were estimated. The report
also saves the composed `map <- rslidar_front` matrix. These are not validated
full-3D calibrations.

Approximately 78.5% of occupied source XY cells are within 0.20 m of map
geometry. Under the stricter 3D-distance/plane-residual limits, 53.7% of the
selected source points are accepted, with 0.0413 m plane RMS **among inliers**.
The next distinct fit accepts 45.1%. The largest shift from the combined fit
when refitting a separate height band is 0.265 m. These residuals and shifts
are diagnostics, not a bound on person-position error. All height bands reuse
the same capture. The recorded ground alignment, sensor mounting and map
geometry still require a physical plausibility check.

Transfer `node3_alignment_candidate.json` to the Jetson and choose it with
**Lab pedestrians → Load map alignment…**, with `lab_T_map_oct_21` selected.
The card identifies a cloud candidate and requests a lab position check.
Update/restart only the standalone lab helper so it exports person positions;
the inspected lab installation still had the older Boolean-only version.
The updated app must also be deployed and rebuilt on the Jetson.

For an initial check, have one person walk through recognizable parts of the
T-junction and along both map axes, with the robot stationary. Confirm the
marker follows the same side of the corridor and turns at the same junction.
This needs no tape-measure survey. Inspect
[`alignment_overlay.png`](../maps/calibration/node3_20261130T205448Z/alignment_overlay.png)
alongside the live behavior. Check empty observations and helper disconnects.
Keep the alignment as a candidate until the lab behavior has been checked.
Changes to the sensor mounting, source calibration or map coordinates require
rechecking/recomputing it; moving furniture alone does not change the transform.

### Calculate against the Jetson's current map after pulling Git

The reported Jetson session uses a **different map** from `lab_T_map_oct_21`.
The historical candidate above must not be reused for that session. The raw
node 3 cloud and its metadata are tracked in Git and can be reused if the
sensor mount and source calibration have not changed. No new lab-host setup
or raw-cloud forwarding is needed for this calculation.

After pulling this checkout on the Jetson, use its normal installed ROS 2
environment to rebuild the updated app:

```bash
./scripts/build.sh all --packages-select agilex_app
```

Restart the app to pick up code changes. Determine the **exact selected map
name** from the Session card or `/agilex/session/status` when the manager is
running; include `generated/` when present. Do not substitute the name of the
selected rosbag. The map's `pointcloud_map.pcd` and `map_metadata.yaml` stay
local to the Jetson; generated maps do not need to be committed or exported.

Click **Lab pedestrians → Generate map alignment** in the app.
The calculation runs in the background for the displayed map. **Open alignment
results** opens the new output folder so you can inspect the overlay; **Load
generated alignment** applies the candidate using the normal map checks.
Generating alone does not replace the current alignment.

Or run the following with the actual selection replacing the example map name:

```bash
./scripts/align_pedestrians.sh --map generated/YOUR_SELECTED_MAP
```

This offline command starts no ROS nodes and can run while the app is open.
It uses the tracked capture, checks the input files, and calculates against
the explicit map. The Python entry point also requires `--map`; there is no
default old-map fallback. Relative selections use `AGILEX_MAPS`, or this
checkout's `maps/` directory by default. The diagnostic zoom centres on the
fitted sensor position rather than the old map's T-junction.

The wrapper uses `.venv-mapping/bin/python` if available, otherwise `python3`.
`ALIGNMENT_PYTHON=python3 ./scripts/align_pedestrians.sh --map ...` selects an
interpreter explicitly. If the dependencies are absent, the command reports
them; system Python on Ubuntu needs `python3-numpy`, `python3-scipy`,
`python3-yaml`, and `python3-matplotlib`. Alignment does not need KISS-ICP,
Open3D or a ROS 1 environment.

The command prints a new output directory under
`config/pedestrian_alignments/`, ignored by Git so a future pull does not
replace a Jetson-specific result. `--output DIRECTORY` selects a different
new destination. `--cloud NPZ --metadata JSON` replaces the bundled capture
when a fresh sensor capture becomes necessary. Existing output directories
are never overwritten.

Inspect `registration_report.json` and `alignment_overlay.png`. If the
candidate checks pass, select the new `node3_alignment_candidate.json` with
**Lab pedestrians → Load map alignment…**. Loading the JSON needs no app
restart, and the app remembers the file for that exact map. Check the marker
with the robot stationary. If no candidate JSON is written, inspect overlap
and competing matches; a straight or repetitive corridor may not determine a
unique transform. Do not rename an old candidate's map field to bypass this.

This workflow implements **alignment and visualization only**. The next
motion-control implementation is handed off in
[Live pedestrian control handoff](obstacle_yield.md#codex-handoff-live-pedestrian-control).

## Receiver mapping for AgileX

Start with a perception-only relay and visualization. The selected deployment
boundary is ROS 1 on the existing lab computer, and ROS 2 on the robot's Jetson:

```text
lab ROS 1 tracks + raw-source health
    -> dedicated versioned observation exporter
    -> portable JSON over the existing MQTT broker (proposed transport)
    -> ROS 2 observation receiver on the AgileX Jetson
    -> measured map<-mec_1 registration and clock mapping
    -> ObstacleLayer -> obstacle monitor -> yield supervisor
    -> retained-reference/controller integration and one guarded command output
```

The tracked-object exporter/receiver and MQTT route above remain **unimplemented**;
the node 3 HTTP status and XY marker display above use a separate connection.
Using JSON avoids depending on identical ROS 1/ROS 2 serialized
custom messages. The supplied mqtt_client has a primitive-string mode that is
a candidate for this route, but its current MEC configuration only receives
the existing node streams. Supporting both ROS versions does not convert raw
ROS 1 serialized messages to ROS 2. MQTT transport availability, schema, latency,
session IDs and clock synchronization still need a target-host check.

An alternative is `ros1_bridge` on a compatible intermediary, with the custom
interfaces built for both ROS versions. The
[official bridge documentation](https://github.com/ros2/ros1_bridge#supported-ros-and-ubuntu-versions)
requires a host supporting both ROS installations, and custom interfaces require
a source build. Do not assume it can simply be added to the AgileX Jetson's
current ROS 2 environment.

Mapping the inspected Python track output requires:

| Source field | AgileX observation meaning |
|---|---|
| `id.uuid` | Source/session-scoped object ID; counters restart with tracker |
| `state.pose_covariance.pose` | Shape pose in `mec_1`, then measured transform to `map` |
| `shape.type`, dimensions/footprint | Conservative map-frame `Obstacle.bounds` |
| `state.twist_covariance.twist.linear` | Rotate object-local velocity by object yaw, then by map registration |
| Tracked header stamp | Predicted state/processing time, **not acquisition health** |
| Original node header + health/visibility | Preserve separately to establish freshness and coverage |

Important implementation details:

- Box dimensions are full extents. Fusion interprets cylinder `dimensions.x`
  as diameter. Polygon offsets are rewritten by fusion and yaw is reset; inspect
  actual messages before using a generic polygon converter.
- Despite the `mec_1` header, the launched tracker exports **object-local** linear
  velocity: its EKF rotates that velocity by object yaw when updating world x/y.
  Directly copying it as map-frame vx/vy would predict the wrong crossing path.
- Reliability flags are set true without exporting EKF covariance. Zero message
  covariance must not be treated as zero uncertainty.
- No coordinate transform values, vehicle geometry or sensor coverage values
  have been selected here. Never rename `mec_1` to `map` to bypass registration.

## Gaps that matter for automatic resume

These are current source behaviours, not hypothetical missing features:

1. **Empty scene is silent.** Fusion returns without publishing when no object
   boundaries remain. There must be explicit complete empty observations and
   an independent source heartbeat; silence cannot release a stopped robot.
2. **Acquisition time is overwritten.** Fusion stamps at processing time and
   tracking stamps again after prediction. Export original source acquisition
   age and per-source contribution/health separately; a fresh output stamp can
   otherwise conceal old observations or missing sensor inputs.
3. **Partial sources are permitted.** The synchronizer can process `None` for a
   missing node. Report which of nodes 1 and 3 contributed and how visibility
   changes; output arrival alone does not certify both sources are available.
4. **Output is cropped and filtered.** Tracking drops `y<1` and x outside
   `[-1.5,14]` in `mec_1`, and accepts only classes 0, 1 and 6. Confirm this region
   covers the intended robot experiment. Raw fused detections can complement
   tracks for earlier/all-class obstacle response. Do not silently remove the
   lab's filters or use absent filtered tracks as free-space evidence.
5. **Visibility is not supplied.** `/roi_boundary` is a static visualization
   marker. `/mec/lidar_euclidean/pointcloud` contains object clusters, not full
   sensor rays proving free space. Node `roi_boundary_grid` topics are configured
   for receipt/display, but their publisher and semantics are absent here;
   inspect them on the sensor nodes before claiming observed-clear coverage.

Until these are resolved, object detections can support observation/display and
conservative holds. They cannot grant automatic clear-route release under the
[existing occupancy/yield contract](obstacle_yield.md). Robot integration also
still needs continuing/slowed/braking forecasts, intentional-hold coordination
with the planner, controller speed/hold wiring, and the guarded command path.

The next target-host evidence is a short perception-only recording with a person
entering and leaving the intended crossing region, plus raw messages/headers
from both nodes. That establishes schema, transforms, timing and disappearance
behaviour before changing motion commands.
