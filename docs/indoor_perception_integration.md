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

The spatial-object exporter/receiver and MQTT route above remain **unimplemented**;
the node 3 Boolean HTTP display above is a separate first milestone.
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
