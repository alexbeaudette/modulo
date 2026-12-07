# IndoorPerception integration

This guide covers running the lab's ROS 1 `IndoorPerception` stack alongside AgileX (ROS 2), connecting the node 3 HTTP pedestrian helper, and calibrating node 3 coordinates to an AgileX map.

## Lab ROS 1 perception stack

`IndoorPerception` is a ROS 1 / catkin workspace on the lab MEC computer. Keep it completely separate from the ROS 2 AgileX workspace.

Active processing chain (nodes 1 and 3):

```text
node 1 detectors ---- MQTT ---- /node1/lidar_euclidean/objects --+
                                                                 +--> online_fusion_node.py
node 3 detectors ---- MQTT ---- /node3/lidar_euclidean/objects --+
                                                                 |
                                                    /mec/lidar_euclidean/objects
                                                                 |
                                                        MOTWithFeedback.py
                                                                 |
                                                    /mec/lidar_euclidean/tracked
```

* Inputs and fused objects use `autoware_perception_msgs/DynamicObjectWithFeatureArray`.
* Tracked output uses `autoware_perception_msgs/DynamicObjectArray` in frame `mec_1`.
* MQTT broker defaults to `indoormec-pc:1883` with client ID `mec1` (do not start a second instance with the same client ID).

### Perception-only startup (lab host)

Ensure the MQTT broker and the sensor/detector scripts on nodes 1 and 3 are running. In separate terminals on the lab host, source the lab's ROS 1 workspace:

```bash
export INDOOR_WS="$HOME/Documents/IndoorPerception"
cd "$INDOOR_WS"
export MEC_ID=1
source devel/setup.bash
```

Launch in order (one command per terminal):

```bash
# 1. Transforms, node TF relay, MQTT receiver, ROI marker, RViz
roslaunch transform_publisher_infra launch_mqtt.launch mec_id:=1 use_5g:=false

# 2. Fuse node 1 and node 3 detections into mec_1
python3 src/global_perception/online_fusion/online_fusion_node.py

# 3. Object tracking
python3 src/global_perception/online_fusion/MOTWithFeedback.py

# Optional: object visualization
roslaunch dynamic_object_visualization dynamic_object_visualizer.launch
```

*Note: Do not run `launch_fusion.sh` or `launch_fusion_offline.sh` wholesale—they also start unrelated bed-control and motion-planning nodes. For bag replay, use `launch_mqtt_offline.launch` instead of `launch_mqtt.launch`.*

### Quick data verification

```bash
rostopic hz /node1/lidar_euclidean/objects
rostopic hz /node3/lidar_euclidean/objects
rosrun tf tf_echo mec_1 ground_aligned_1
rosrun tf tf_echo mec_1 ground_aligned_3
rostopic echo -n 1 /mec/lidar_euclidean/tracked
```

## Node 3 HTTP helper (AgileX connection)

AgileX reads pedestrian detections via a lightweight, read-only HTTP helper (`scripts/lab_human_presence.py`) that subscribes directly to `/node3/lidar_euclidean/objects` on the ROS 1 lab host. This avoids adding ROS 1 or Autoware dependencies to the Jetson.

### 1. Deploy and run on the lab host

Copy the helper to the lab host:

```bash
scp scripts/lab_human_presence.py mvslab@192.168.50.84:/home/mvslab/Documents/IndoorPerception_AgileX/
```

In a terminal sourced with the lab's ROS 1 environment:

```bash
cd /home/mvslab/Documents/IndoorPerception_AgileX
python3 lab_human_presence.py --bind 192.168.50.84
```

* By default, any class-6 (pedestrian) detection in the full node 3 scene sets `human_present=true`.
* To restrict to a specific crossing region, pass `--roi XMIN YMIN XMAX YMAX` in metres (`ground_aligned_3` frame).

### 2. Connect from the AgileX app (Jetson)

Verify connectivity from the Jetson:

```bash
curl --max-time 2 '[http://192.168.50.84:8765/human-presence?request_id=manual-check](http://192.168.50.84:8765/human-presence?request_id=manual-check)'
```

In the AgileX app, open **Lab pedestrians**, enter `http://192.168.50.84:8765`, and click **Connect**.

Example response (`agilex.human_presence.v1`):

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

## Map calibration (aligning node 3 to an AgileX map)

To draw person markers and run pedestrian supervision on a map, fit the planar transform `map <- ground_aligned_3` (yaw + XY translation). A new map or moved sensor requires a new alignment.

### Option A: Automatic cloud alignment (recommended)

A static raw cloud capture from node 3 is tracked in the repo and can be aligned against any local AgileX map (as long as the sensor mount hasn't moved).

* **From the GUI:** Select your map, then click **Lab pedestrians → Generate map alignment**. Inspect the overlay with **Open alignment results**, then click **Load generated alignment**.
* **From the CLI:**
  ```bash
  ./scripts/align_pedestrians.sh --map generated/YOUR_SELECTED_MAP
  ```
  Outputs are written to a new folder under `config/pedestrian_alignments/` (ignored by Git). Inspect `alignment_overlay.png` and `registration_report.json`, then load `node3_alignment_candidate.json` in the app.

  *Dependencies: `python3-numpy`, `python3-scipy`, `python3-yaml`, `python3-matplotlib` (uses `.venv-mapping` if available, or set `ALIGNMENT_PYTHON=python3`). Use `--cloud NPZ --metadata JSON` to supply a fresh capture.*

### Option B: Manual point correspondences

Measure at least 3 non-collinear points (4–6 recommended) in both `ground_aligned_3` (from the **Lab pedestrians** card) and the AgileX map (hovering in the app viewer). Save them to a headerless CSV (`sensor_x,sensor_y,map_x,map_y`) and run:

```bash
python3 scripts/calibrate_pedestrians.py measured_points.csv node3_alignment.json \
  --map-name YOUR_SELECTED_MAP
```

The script fits a rigid 2D transform and rejects fits with individual residuals above `0.25 m` (configurable via `--max-error`).

### Verifying an alignment

Load the alignment file in **Lab pedestrians → Load map alignment…** and have a person walk along both map axes while the robot is stationary. Confirm the marker tracks the right side of the corridor and disappears on empty batches or disconnects. Once verified, click **Verify alignment…** while the session is stopped to unlock pedestrian protection for that map.

## Known ROS 1 perception limitations

If extending integration to the full fused/tracked `IndoorPerception` pipeline later, account for these current behaviours:

1. **Silent empty scenes:** `online_fusion_node.py` stops publishing when no objects are present; an explicit empty-scene heartbeat is required.
2. **Overwritten timestamps:** Fusion and tracking re-stamp messages at processing time, masking original LiDAR acquisition age.
3. **Partial sources:** The synchronizer can process `None` for a missing node without signalling degraded coverage.
4. **Cropped & filtered tracks:** `MOTWithFeedback.py` drops `y < 1` and `x` outside `[-1.5, 14]` in `mec_1`, and only keeps classes `0`, `1`, and `6`.
5. **Object-local velocities:** Tracked linear velocities are exported in the object's local frame (rotate by object yaw before transforming to `map`), and EKF covariance is not populated.
````[cite: 2, 5, 6, 7]