# Live pedestrian runtime

Pedestrian supervision supports both truck-only and attached truck-and-trailer operation, independently of controller choice.

* **Supported controllers:** `truck_mpc`, `truck_lqr`, `truck_trailer_mpc`, `truck_trailer_lqr`, `thesis_lqr`, `thesis_baseline_mpc`, and `thesis_new_mpc`.
* **Supported planners:** Truck Hybrid A*, Python V5, and C++ V5 (default for trailer sessions). Other planners fail preflight.

## Activation and engagement

Pedestrian protection is optional in both Robot and Simulation modes. When disabled (or launched with `pedestrian_config:=disabled`), detections are display-only and ordinary feedback watchdogs and collision checks apply.

When enabled:
* Configure protection while the session is stopped; connecting the detection display alone does not enable it.
* The session-owned `/vehicle/auto_inhibit` heartbeat remains asserted until a valid supervisor heartbeat reports fresh source and state feedback for the selected map and trailer mode.
* Each controller independently enforces a `0.3 s` decision watchdog (including a final check right before publishing a command).
* Any supervisor fault, missing heartbeat, or expired status holds the vehicle.

## Observation and geometry contracts

`pedestrian_source.py` polls the lab node 3 HTTP helper independently of Qt (20 Hz / `0.05 s` interval, `150 ms` socket timeout, `50 ms` retry, HTTP/1.1 keep-alive with HTTP/1.0 fallback). It validates request nonces, request age, increasing sequence numbers, exact map match, source frame, and alignment file hashes.

* **Freshness & restarts:** Repeated batches cannot extend the `0.5 s` age limit, and invalid payloads revoke the batch immediately. Restarting the lab helper creates a new source session; restart the managed robot session or click **Reset source** while stopped to acknowledge it.
* **Classification:** The lab helper filters `/node3/lidar_euclidean/objects` to semantic type `6` (pedestrians) before serving the HTTP `pedestrians` array.
* **Person footprint:** Each detected person is represented as a **circle of radius `0.30 m`** (`0.60 m` diameter) centred on the reported map position (`policy.person_radius_m`, defaulting to `0.30 m`). Legacy fallback/extent fields are still loadable for compatibility but do not enlarge the circle.
* **Body clearance:** Coordinated launch resolves body clearance from the active planner's `collision_margin` (default `0.10 m`). Execution checks exact circle-to-swept-oriented-rectangle intersections in each body's local frame (avoiding oversized map-aligned AABB corners). Replanning rasterizes each disk into up to 16 thin enclosing strips through the existing box protocol.
* **Trailer operation:** Requires fresh stamped hitch feedback and synchronized truck/trailer references (matching frame, stamp, and point count). Both bodies are swept separately using Hunter's geometry (`0.65 m` truck wheelbase, `0.28 m` rearward hitch, `2.75 m` trailer wheelbase).
* **Swept forecasts:** Cover forward and reverse motion, reaction plus braking distance, and reachable travel at reduced speed. There is no isotropic walking-radius expansion—a person whose circle does not intersect the route does not slow or hold the vehicle.

## Controller and planner behaviour

`agilex_safety` owns the shared decision/watchdog contract; the supervisor has no controller-specific imports.

* **Slowing & stopping:** An occupied upcoming route caps speed to `approach_fraction` (`0.5` by default), while the distance-based braking envelope imposes lower limits or a stop as needed. Holds freeze path progress, gear/cusp/presteer state, and hold measured steering while keeping controller history consistent with the applied command.
* **Detours:** Protected planners suppress ordinary stall recovery, goal-miss recovery, and segment handoffs during yields (Truck Hybrid A* also disables reduced-margin fallback). After reaching measured rest and waiting the configured delay, the supervisor issues a bounded detour generation. Planners copy their static map, overlay the person strips, and replan from measured state to the unchanged goal.
* **Automatic recovery:** No manual operator release is required after a yield (`operator_release_required` is always `false`; `/safety/pedestrian/release` is kept only for legacy compatibility). After stopping, the vehicle resumes automatically once it has reached measured rest and the continuing (or replacement) route remains clear in fresh observations for `clear_hold_s`.

*Note: Empty snapshots are treated as current scene observations, not certified free space (`qualified_clear=false`), because the HTTP feed does not provide verified coverage or true sensor acquisition age.*

## Configuring and running an experiment

1. Copy `src/bringup/agilex_bringup/config/pedestrian.example.json` and bind it to the target map, sensor URL, and alignment file (with SHA-256 hashes of both the map and alignment bytes).
2. Set explicit policy bounds (braking, reaction, stopping margin, tracking allowance) and `deployment` (`simulation` or `robot_experiment`).
3. Ensure the alignment file has `physical_validation: verified`.
4. Build and launch:
   ```bash
   ./scripts/build.sh sim
   ./launch.sh
   ```
5. Select your trailer mode, planner, and controller, enable protection in **Lab pedestrians**, then **Start** and **Engage**.

For direct launches, pass `pedestrian_config:=/absolute/path/to/config.json` (or set `AGILEX_PEDESTRIAN_CONFIG`).

## Saved alignments and verification

When loading an alignment for a local map, the app saves a copy to `<map folder>/pedestrian_alignment.json` and restores it automatically whenever that map is selected.

To mark a candidate alignment as verified after checking live person positions in the lab:
1. Stop the active session.
2. In **Lab pedestrians**, click **Verify alignment…** and confirm.
3. This writes `physical_validation: verified`, a UTC timestamp, and the map hash to the map's saved alignment copy (leaving the original candidate export untouched).
4. Reconfigure protection to bind the experiment profile to the updated alignment hash.

## Default robot draft assumptions

The supplied robot draft uses `0.5 m/s²` braking (matching Truck MPC's acceleration limit), `0.5 s` reaction allowance, `0.5 s` acquisition-age assumption, `0.20 m` stopping margin, and `0.15 m` tracking allowance (yielding a `0.70 m` stopping envelope at `0.5 m/s`). These are experimental assumptions rather than measured physical braking guarantees—validate braking distance, latency, and detection coverage on hardware before relying on them.

## Relevant test suites

Run these in an isolated ROS domain after rebuilding:
* `tests/test_pedestrian_trailer.py`
* `tests/test_pedestrian_all_controllers_ros.py`
* `tests/test_pedestrian_trailer_planners_ros.py`
* `tests/test_pedestrian_trailer_detour.py`
* `tests/test_pedestrian_ros_chain.py`