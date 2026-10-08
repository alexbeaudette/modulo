# tractor_trailer_rl_lab_parking_map  (2026-10-06)

The lab map (`tractor_trailer_rl_lab_map`) with the lanelet replaced by **one
`parking_lot` polygon over the real free floor**, for the `v5_planner`. Same
point cloud, projector and localization settings; only `lanelet2_map.osm`
differs.

The old lanelet was a 2.8 m wide lane drawn inside the corridor; the planner
treats only the lanelet as drivable, so the corner was tighter than the lab.
This map gives the planner the floor between the walls instead: 105 m² against
the lanelet's 52.5 m².

## How it was made

`make_parking_map.py` (run with the workspace sourced):

```bash
python3 make_parking_map.py ~/Alex/maps/tractor_trailer_rl_lab_map <out_dir> 0.20 2.5
```

- **Floor:** cells at least 0.20 m from every point-cloud wall point (points
  above the floor level).
- **Bounded region:** only floor within 2.5 m of the old lanelet counts. The
  scan has openings (the west end, the top of the north corridor), and
  unscanned space beyond them has no points, so it would otherwise look like
  floor.
- **Start-connected:** only floor connected to the map origin (the recorded
  start pose) is kept.
- **Output:** the outer boundary becomes the `parking_lot`, and enclosed
  objects become `obstacle` polygons (one, right of the corner).

Check `preview.png` before driving. Two edge patches, bottom-left (x < −1.6,
y < −2.5) and bottom-centre around x 2.5–4, may be unscanned space rather than
floor; none of the missions below use them.

## Planner settings for this map

`v5_planner.param.yaml` here is the package default with
`collision_margin: 0.35` (body clearance, added to the 0.20 m already inside
the walls) and `default_arrival_direction: forward` (goals in the corridor are
driven into, not backed into).

```bash
MAP_PATH=$HOME/Alex/maps/tractor_trailer_rl_lab_parking_map \
  ./src/launcher/start_robot.sh sim:=true planner:=v5_planner \
  planner_param_file:=$HOME/Alex/maps/tractor_trailer_rl_lab_parking_map/v5_planner.param.yaml
```

## Corner test (Autoware planning simulator, 2026-10-06)

Mission: start at the origin facing +x, trailer goal (3.5, 7.0) facing north.

| Map, planner clearance | Plan | Result with the current MPC |
|---|---|---|
| lanelet, 0.10 m | 1 forward segment, 14 s | truck hit the inner corner, stalled 1.66 m short |
| lanelet, 0.25 m | 1 forward segment, 6 s | wall contact, stalled in the corner |
| **this map, 0.35 m** | 1 forward segment, 6 s | **no contact; ended 0.29 m / 6.3° from the goal** |

With the controller's end stop and the planner's replanning (2026-10-07,
`replan_on_goal_miss: true`): the first pass ended 0.27 m / 6.0 deg off, then
two replans parked the trailer 0.02 m / 1.4 deg from the goal, no contact
(`~/v5_sim_gifs/lab_parking_region_end_stop_and_replan.gif`). Each correction
replan took V5 about 55 s.

Plan quality on this map is not monotonic in the margin: 0.25 m and 0.45 m
gave forward/reverse shuffles after 75 s, while 0.10 m and 0.35 m gave a single
forward pass in about 6 s.
