# lab_T_map_oct_21  (2026-10-21, default map)

The lab T junction, made with `./scripts/map.sh` from the 2026-10-21 recording
(LiDAR, IMU and wheel speed fused; planar, no loop closure). The map origin is
the truck rear axle at the start of that recording.

- **Bottom of the T:** the corridor west of the junction (x -2.4 to 5,
  y -1.9 to 1.2). A rig facing the junction fits with the truck at x 3.2;
  facing away, with the trailer axle at x 3.2 or more.
- **Left / right arms:** the north (y > 2.4) and south (y < -1.9) parts of
  the corridor across the junction (x 5 to 9.3).

| File | Used by |
|---|---|
| `pointcloud_map.pcd` | localization (2D, walls 0.25-1.5 m above the floor) and the map view |
| `lanelet2_map.osm` | planners: one `parking_lot` polygon over the floor, 0.20 m inside the walls |
| `display_mask.npz` | the app, to crop the map view |
| `map_metadata.yaml` | `localization_mode: 2d`; mapping sources and settings |
| `preview.png` | the floor (green) over the walls |

One manual correction: a short wall spur at the inside corner near
(5.2, -1.5), not present in the lab, was removed from the walls and the floor.

The V5 planner uses its package parameters here
(`src/planning/truck_trailer_hybrid_astar/planner/config/v5_planner.param.yaml`).
