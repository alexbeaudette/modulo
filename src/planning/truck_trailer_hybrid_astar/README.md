# Truck-trailer Hybrid A* (V5)

This folder owns the complete V5 truck-trailer planner:

- `planner/`: ROS nodes, vehicle/map adapters, configuration and tests. The ROS
  package remains `planner`; its main executable is `v5_planner`. The empty
  planner template and straight-line smoke test live with these adapters.
- `planner_core/`: ROS-independent V5 algorithms. The ROS/Python package remains
  `planner_core`. Its vendored Python source is unchanged; see
  [VENDORED.md](planner_core/VENDORED.md) for provenance and update instructions.

Keeping the two ROS packages here preserves the upstream import boundary while
presenting one planner folder. Colcon discovers both packages recursively.

From the workspace root:

```bash
./scripts/build.sh sim
./launch.sh sim                         # trailer enabled, V5 selected automatically
./scripts/test_software.sh planner
```

Goals specify the **trailer rear axle**. Truck-only rear-axle planning lives in
`../hybrid_astar_truck_planner/`.
