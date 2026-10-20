# agilex_description

The AgileX Hunter 2.0 and the trailer as a URDF, for display in RViz only (no
collision or inertia). `agilex_bringup`'s visualization component loads it with
`robot_state_publisher`; its viz node drives the joints:

| Joint | Value |
|---|---|
| `front_left_steer`, `front_right_steer` | Ackermann tire angles from `/vehicle/status/steering_status` |
| `*_wheel_spin` | wheel rotation integrated from `/localization/kinematic_state` |
| `hitch` | `/vehicle/trailer_state` hitch angle (truck yaw − trailer yaw) |

```bash
xacro urdf/agilex.urdf.xacro trailer:=true            # truck + trailer
xacro urdf/agilex.urdf.xacro trailer:=true static:=true  # all joints fixed (goal preview)
```

`base_link` is the truck rear-axle centre on the ground. The wheelbase, hitch
offset and trailer dimensions match the planner/MPC/simulator configuration;
`tests/test_workflows.py` checks them. The chassis mesh is stretched 7.5 %
lengthwise about the rear axle so its wheel arches sit on the stack's 0.65 m
wheelbase (the stock Hunter 2.0 is 0.65 m). The trailer is built from primitives.

The Hunter meshes (`meshes/hunter/*.dae`) come from Ben Schnapp's Autoware
simulation (`electrans_robot_vehicle_description`), which copied them from a
`hunter_description` package. Their original license is not recorded; check it
before redistributing the meshes outside the lab.
