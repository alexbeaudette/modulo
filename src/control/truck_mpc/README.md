# truck_mpc

Truck-only MPC integrated into the same ROS interface as the former
`truck_controller` placeholder. The standalone controller supplied in
`truck_MPC` is now `truck_mpc/controller.py`; its numerical implementation is
unchanged. The core API is documented in [CORE_README.md](CORE_README.md).
Regression tests live at the workspace root in `tests/control/truck_mpc/`.
The ROS package metadata is the build entry point.

Build and run from the workspace root:

```bash
./scripts/build.sh sim
./launch_terminals.sh sim trailer:=false
./scripts/test_software.sh controller
```

`trailer:=false` also selects this controller automatically. Trailer driving
selects `truck_trailer_mpc`; incompatible explicit selections are rejected.
The straight-line publisher is a smoke test without obstacle checking.

## ROS interface

| Direction | Topic | Meaning |
|---|---|---|
| Input | `/planning/hybrid_astar/trajectory` | Latched `truck_hybrid_astar/Trajectory`: rear-axle pose, signed speed, tire angle and gear |
| Input | `/localization/kinematic_state` | `Odometry`: rear-axle pose and measured signed longitudinal speed |
| Input | `/vehicle/status/steering_status` | `SteeringReport`: measured front tire angle |
| Output | `/control/command/control_cmd` | `Control`: signed velocity setpoint and front tire angle |
| Output | `/control/predicted_path` | `Path`: the MPC's predicted rear-axle poses, for RViz; empty while not tracking |

The config selects `reference_format: hybrid_astar`. Bringup selects the legacy
`agilex` format and topic for `planner` and `straight_line_planner`. At each native
trajectory leg, motion waits for a measured stop and steering within
`presteer_tolerance_rad` (0.02 rad) of the first tire angle.

Trajectory and odometry must share a nonempty frame, normally `map`.
The adapter builds an `(N+1,4)` time-spaced horizon from the geometric path,
using measured speed, acceleration limits, and a braking envelope. Body heading
is preserved in reverse. Explicit zero-speed cusps divide direction segments;
the robot must stop before the next segment starts. Reversals without a stop
are rejected. Endpoints hold zero velocity until a changed mission arrives;
identical reference republishes do not restart the mission.

The MPC optimizes steering and acceleration. Its `result.speed` is
`measured_speed + dt * optimized_acceleration`, bounded by the speed limits.
The adapter compensates one step of the simulator's first-order speed loop
to realize that next-step speed, then clamps the velocity command. Sending
`result.speed` directly caused endpoint overshoot in the delayed plant.
`speed_time_constant_s: 0.1` matches the simulator; set it to zero for direct
next-speed commands. This speed-loop assumption must be checked on hardware.
The adapter passes
measured steering and acceleration estimated from successive speed samples
to the next solve, rather than assuming instantaneous actuator response.
It does not send an independent acceleration request to the robot.

## Pedestrian supervisor input

`pedestrian_safety_enabled` defaults to `false`. When enabled, the controller
requires fresh `std_msgs/String` decisions on `/safety/pedestrian/decision`:
`{"schema":"agilex.pedestrian_decision.v1","state":"SLOWING","speed_limit_mps":0.15,"stop_requested":false}`.
The speed limit is an unsigned magnitude for either driving direction. The
watchdog uses monotonic receipt time, with a default timeout of 0.3 s. Missing,
malformed or stale decisions command zero velocity and measured steering.

The speed cap retimes the MPC reference before solving and limits optimizer
speeds, retaining the actual initial measured speed when braking from above
the cap. The final velocity command also obeys the cap after speed-loop
compensation. A stop resets the solver while retaining the path, projection
and current gear segment; cusp advancement and presteering wait for release.
The supervisor owns obstacle checking and replanning. This adapter does not
infer clearance or resume from expired decisions.

## Limits and failure handling

`config/truck_mpc.param.yaml` sets a 0.65 m wheelbase, ±0.5 m/s speed,
±21° front steering, 1.18 rad/s steering rate, ±0.20 m/s² acceleration and a
0.05 s control period. The first three match the planner/simulator's shared
geometry and limits; raw CAN steering retains its existing calibration.
Weights retain the supplied core defaults. The 40-step horizon preserves
the core's original two seconds at the stack's 20 Hz rate. Actuator assumptions
still need qualification on the robot.

The [shared overspeed guard](../../../README.md#how-controllers-handle-overspeed)
reduces the speed target during a small overshoot. The MPC keeps the measured
initial speed in its prediction and ramps the reference down. The outgoing
velocity remains capped after actuator compensation.

Missing/stale inputs (0.5 s), invalid paths, frame mismatch, non-finite
feedback, excessive steering and unsuccessful solves produce zero
velocity with bounded steering. Localization jumps clear the optimizer and
projection and cause a stop for that control cycle. No collision checking or
trailer state is provided by this controller.

OSQP **1.x**, NumPy and SciPy are required in the Python environment used by
ROS. `scripts/install_deps.sh sim` handles dependencies. OSQP and SciPy can
also be installed with pip in a suitable environment; a virtual environment
must include ROS's system packages if used to run the node.

