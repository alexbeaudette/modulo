# truck_trailer_mpc

Truck-trailer MPC that jointly optimizes physical front steering and signed
truck rear-axle speed. The ROS adapter is in `truck_trailer_mpc/`; the controller
algorithm is in `truck_trailer_mpc/core/`. There is no nested Git
repository. Tests live at the workspace root in `tests/control/`.

## Build and run

From the workspace root; these scripts source ROS and the workspace:

```bash
./scripts/build.sh controller
./launch_terminals.sh sim trailer:=true controller:=truck_trailer_mpc
./scripts/test_software.sh controller
```

For the robot, use `./launch_terminals.sh robot trailer:=true`. To run only the controller
with its inputs supplied by other processes:

```bash
./scripts/run_component.sh control trailer:=true
```

## Interface

| Direction | Topic | Meaning |
|---|---|---|
| Input | `/planning/planner/trajectory` | Truck rear-axle poses and signed reference speeds |
| Input | `/planning/planner/trailer_path` | Corresponding trailer rear-axle poses |
| Input | `/localization/kinematic_state` | Truck rear-axle odometry |
| Input | `/vehicle/trailer_state` | Trailer pose or measured hitch angle |
| Input | `/vehicle/status/steering_status` | Measured front steering angle |
| Output | `/control/command/control_cmd` | Front steering and signed speed |
| Output | `/control/predicted_path` | Truck rear-axle poses over the MPC horizon (planned inputs rolled through the plant model), for RViz |

Planner references must have identical frames, timestamps, and point counts.
Both reference topics use transient-local durability. The adapter keeps the
last complete reference pair; live state inputs are timeout-checked.
The chassis and `agilex_sim` both accept the signed-speed command directly.
See [the shared interface](../../../docs/interfaces.md) for frames and units.

## Configuration and reference

- `config/truck_trailer_mpc.param.yaml`: ROS topics, input timeouts, and endpoint hold.
- `config/core/controller.yaml`: horizon, weights, input limits, and reference mode.
- `config/core/vehicle.yaml`: 0.65 m wheelbase, 0.28 m rearward hitch, 2.82 m trailer wheelbase.

State is `[X2, Y2, psi2, gamma]` at the trailer rear axle, with
`gamma = truck_yaw - trailer_yaw`. Inputs are `[delta, V1]`.
The stack uses a 40-step horizon at 0.05 s, ±0.5 m/s speed and ±21° steering.

`gamma_reference_mode: planned` uses the planner's truck and trailer headings.
The ROS adapter computes `wrap(truck_yaw - trailer_yaw)` per paired sample;
the core reads it at the trailer's path projection, clamped to `gamma_max_rad`.
For each horizon step, it reconstructs truck station from the paired poses
before advancing at the planned truck speed. Trailer position, heading, hitch
angle and speed references therefore describe the same point in the plan.
Physical steering feedforward comes from truck yaw per signed truck distance.
The alternative `lookahead` mode computes articulation
from a target ahead on the trailer path, using virtual path continuation
near the endpoint. Changing modes is a tuning decision.

In planned mode, the prediction is linearized stage by stage along a nonlinear
rollout of rate-limited nominal planned inputs from the current pose. This
preserves steering authority in the predicted future motion even at zero
measured speed, including a stopped cusp or a highly articulated reverse.
It does not force a nonzero speed or change the weights, horizon or bounds.
Steering command-rate constraints start at the last published steering command;
measured wheel angle is supplied separately. Anchoring the command rate to
lagged feedback instead would repeatedly delay a steering reversal.

The robot profile limits normal changes in signed speed to 0.20 m/s².
The adapter lowers the optimizer's speed ceiling as the trailer approaches
the end of each segment. Safety stops still command zero immediately.

Over each whole segment, `lock_speed_to_path_direction` constrains speed to the
segment's direction: the MPC never changes gear, the planner does. The
adapter's `stop_at_path_end` holds zero speed once the trailer reaches the
endpoint threshold (0.03 m along the endpoint tangent).
A different reference releases the hold. These checks do not establish
collision clearance.

The optional debug recorder records this stack's reference, measured state,
command and chassis mode. It is separate from the controller core and is not
started by the normal launch. Both simulation and hardware use `agilex_msgs`
interfaces and signed speed directly; no gear adapter is needed.
