# truck-mpc

A standalone low-speed truck MPC using NumPy, SciPy and OSQP. It tracks position,
body heading and signed velocity with physical front steering and acceleration.
No MATLAB, ROS, trailer model, path generator or plotting dependencies.

## Build and checks

Use the workspace scripts from the repository root:

```sh
./scripts/build.sh controller
./scripts/test_software.sh controller
```

The ROS adapter is `truck_mpc/node.py`; the standalone algorithm is
`truck_mpc/controller.py`. Runtime dependencies are NumPy, SciPy and OSQP 1.x.
Tests live in `tests/control/truck_mpc/` at the workspace root.

## Interface

```python
import numpy as np
from truck_mpc import MPCConfig, TruckMPC

config = MPCConfig(wheelbase=2.95)  # example only: set your actual truck wheelbase
controller = TruckMPC(config)
state = np.array([0.0, 0.0, 0.0, 0.0])
previous_control = np.array([0.0, 0.0])  # last applied [front steering, acceleration]
times = np.arange(config.horizon + 1) * config.dt
reference = np.column_stack((times, np.zeros_like(times),
                             np.zeros_like(times), np.ones_like(times)))
result = controller.step(state, reference, previous_control)
# result.steering: front-wheel angle [rad]
# result.acceleration: signed longitudinal acceleration [m/s^2]
# result.speed: next-step signed speed setpoint [m/s]
# result.success and result.status must be monitored by the caller
```

State is `[x, y, yaw, v]` at the truck REAR AXLE. Position is in metres, yaw and
steering in radians, time in seconds. Yaw zero points along +x; positive yaw and
steering turn counterclockwise in forward motion. Positive speed is forward,
negative speed reverse. Heading is the truck's body orientation in both gears.

`reference` has shape `(horizon + 1, 4)` and contains current and future desired
states spaced by `dt`. Supply a physically feasible, time-indexed trajectory,
including speed ramps to stop. Do not use raw path samples spaced by distance.
The caller selects the current reference window, handles localization and
direction/gear changes, and calls the controller at the configured sample rate.
Use `reset()` when starting a new mission or resetting localization.

Apply steering and acceleration if the vehicle accepts acceleration. If it
accepts a velocity command, use `result.speed` with an existing lower-level speed
controller; do not apply both velocity and acceleration as independent commands.
Pass the last actually applied steering/acceleration into the next call, and
measure speed again. Velocity tracking through a separate actuator loop needs
validation for that loop's lag and limits.

## Model and scope

The bicycle model is `xdot=v*cos(yaw)`, `ydot=v*sin(yaw)`,
`yawdot=v*tan(steering)/wheelbase`, `vdot=acceleration`. Forward Euler is used for
discretization. Each update rolls out a nominal trajectory and linearizes at
each horizon stage, then solves one sparse convex QP. This is local LTV MPC,
not a globally converged nonlinear optimizer. Heading references are unwrapped
and aligned with the measured heading before optimization.

Hard constraints cover steering angle, steering rate, acceleration and predicted
signed speed. Weights and limits are explicit in `MPCConfig`; starting defaults
are for low-speed simulation and require vehicle-specific qualification.
There are no tire dynamics, obstacle constraints, gear interlocks, acceleration
jerk limits or collision-avoidance guarantees. At zero speed steering cannot
change heading until motion resumes. Large heading errors can defeat the local
linear approximation.

On successful solves, `predicted_states` is the linearized QP prediction;
fallback predictions use the nonlinear Euler model. Use `propagate` on returned
controls when you need a model rollout. Neither prediction establishes collision
clearance for a real vehicle.

Only a successful OSQP status with finite, constraint-checked output is accepted.
Solver failure returns a flagged fallback that holds steering and brakes toward
zero within configured bounds. This preserves input limits; it does not prove
collision-free stopping. Invalid caller inputs raise `ValueError` instead of
being silently replaced. Follow OSQP's documented [Python interface](https://osqp.org/docs/interfaces/python.html)
and [status definitions](https://osqp.org/docs/interfaces/status_values.html).

