# truck_lqr

Independent Python/ROS 2 two-input LQR for the Hunter truck rear axle. This
folder contains its mathematics and the common execution/ROS transport used
by `truck_trailer_lqr`; neither package imports the thesis folders or an MPC
optimizer. The user can select `truck_lqr` in stack bringup/session management.

Build and launch from this AgileX workspace on the ROS machine:

```bash
rosdep install --from-paths src --ignore-src -r -y
./scripts/build.sh controller
source "install/$ROS_DISTRO/local_setup.bash"
# For the legacy AgileX planner trajectory (default):
ros2 run truck_lqr truck_lqr --ros-args --params-file \
  "$(ros2 pkg prefix truck_lqr)/share/truck_lqr/config/truck_lqr.param.yaml"
# Native truck Hybrid A* has a different message type:
ros2 run truck_lqr truck_lqr --ros-args \
  -p reference_format:=hybrid_astar \
  -p reference_trajectory_topic:=/planning/hybrid_astar/trajectory
```

Run only the selected controller publisher. Existing vehicle command
arbitration and autonomous inhibit remain in force. The controller receives
rear-axle odometry (`map`, child `base_link`) and measured front tire angle;
it publishes signed velocity and physical front steering on
`/control/command/control_cmd`. Acceleration is not marked defined. References
are latched; feedback must arrive within 0.5 seconds. Missing/nonfinite
feedback, mismatched frames, malformed paths, controller exceptions and
localization jumps command zero speed. Localization jumps invalidate progress
and require a newly published reference. An empty predicted path clears a
previous controller's display; LQR does not claim an optimized prediction.

The bicycle model is `xdot=V1*cos(psi1)`, `ydot=V1*sin(psi1)`,
`psi1dot=V1*tan(delta_f)/L1`, with `L1=0.65 m`. In the moving reference body
frame, errors are `[es,ey,epsi]` and corrections are `[DeltaV1,DeltaDelta_f]`.
For a curved trim with `omega=V1*tan(delta_ref)/L1`:

```text
A = [[0, omega, 0], [-omega, 0, V1], [0, 0, 0]]
B = [[1, 0], [0, 0], [tan(delta_ref)/L1, V1*sec(delta_ref)^2/L1]]
u = [V1_ref, delta_ref] - K*e
```

Exact zero-order hold and SciPy's discrete Riccati solver calculate gains in
both signed directions. Initial explicit `Q=diag(1,1.4,0.18)` and
`R=diag(1,4)` reuse the thesis longitudinal/lateral/heading/input settings
with the truck-only articulation state removed; they have not been tuned for
Hunter hardware. A signed 0.05 m/s modeling floor avoids the zero-speed
controllability singularity, without imposing a minimum commanded speed.
Curved AgileX references derive nominal steering from truck body-heading
change per signed truck arc distance because the legacy message publisher
leaves its steering field unset. Native Hybrid A* steering is retained.

The execution layer splits moving legs at explicit zero-speed points and
rejects reversals without a stop. A virtual reference advances independently
of nearest-point projection, so the longitudinal error actually affects the
speed input. An explicit governor lowers the nominal speed target by
`1/(1+1.4*ey^2+0.18*epsi^2)` when tracking is difficult. This is separate from
the LQR law. Physical deceleration is bounded from measured velocity, so the
command may temporarily exceed a newly reduced governor target. Commands
are bounded to 0.5 m/s, 21 degrees, 0.5 m/s² per measured-velocity step and
1.18 rad/s per measured-steering step at 20 Hz. Emergency/endpoint stopping
commands zero velocity immediately; the chassis speed loop supplies the
physical deceleration.

At leg starts it holds zero speed until feedback confirms standstill and
presteering; steering changes remain bounded from measured steering. At a
cusp it verifies the measured stop before selecting the opposite direction.
At the final rear-axle position it holds zero until a different mission
arrives; identical latched retransmissions do not restart the mission. Body
heading remains body heading in reverse. These are geometric tracking
references, not time-scheduled trajectories.

Tests under `tests/control/truck_lqr` verify model derivatives, Riccati
residuals/stability, signed curved feedforward, delayed-actuator tracking in
both directions, stops/cusps, bounds and replacement/reset behavior. ROS
adapter checks require `rclpy` and built messages and skip on this Windows
host. Run them on the ROS machine after sourcing the workspace:

```bash
python3 -m pytest tests/control/truck_lqr -q
```

This is a new controller option for simulation and supervised commissioning.
Offline kinematic checks are not ROS transport or physical robot validation.
