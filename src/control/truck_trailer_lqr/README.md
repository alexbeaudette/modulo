# truck_trailer_lqr

Self-contained Python rear-hitch truck-trailer LQR for this AgileX checkout.
Select the exact controller name `truck_trailer_lqr` with a trailer-aware
planner. It publishes signed truck rear-axle velocity and physical front tire
steering on `/control/command/control_cmd`. Negative velocity means reverse;
the stack does not expose a gear command.

The local `truck_lqr` package supplies common ROS transport, the speed governor,
reference progression and stop/reverse execution. This package supplies its own
four-state articulated kinematics and controller. Neither package imports the
thesis `LQR/`, `FourStateMPC`, or the MPC numerical implementation. Copying this
AgileX checkout to the ROS machine is sufficient.

## Robot model and feedback

The explicit profile is truck wheelbase **0.65 m**, hitch **0.28 m behind** the
truck rear axle, and hitch-to-trailer axle **2.75 m**. These values agree with
`docs/interfaces.md` and the simulator. They are deliberately different from
the thesis CarSim vehicle. Articulation is `gamma = psi1 - psi2`.

With `h` the positive rearward hitch distance, physical steering `delta` and
signed truck speed `v`:

```text
k = tan(delta)/L1
v2 = v * (cos(gamma) + h*k*sin(gamma))
psi2_dot = v/L2 * (sin(gamma) - h*k*cos(gamma))
gamma_dot = v*k - psi2_dot
X2_dot = v2*cos(psi2), Y2_dot = v2*sin(psi2)
```

The feedback state contains trailer-frame longitudinal/lateral errors, trailer
heading error and error from the **planned articulation**, not from zero:
`[es, ey, wrap(psi2-psi2_ref), wrap(gamma-gamma_ref)]`. Inputs are speed and
steering corrections to the current reference. The continuous Jacobian retains
nonzero steering/articulation terms and the rotating reference frame's yaw rate.
Exact zero-order hold and SciPy's discrete Riccati solver calculate the gain.
The model also supports transient articulation; it does not assume a constant
radius or equilibrium articulation to construct feedback.

Initial development weights are `Q=diag(1,1.4,0.18,2.2)` and `R=diag(1,4)`.
They preserve the thesis two-input design's initial weights; these are **not
Hunter hardware tuning results**. The moving gain calculation uses a 0.05 m/s
design-speed floor, while the execution supervisor can command exactly zero.

The governor slows for lateral, heading and articulation errors using the
lateral quadratic cost. Along-reference error enters the LQR speed channel.
Trailer station advance uses the model's trailer speed, not truck speed.
The common supervisor handles presteering while stopped, bounded acceleration,
deceleration to segment ends and measured-stop confirmation before changing
direction. There is no CarSim-specific 0.1 m/s command floor.

## References and feedback

The planner must supply its ordinary point-for-point paired messages:

* `/planning/planner/trajectory`: truck rear-axle poses and signed truck speed.
* `/planning/planner/trailer_path`: trailer rear-axle poses and body yaw.

The pair requires the same frame, exact stamp and point count. An incomplete
update keeps the preceding complete reference. A matched but invalid reference
commands a stop. Pose pairs must close under the configured rearward hitch
geometry within 1 mm; a planner configured for a different vehicle is rejected.
The legacy planner leaves its steering field at its default, so physical
steering feedforward is recovered from truck body-heading change per **signed
truck rear-axle distance** within each leg. Reverse body headings are retained.

Current truck pose comes from `map`-frame rear-axle odometry (`base_link`), and
`/vehicle/trailer_state.hitch_angle` supplies articulation. Trailer position is
reconstructed using the rearward hitch. Pose, steering and hitch feedback have
the configured 0.5 s watchdog. Missing/nonfinite inputs, frame mismatch, a pose
jump or a controller failure produce zero-speed commands. Invalid articulation
outside the existing stack's +/-80 degree physical bound is rejected, as are
planned articulations beyond that bound. Steering holds its measured value at a
stop. No optimized predicted path is published; the shared adapter clears the
previous controller's visualization.

Defaults are 20 Hz, speed +/-0.5 m/s, steering +/-25 degrees and steering rate
1.18 rad/s, matching the stack's control envelope. The additional explicit
development acceleration bound is 0.5 m/s2. All resolved settings are visible
in `config/truck_trailer_lqr.param.yaml`.

## Build and test on the ROS machine

From the AgileX root, use the stack's documented dependency and build setup:

```bash
./scripts/install_deps.sh sim
./scripts/build.sh controller
source install/$ROS_DISTRO/local_setup.bash
```

Run only one controller publisher at a time, normally through bringup/session
selection instead of launching an extra node into an existing session. For
an initial simulation smoke test after building the simulation profile:

```bash
./scripts/build.sh sim
./launch_terminals.sh sim trailer:=true controller:=truck_trailer_lqr planner:=straight_line_planner
```

For software checks after building the control packages:

```bash
./scripts/test_software.sh controller
```

Tests include independent rear-hitch rigid-body velocity checks, finite
difference Jacobians at forward/reverse straight/curved/transient trims,
discrete closed-loop stability, exact-trim commands, nonlinear straight/curve
recovery, paired-reference identity/geometry and shared stop/reverse execution.
The nonlinear tests use the kinematic model with instantaneous inputs; they
do not validate CAN latency, tire slip or hitch-estimator noise. Additional
closed-loop checks use `agilex_sim`'s independent model with measured steering
delay/lag and speed lag: 3 m straight/curved legs from a 2 cm lateral offset,
12 m straight/curved legs from a 20 cm offset, both signed directions, and a
complete forward/reverse straight cusp. These simulated constant-radius curves
start at their feasible equilibrium articulation, rather than assuming zero.

Short references do not guarantee endpoint capture from larger initial error.
A 3 m straight leg from a 20 cm lateral offset left approximately 19 cm final
trailer-position error forward and 18 cm reverse. These cases remain explicit
noncompletion regressions: execution stops with `endpoint_deviation`, holds
zero speed and requires a new reference/replan, without declaring completion
or advancing to another leg. The same short-reference hold is checked on both
curvature signs. Weights and endpoint tolerances have not been changed to hide
the residual error. The longer-reference tests verify recovery while sufficient
path remains; they do not supply a general parking policy.

ROS execution and hardware maneuvers remain to test on the ROS machine.

## Provenance

The copied two-input LQR design structure originates in
`C:/Research/Truck_Trailer_Workspace/LQR/two_input_lqr.py`, whose SHA256 at copy
time was `1DD5D4A2654F9B620FD881E5AD285F3320C6BD48F58FFA1675492783CFA4D2DE`.
That source folder has no Git metadata. The source's straight-line front-hitch
model is extended here with the independently derived rearward-hitch and
moving curved-reference equations above. The source files and CarSim outputs
are unchanged. Robot rearward-hitch equivalence is checked independently of
the existing MPC implementation; no MPC optimizer or gain is reused.
