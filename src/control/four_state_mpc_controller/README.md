# Autoware Four-State MPC Controller

> **agilex_stack note:** copied from `~/Alex` and renamed from `autoware_four_state_mpc_controller`. In this stack the controller publishes straight to `/control/command/control_cmd` in both modes: `agilex_sim` (`sim:=true`) takes the signed-speed command directly, like the robot, so the "Planning Simulator" adapter below is not used. Launch with `ros2 launch agilex_bringup agilex.launch.py` (see the top-level README).

ROS 2 adapter for a four-state truck-trailer MPC that jointly optimizes physical
truck steering and signed rear-axle speed:

```text
state = [X2, Y2, psi2, gamma]
gamma = psi1 - psi2
input = [delta, V1]
```

The controller uses the same Autoware vehicle geometry and lateral limits as the
imported lateral-only package: `L1=0.70 m`, `L1c=0.20 m`, `L2=2.75 m`, steering
limits of +/-25 degrees, a 30 degree/s steering-rate limit, `Ts=0.05 s`, and a
40-step horizon. The rearward hitch sign correction is retained.

## What Changed From the Lateral-Only Package

- The physical prediction remains `[X2,Y2,psi2,gamma]`, while the QP cost is
  the requested path-aligned error state `[e_y,e_psi,e_gamma]`. The optimized
  inputs remain `u=[delta,V1]`.
- The synchronized truck trajectory's pointwise signed velocities are carried
  into `PathReference.velocity` and sampled across the MPC horizon.
- Measured odometry speed is used for model linearization. The prior optimized
  speed is retained as the speed-rate anchor.
- `Control.lateral.steering_tire_angle` and `Control.longitudinal.velocity` both
  come from the MPC. Normal acceleration and jerk fields are left undefined;
  the stale-input safe command still publishes a defined braking acceleration.
- The solo longitudinal PID command is no longer a required controller input.

## Path-End Lookahead

The gamma reference always requests a target one effective lookahead distance
along the active segment. Near a forward terminal endpoint or reverse segment
start, the controller least-squares fits the path tail to a circle (with a
straight-line fallback) and evaluates a bounded constant-curvature continuation.
This prevents the gamma lookahead from collapsing at the end of the real path.

Defaults are `enable_virtual_lookahead=true`, a `4.0 m` fit window, and a
`1.0 1/m` continuation-curvature limit.

## Hitch-Angle Reference Modes

`gamma_reference_mode` (in `Four_State_MPC/configs/controller.yaml`) selects
where the hitch-angle reference `gamma_ref` comes from:

- `planned` (this stack's setting): the planner's own hitch angle, i.e. truck
  yaw minus trailer yaw of the published reference pair, at the trailer's
  projection on the path. The node computes it per point
  (`path_conversion.planned_hitch_angles`) and passes it as
  `PathReference.gamma`. With it the truck body follows the planned path as
  well as the trailer.
- `lookahead`: the gamma law, aiming the trailer at the path point one `Llook`
  (a distance, 1.0 m) ahead, virtually extended past the path end as above.

Both are clamped to `gamma_max_rad`. The prediction horizon is unchanged
(`N` = 40 steps of `Ts` = 0.05 s). The weights in `controller.yaml` were
re-tuned for `planned` (see the comment there for the offline closed-loop
evidence).

## Stopping at the End of a Path

Two settings stop the rig rocking back and forth at the end of a path while
it corrects a small sideways error:

- `lock_speed_to_path_direction` with `speed_direction_lock_distance_m`
  (`Four_State_MPC/configs/controller.yaml`: on, last 0.5 m; library default
  off): within that distance of the end of the active segment the speed bound
  follows the gear of the path, `V1` in `[0, V1_max]` forward and
  `[V1_min, 0]` in reverse. It is not applied over whole segments: at the
  start of a reverse leg the MPC sometimes needs a short forward move to
  recover an overshot hitch angle, and fully locked it stalled there instead.
- `stop_at_path_end` / `path_end_stop_distance_m` (`config/four_state_mpc.param.yaml`,
  on, 0.03 m): once the trailer rear axle is within that distance of the path
  end, measured along the path's end direction (a sideways offset does not
  count, an overshoot also stops), the node commands zero speed and holds
  the current steering. The hold lasts until a different reference arrives
  (different length or end points). The planner then publishes the next
  segment, checks the goal or replans. A new reference also restarts the
  nearest-point search from its first sample.

## Planning Simulator

autoware_simple_planning_simulator's trailer model is driven by acceleration
and a gear command, while this controller commands a signed speed (what
`canbridge` uses on the robot). With `simulation:=true` (passed from
`is_simulation` by `tier4_control_component.launch.xml`) the controller
publishes to `/control/four_state_mpc/control_cmd` and
`four_state_mpc_sim_command_adapter` converts it into
`/control/command/control_cmd` (acceleration from the speed error) and
`/control/command/gear_cmd`. The real robot launch is unchanged.

## Autoware Integration Preserved

- Truck `Trajectory` and trailer `Path` references are committed only as an
  exact frame/stamp/point-count pair. A half-arrived replanning update never
  displaces the last valid pair.
- Reference subscriptions use transient-local durability and committed
  references do not expire. Odometry, trailer state, and steering remain live,
  timeout-checked inputs.
- Full trailer rear-axle pose is preferred. Hitch-angle reconstruction remains
  available when only articulation is reported.
- The launch file keeps the single-thread BLAS environment settings and the
  existing trailer-aware control-command mux.
- Diagnostics and the debug plot recorder remain outside the controller core.

Default reference/output topics are under `/control/four_state_mpc/`; see
`config/four_state_mpc.param.yaml` for the complete interface.

The diagnostic array keeps the original first 17 values and appends measured
and optimized `V1`, in that order.

## Configuration

The vendored controller defaults live in `Four_State_MPC/configs/`.
Velocity-specific defaults are signed bounds of `-0.5..0.5 m/s`, a
`0.5 m/s^2` rate limit, and two-input `R`/`P` matrices.

The `V1` bounds are deliberately equal to the vehicle interface's own cap
(`canbridge.py` `MAX_SPEED_MPS`). Because this controller optimizes steering and
speed jointly, a chassis clamp below the MPC's `V1` bound would leave the
steering half of the solution optimal for a speed the robot never executes, so
raise or lower the two together.

## Build and Launch

```bash
colcon build --packages-select four_state_mpc_controller
ros2 launch four_state_mpc_controller four_state_mpc_controller.launch.xml
```
