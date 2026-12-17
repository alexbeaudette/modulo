# Thesis controllers

This package contains the standalone Python implementations of the three
thesis controllers under `thesis_controllers/core/`. It follows the existing
truck-trailer MPC structure, with controller mathematics in a local `core`
subpackage and stack integration in `node.py`.

| Selection/executable | Local implementation | Robot configuration |
|---|---|---|
| `thesis_lqr` | `core.lqr.ArticulatedLQRController` | Two-input moving-frame ZOH/DARE LQR, planned articulation and physical steering, tracking-dependent reference governor |
| `thesis_baseline_mpc` | `core.mpc.ErrorStateV1MpcController` | Original weights, planned articulation and steering, adaptive speed |
| `thesis_new_mpc` | `core.mpc.ExperimentalKinematicMpc` | Stagewise RK4 MPC with bounded nonlinear feasibility correction, planned articulation, lateral multiplier 2, longitudinal weight 400, adaptive speed disabled |

The local cores use NumPy, SciPy and OSQP; the robot stagewise profile also
uses quadprog. They can be imported and
called directly from Python independently of ROS. Their source provenance is
recorded in `thesis_controllers/core/ORIGIN.json`. The numerical profiles and
constructor settings from simulation campaign `20261112T044131_308987Z` are
recorded in `config/simulation_profiles.json`.

```python
from thesis_controllers.core.lqr import ArticulatedLQRController
from thesis_controllers.core.mpc import (
    ErrorStateV1MpcController,
    ExperimentalKinematicMpc,
    FourStateMpcConfig,
    Geometry,
    PathReference,
)
```

## Build and selection

The AgileX checkout contains the controller source required for deployment.
Use the normal stack dependency installation and build workflow.

```bash
./scripts/install_deps.sh sim
./scripts/build.sh controller
./launch_terminals.sh sim trailer:=true controller:=thesis_lqr planner:=straight_line_planner
./launch_terminals.sh sim trailer:=true controller:=thesis_baseline_mpc
./launch_terminals.sh sim trailer:=true controller:=thesis_new_mpc
```

The app/RViz trailer-controller menus expose the same three options.
Robot operation uses the existing Start/Engage/Disengage/Stop workflow.

## Robot profile and reference contract

`config/thesis_controllers.param.yaml` defines the robot profile.

* Measured Hunter geometry is `L1=0.65 m`, signed `L1c=-0.28 m`, `L2=2.82 m`.
  Negative L1c expresses the measured rearward hitch in the controller equations.
  December 2 tape measurements give 3.28 m from hitch pivot to rearmost body,
  minus 0.46 m rear overhang, for the 2.82 m axle distance. Deployed planner,
  controller, perception, simulator and display profiles use these dimensions.
  Standalone numerical test configurations may supply historical geometry
  explicitly; use the robot parameter files for deployment.
* LQR and baseline MPC use a 50 ms period. Stagewise MPC retains 100 ms after
  the approximately 70 ms computations observed in the earlier recordings. Its
  40-stage horizon therefore covers 4 s at the robot's low speed; baseline MPC
  retains 40 stages over 2 s. LQR gains are calculated
  for the selected period and geometry with `Q=diag(1,1.4,0.18,2.2)`,
  `R=diag(1,4)` and a 0.1 m/s moving-gain floor.
* The robot speed cap is 0.5 m/s, steering limit 21 degrees, steering rate
  20 degrees/s and articulation guard 80 degrees. Crossing V5's normal
  planning bound of 68.75 degrees during tracking no longer triggers a stop.
* The deployed profiles use 0.20 m/s² for normal starts and braking in either
  gear. A full ramp from rest to 0.30 m/s takes at least 1.5 s. The follower
  slows before each stop using measured path progress and allows for the
  speed actuator's estimated 0.1 s response time. The last few centimetres
  use a low approach speed until the position check commands zero.
  Safety holds and stale inputs still command zero immediately.

### Measured overspeed

The GUI speed limit caps commands in both directions. For all three controllers,
as soon as measured speed exceeds the limit during tracking, the follower
reduces the speed target by the measured excess
and prevents an increase above the previous command. It retains the current
segment and reference progress. The usual acceleration and pedestrian limits
still apply. The numerical controllers receive the original measured speed.

LQR, baseline MPC and stagewise MPC all allow 0.02 m/s of measured overshoot
before starting the 0.20 s stop timer. Returning within that tolerance
resets the timer. If the timer expires, the follower commands zero.

All three controllers command zero immediately for an excursion beyond the
smaller of 0.04 m/s or 15% above the selected limit, above 0.50 m/s, or for
an overshoot when the previous command was zero or unavailable. At a 0.30 m/s
setting, all three correct above 0.30 m/s, continue tracking through 0.32 m/s,
time excursions above 0.32 m/s and stop immediately above 0.34 m/s.

During `overspeed_stop` the follower holds zero until the measured speed is at
or below the stopped threshold (0.03 m/s by default). It then checks steering
alignment and resumes from the measured position along the active segment.
Recordings include the tolerance and thresholds in the executor configuration and the
elapsed time and corrective speed target in the controller diagnostics.

December 2 recordings (`straight_line_2_swmpc`, `straight_line_lqr`) showed
stagewise median pipeline time of 71 ms versus 3.6 ms for LQR, with all 1,738
moving stagewise solves successful. Moving trailer cross-track RMS was
0.10/0.19 m forward/reverse for stagewise and 0.045/0.097 m for LQR; these were
different references and initial poses, not a controlled controller ranking.
Nominal local analysis with the recorded stagewise profile found a weakly
damped straight-path response at 0.3 m/s and an unstable forward mode at
0.1 m/s. Its four-second horizon has no terminal value; LQR includes an
infinite-horizon Riccati value. The robot stagewise profile now enables
`dare_steering_increment` with an equivalent condensed, scaled QP solved by
`quadprog`'s Goldfarb/Idnani active-set algorithm. Removing state equalities
reduces the 40-stage problem from 244 to 80 variables. The original constraints
are checked again after lifting the result; the nonlinear articulation audit
and bounded corrections remain active. Stationarity, dual feasibility and
complementarity are audited for the active-set result. Sparse OSQP and the
frozen simulation constructor remain the standalone defaults.

The robot also uses batched RK4 stage maps/Jacobians, cached sparse blocks and
terminal values, and a flow-only RK4 nonlinear validation loop. Equivalence
tests compare full QP matrices, commands and stage maps with the scalar path.
Typical full follower computations in the delayed-model trials were about
20-25 ms. These are local simulation timings, not a hardware deadline guarantee.
The period and four-second preview are retained.

The follow-up recording `new_statewise_mpc_1` contained 932 successful moving
solves and no missed deadlines, but commanded steering repeatedly reached
both 21-degree limits while the long-path reference stayed near a few degrees.
Measured steering followed those commands. The earlier robot profile raised
the steering-reference cost `R_v1[0,0]` from 15 to 240 and the steering-increment
cost `P_v1[0,0]` from 50 to 12800. The December 4 profile uses
120 and 12800 respectively. A 3200 increment-cost trial was superseded after
the hitch audit and reverse steering noise-response check. Speed costs are
unchanged. These weights enter
both the stage objective and its Riccati terminal value, including after a
controller reset; there is no output smoothing filter.

The current stagewise objective uses `Q_forward=diag(400,50,90)` and
`Q_reverse=diag(200,50,150)` for trailer lateral, trailer heading and articulation
errors. `R_v1=diag(120,80)` penalizes steering/speed reference errors;
`P_v1=diag(12800,50)` penalizes steering/speed command increments. All off-diagonal
entries are zero. The December 15 robot profile sets
`stagewise_longitudinal_weight: 400.0` in both gears. This adds a penalty on
the squared trailer position error along the reference tangent at each
predicted stage, including the final stage. The preview still begins at
measured progress. The steering Riccati terminal matrix remains unchanged.
Set the weight to `0.0` to restore the earlier objective. Stagewise uses hard
articulation constraints and no slack-cost terms. Other controller profiles
retain their own costs.

In delayed/noisy 0.3 m/s straight-path model checks with a 25 cm starting offset,
the December 4 profile settled within 5 cm after about 14 s forward and 15 s
reverse, with final errors below 1 mm after 40 s. Steering-rate RMS was about
2.5/3.6 degrees/s, compared with 3.4/6.1 for the 120/3200 trial. The settled
reverse steering-rate RMS decreased from 4.8 to 2.6 degrees/s. A lower
`R=60,P=800` candidate produced repeated reverse
rate saturation. These are model results, not a hardware qualification.
Single-step replay of the December 4 bag still selects the 0.1 m/s speed floor
in several recorded states with reduced steering costs. Lower steering costs
alone therefore do not establish that the slow section is resolved.

The December 4 hitch audit compared the raw estimator, calibrated filtered
`/vehicle/trailer_state`, planned articulation and steering in
`dec4_swmpc_replan_fw` and the longer reverse run `dec4_swmpc_noreplan_2`.
Above 0.5 Hz, the longer moving reverse run had about 0.10 degree RMS filtered
variation (90% within about +/-0.17 degree), similar to the stationary floor
of 0.08-0.11 degree RMS. The large angle changes followed planned turns.
These recordings used the earlier 240/12800 steering costs. They do not show
large hitch-measurement oscillation, so the reverse articulation cost remains
150; damping is increased with the steering-increment cost instead.

The earlier 240/12800 offline trials used the actual recorded paths with
steering deadtime/lag,
separate pose/hitch delays, feedback noise and a 1.2 turning-gain perturbation.
On the long reverse/forward paths, steering-rate RMS fell from 15.4/9.5 to
3.1/0.9 degrees/s. All four recorded segments completed from their nominal
starts with endpoint distances below 3.4 cm. From a 25 cm straight-path offset
at 0.3 m/s, both directions settled within 5 cm in about 15 s, versus about
13 s for the earlier profile. At 0.1 m/s, residual offset after 40 s was
5.7/6.9 cm forward/reverse. Short, tightly curved segments with an imposed
15 cm starting offset still triggered the endpoint-deviation hold. These are
simulation results; the smoother profile still needs a physical recording.

The moving reference floor is 0.1 m/s where the path speed permits it. Reference
ramps below that floor and zero-speed stages remain allowed; presteering,
braking, endpoint holds and pedestrian stops remain explicit supervisor states.
The old all-stages `speed_transition` flag allowed the optimizer to postpone
motion indefinitely on a perturbed reverse reference. The new policy completed
that case while retaining the same endpoint-deviation hold.

The first optimized input remains the published input. Trials selecting the
second or third input retained publication rate limits and helped some cases
with additional artificial delay, but offered no consistent improvement at the
measured delay. No future-stage command is substituted in the robot profile.
Short reverse segments with a 0.15 m starting offset still needed replanning;
neither these simulations nor a nominal linearization qualify physical tracking.

`scripts/install_deps.sh sim`/`all` and the Python package metadata install
`quadprog>=0.1.13,<0.2`; the initial target used 0.1.13 on Python 3.10/aarch64.
Robot options are `stagewise_fast_assembly`, `stagewise_qp_formulation`,
`stagewise_solver_backend`, `stagewise_reuse_solver`, `stagewise_terminal_cost`
and `stagewise_minimum_moving_speed_mps`. The original constructor remains in
`simulation_profiles.json`; configuration recording includes the effective
constructor, moving floor, solver backend and installed solver version.
`stagewise_steering_reference_weight` and `stagewise_steering_increment_weight`
set the robot steering costs explicitly; the effective configuration in each
bag records both. The standalone defaults retain the frozen simulation costs.

The 21-degree operating cap follows the December 2 stationary CAN test on
can1: requests of +/-23.6 degrees saturated at +/-21.64 degrees with the
existing calibration. Robot planners/controllers and the stack simulator use
21 degrees. The CAN command cap is rounded down to 557 raw units (about
20.97 degrees). Feedback decoding and the calibration scale are unchanged;
steering outside the command cap remains visible in telemetry. The thesis
steering rate remains 20 degrees/s. Restart the session after updating profiles.

Stack integration uses atomic truck/trailer reference pairing, timestamp,
frame and count checks, and measured-geometry hitch closure checks. Truck
rear-axle odometry and measured hitch angle reconstruct `[X2,Y2,psi2,gamma]`,
where `gamma=psi1-psi2`. Physical steering feedforward is derived from truck
heading change per signed truck distance in the paired spatial reference.
The conversion uses `2*sin(dyaw/2)/signed_chord` for circular-arc curvature.
Using `dyaw/signed_chord` made valid 25-degree sampled turns appear slightly
over the steering limit and caused recorded replans to be rejected.

Stagewise MPC starts its preview at measured progress within the active gear,
linearizes RK4 stage maps at planned states and uses the measured initial state.
The December 15 baseline profile sets `baseline_use_planned_references: true`.
It interpolates planned articulation at the baseline's projected horizon
stations and uses the planned tire angle at current progress as the target
of its existing steering rate ramp. The target updates every solve. Set this
option to `false` to restore the original internally generated references.
The standalone defaults and frozen simulation profiles are unchanged.

After restarting the controller, check `/control/thesis/configuration` for
`baseline_use_planned_references` or `effective_constructor.longitudinal_weight`.
Baseline diagnostics report `shared_core.steering_reference_source` and
`shared_core.ref.gamma_reference_source_used` as `rolling_plan` in planned mode.

In offline simulations from the recorded starts of `L_B_f_MPC_1` and
`L_B_f_SWMPC_1`, both updated profiles completed their respective forward
paths with the nominal Hunter model. With simulated yaw response increased
by a factor of 1.72, both triggered the 5 cm endpoint hold (18.4 cm and
5.17 cm final distances respectively). This perturbation approximates the
first bend only. The measured heading change relative to the prediction
from speed and steering varied across bends. Steering calibration remains
unchanged pending independent measurements.

LQR uses its governor and independent
station clock to retain longitudinal feedback. Reference advancement is
bounded by twice observed trailer displacement. Motion speed follows measured
progress even when the virtual pose clock has reached the endpoint.

Both MPCs receive the follower's current path-speed ceiling inside their
optimization bounds. Stagewise previews use that ceiling too. Bounded
deceleration from the last published command remains feasible when a path
ceiling falls. Previously the optimizer could choose a faster motion that the
follower subsequently clipped, making the steering prediction inconsistent
with the published speed. Pedestrian limits retain their independent immediate
clamp and zero-speed hold behavior.

Direction changes require explicit zero-speed cusps, a one-second measured
stop below 0.03 m/s and endpoint position within 0.05 m. Terminal progress
outside that tolerance holds zero and reports `endpoint_deviation`. Reference,
feedback freshness/frame, localization jump, articulation and finite-command
guards run before command publication. Commands using inputs older than 0.3 s,
or calculated for more than 0.3 s, are discarded and publish a stop.
Robot stopping holds the last published steering command. Gear changes retain
published steering history across the transition.

With a nonzero pedestrian speed cap, steering and acceleration rate limits
remain anchored to the last published command, rather than measured actuator
lag. Feedback is supplied separately to the numerical controller. Publication
updates that history after all speed/steering clamps and stop guards, including
failed or expired solves. Emergency stops and reduced safety speed caps still
take precedence over comfort rate limits.

`presteer_timeout_s` defaults to 5 s. If steering has not reached its target or
the vehicle has not stopped within that active presteering time, the follower
latches `presteer_timeout` and publishes zero speed. Pedestrian holds pause this
timer. New planner references and solver resets cannot clear this fault;
restart the controller after checking steering/calibration to clear it. This
does not change the attainable steering range or widen the presteer tolerance.

The earlier 100 ms stagewise profile was checked in an 18 s straight-path simulation
with the real follower, a 0.25 m starting lateral offset, 0.3 m/s speed limit
and the Hunter actuator model. Final lateral error was approximately 0.06 m
forward and 0.02 m reverse, compared with 0.28 m and 0.16 m using the 50 ms
profile. This is a simulation regression, not physical tracking qualification;
fresh calibrated-hitch recordings are still required to assess robot performance.

Simulation uses a 10 m trailer, 30-degree steering limit, native actuator and
brake response, and tracking-only endpoint acceptance. Robot trials use the
measured platform geometry, steering feedback, presteering and endpoint
acceptance described above. These platform differences are recorded with
each controller configuration.

## Existing AgileX MPC audit

The existing `truck_trailer_mpc` has a stagewise `planned` mode with matched
pose/input preview, rate-limited nonlinear rollout from the measured current
pose, Euler-discretized stage dynamics, rearward-hitch sign mapping, segment
direction lock and command-based steering-rate history. The thesis stagewise
controller uses RK4 stage maps and Jacobians at planned reference states.

## Recording and validation

App/RViz bags include `/control/thesis/configuration` with local core origin,
simulation profile, resolved geometry, limits and executor settings. They also
include `/control/thesis/diagnostic_data` with pipeline time, configured-period deadline
misses, errors, progress and stop reason.
Each attempted calculation also records the measured state, previous command,
and receipt ages of the odometry, steering and hitch inputs actually used.
Failed solves retain the current reference/preview rather than the preceding
successful solver debug, and their pipeline duration is recorded. Freshness
rejections report the computation time, individual input ages and existing
0.3 s limit. These ages describe controller receipt time, not sensor capture
time; diagnosing upstream transport delay still requires the sensor stamps.

### Trailer validation in the lab

The December 1 recordings show steering requests near 23.6 degrees with feedback
near 21.6 degrees, and repeated obstacle returns at a trailer rear corner.
Software tests cannot establish whether the steering plateau is mechanical,
electronic limiting or calibration, or establish the true trailer outline.

1. Record commanded and measured steering through small steps in both
   directions, including time to settle and the attainable endpoint. Check
   CAN raw limits and steering calibration against an independent physical
   measurement. Set planner, controller and driver limits consistently from
   those results before trying tight manoeuvres.
2. Measure the hitch-to-axle distance, rear overhang and full trailer width,
   including wheels, bumper and protruding rear corners. Inspect the obstacle
   cloud while straight and articulated to both sides. Record raw
   `/rslidar_points` alongside `/perception/obstacle_points`, hitch feedback and
   `/tf`/`/tf_static`, so geometry and scan/angle timing can be checked offline.
   The December 1 session bags contain the filtered cloud but no raw scan.
3. After calibration, record slow straight forward/reverse runs, gentle turns
   and a gear change, with a known obstacle beside the trailer. Compare
   tracking/endpoint errors and verify that external obstacles still trigger
   collision stops. Retain `/control/thesis/configuration` and
   `/control/thesis/diagnostic_data` to investigate remaining MPC failures.

```bash
./scripts/test_software.sh controller --basetemp .cache/pytest/thesis-controller -p no:cacheprovider
```

Offline tests cover numerical parity with the simulation implementations,
forward/reverse straight and curved references, repeated command histories,
geometry/profile handling, stationary progress, measured cusp dwell,
endpoint-clock recovery and command-age guards. Target Linux ROS is required
for colcon launch, app lifecycle and live robot validation. Those checks were
unavailable on the Windows workstation.

The November 12 recorded baseline runs exposed a computation bottleneck:
path projection scanned every sample in Python for each horizon stage, and
condensed prediction assembly repeatedly calculated identical matrix powers.
These helpers now project samples with NumPy and reuse matrix powers within
each solve. The controller equations, tuning, gamma-source isolation check,
and command-age watchdog are retained. `core/ORIGIN.json` records these local
performance changes separately from the original simulation source hashes.

The numerical controller suite passed 264 tests with 4 ROS-dependent modules
skipped. Three additional ROS-only modules require `rclpy` and were excluded
from the numerical run. The local controller package was also built and
installed in a separate environment, where all three cores computed commands
with ROS and external thesis-controller imports blocked. Source records retain
raw hashes and LF-normalized hashes for Windows/Linux checkout consistency.

## Current simulator synchronization, 24 November 2026

All three controller cores were compared against the packages actually imported
by the simulator's preferred `.venv-mpc-feasibility-20261123` environment.
LQR and original MPC already matched. Stagewise MPC was refreshed from
`FourStateMPC_Experimental_20261111/src/four_state_mpc/experimental_mpc.py`.
It now checks the nonlinear articulation bound strictly, permits at most three
feasibility corrections with the original objective, and uses bounded
conditioned OSQP retries on iteration-limit failures. Updated source paths and
hashes are recorded in `core/ORIGIN.json`; both package version strings remain
`0.1.0`, so source hashes establish the implementation version.

The earlier campaign profiles and the robot's measured geometry, tuning,
actuator limits, articulation guard and stop/gear policy remain in force.
The documented projection and condensed-matrix performance changes remain local
variants, covered by numerical parity checks. When comparison packages are
installed, source drift now fails the parity gate instead of skipping it.

The core also exposes the current optional `applied_first_step` callback. The
simulator supplies its own Euler plant adapter; the robot adapter does not
supply that simulator-specific callback. Robot execution therefore checks the
core's RK4 prediction, without claiming certification of measured actuator
response or the follower's subsequent command limiting.

The synchronization gate passed 62 tests with no skips: local source integrity,
cross-package QP/command and LQR parity, adapter/stop/history checks, standalone
operation, strict near-limit feasibility and bounded retry regressions. Tests
used an isolated Python environment with source-identical simulation comparison
packages. OSQP emitted existing deprecation warnings. Linux ROS launch, physical
robot execution and hardware computation deadlines were not validated here.
