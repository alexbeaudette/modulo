# Thesis controllers

This package contains the standalone Python implementations of the three
thesis controllers under `thesis_controllers/core/`. It follows the existing
truck-trailer MPC structure, with controller mathematics in a local `core`
subpackage and stack integration in `node.py`.

| Selection/executable | Local implementation | Study configuration |
|---|---|---|
| `thesis_lqr` | `core.lqr.ArticulatedLQRController` | Two-input moving-frame ZOH/DARE LQR, planned articulation and physical steering, tracking-dependent reference governor |
| `thesis_baseline_mpc` | `core.mpc.ErrorStateV1MpcController` | Original weights, controller-generated articulation reference, adaptive speed |
| `thesis_new_mpc` | `core.mpc.ExperimentalKinematicMpc` | Stagewise RK4 MPC with bounded nonlinear feasibility correction, planned articulation, lateral multiplier 2, adaptive speed disabled |

The local cores use NumPy, SciPy and OSQP. They can be imported and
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

* Measured Hunter geometry is `L1=0.65 m`, signed `L1c=-0.28 m`, `L2=2.75 m`.
  Negative L1c expresses the measured rearward hitch in the controller equations.
* The period is 50 ms and the MPC horizon is 40 stages. LQR gains are calculated
  for the selected period and geometry with `Q=diag(1,1.4,0.18,2.2)`,
  `R=diag(1,4)` and a 0.1 m/s moving-gain floor.
* The robot speed cap is 0.5 m/s, steering limit 25 degrees, steering rate
  20 degrees/s, acceleration limit 0.5 m/s2 and articulation guard 68.75 degrees.

Stack integration uses atomic truck/trailer reference pairing, timestamp,
frame and count checks, and measured-geometry hitch closure checks. Truck
rear-axle odometry and measured hitch angle reconstruct `[X2,Y2,psi2,gamma]`,
where `gamma=psi1-psi2`. Physical steering feedforward is derived from truck
heading change per signed truck distance in the paired spatial reference.

MPC previews follow planned poses and articulation from monotone measured
progress within the active gear. The new MPC linearizes RK4 stage maps at
planned states and uses the measured initial state. The baseline generates
its articulation reference internally. LQR uses its governor and independent
station clock to retain longitudinal feedback. Reference advancement is
bounded by twice observed trailer displacement. Motion speed follows measured
progress even when the virtual pose clock has reached the endpoint.

Direction changes require explicit zero-speed cusps, a one-second measured
stop below 0.03 m/s and endpoint position within 0.05 m. Terminal progress
outside that tolerance holds zero and reports `endpoint_deviation`. Reference,
feedback freshness/frame, localization jump, articulation and finite-command
guards run before command publication. Commands using inputs older than 0.3 s,
or calculated for more than 0.3 s, are discarded and publish a stop.
Robot stopping holds the last published steering command. Gear changes retain
published steering history across the transition.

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
include `/control/thesis/diagnostic_data` with pipeline time, 50 ms deadline
misses, errors, progress and stop reason.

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
