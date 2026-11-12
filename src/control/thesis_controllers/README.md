# Shared thesis controllers

Three explicit trailer-controller selections use the same installed Python
controller implementations as the thesis CarSim experiments. This package owns
ROS conversion, reference previews and robot execution supervision; it contains
no copied controller equations or optimizer implementation.

| Selection/executable | Shared implementation | Study configuration |
|---|---|---|
| `thesis_lqr` | `thesis_lqr.ArticulatedLQRController` | Two-input moving-frame ZOH/DARE LQR, planned articulation/physical steering, existing tracking-dependent reference governor |
| `thesis_baseline_mpc` | `four_state_mpc.ErrorStateV1MpcController` | Original weights, controller-generated articulation reference, adaptive speed |
| `thesis_new_mpc` | `four_state_mpc.ExperimentalKinematicMpc` | Nominal stagewise RK4 MPC, planned articulation, lateral multiplier 2, adaptive speed disabled, no residual or speed-lag model |

`config/simulation_profiles.json` archives the numerical profiles/constructor
settings from completed campaign `20261112T044131_308987Z`. Before creating an
MPC, the adapter checks all 24 source-file hashes in `config/core_identity.json`.
Another installed implementation fails with an actionable error. The original
`truck_trailer_mpc` and default controller selection are preserved.

## Installation and selection

Copy both frozen wheels from the thesis integration workspace's
`outputs/thesis_controller_deployment/20261112T170908_857448Z/`
to the target Ubuntu/ROS machine. A normal
FourStateMPC source installation lacks this frozen stagewise variant.

```bash
./scripts/install_deps.sh sim
./scripts/install_thesis_cores.sh /path/to/four_state_mpc-0.1.0-py3-none-any.whl /path/to/thesis_lqr-0.1.0-py3-none-any.whl
./scripts/build.sh controller
./launch_terminals.sh sim trailer:=true controller:=thesis_lqr planner:=straight_line_planner
./launch_terminals.sh sim trailer:=true controller:=thesis_baseline_mpc
./launch_terminals.sh sim trailer:=true controller:=thesis_new_mpc
```

The installer pins wheel SHA256
`bcbe7ff60358aa502060f345ef05f49d3e2300395ac6974da1b10ae2f30f8731`,
and LQR wheel SHA256
`cb90ed60feec679cd57f759c3d2cb87dfc702cc19a392a2761155227121e46a3`.
It installs without replacing numerical dependencies and prints import origins.
It uses target `python3` (`THESIS_PYTHON` can select the ROS interpreter).
These are separate installed dependencies, with no sibling-path injection or
source copying. Four LQR source hashes are also checked before startup.
The app/RViz menus expose the same three options, trailer only.
Robot operation uses the existing Start/Engage/Disengage/Stop workflow.

## Explicit robot profile and reference contract

The shared ROS parameter file is `config/thesis_controllers.param.yaml`:

* Measured Hunter geometry: `L1=0.65 m`, signed `L1c=-0.28 m`, `L2=2.75 m`.
  Negative L1c expresses the existing rearward hitch in the shared equations.
* Period 50 ms, MPC horizon 40 stages. LQR gains are recomputed for this period
  and geometry, with unchanged `Q=diag(1,1.4,0.18,2.2)`, `R=diag(1,4)` and
  0.1 m/s moving-gain floor.
* Robot speed cap 0.5 m/s, steering 25 degrees, steering command rate
  20 degrees/s, acceleration 0.5 m/s2, articulation guard 68.75 degrees.
  Existing controllers retain their own settings.

The adapter reuses atomic truck/trailer reference pairing, identical
timestamp/frame/count checks and measured-geometry hitch closure checks. Truck
rear-axle odometry and measured hitch angle reconstruct `[X2,Y2,psi2,gamma]`,
where `gamma=psi1-psi2`. Since ROS trajectories lack physical steering,
feedforward is derived from truck heading change per signed truck distance.

MPC previews follow the planned poses/articulation from monotone measured
progress, without crossing gears. The new MPC linearizes the shared RK4 map
at planned states and uses the measured initial state. The baseline retains
its own reference generation. LQR uses the shared governor and independent
station clock, retaining longitudinal feedback; shared advancement is bounded
by twice observed trailer displacement. A stationary robot cannot consume a
path. Motion speed follows measured progress even if the virtual pose clock
has reached the end, preventing a zero-reference endpoint deadlock.

Direction changes require explicit zero-speed cusps, a one-second measured
stop below 0.03 m/s and endpoint position within 0.05 m. Terminal progress
outside that tolerance holds zero and reports `endpoint_deviation`. Reference,
feedback freshness/frame, localization jump, articulation and finite-command
guards remain active. Commands using inputs older than 0.3 s, or calculated
for more than 0.3 s, are discarded and publish a stop. Chassis arbitration,
CAN watchdog, physical e-stop and existing controller defaults remain.
Robot stopping holds the last published steering command; the native CarSim
executor's pressure-feedback braking and steering-MPC stop intervals remain
explicit plant/runtime differences. Gear changes retain published steering
history rather than resetting it to lagged wheel feedback.

Formulations are shared; vehicle experiments differ explicitly. CarSim uses
10 m saved references, different actuator/brake response, wheel-feedback
availability and tracking-only endpoint acceptance. ROS references are spatial
samples. Robot measured steering/presteering, endpoint acceptance and physical
limits are platform policies, not identical CarSim conditions or gains.

## Existing AgileX MPC audit

The existing `truck_trailer_mpc` already has a stagewise `planned` mode:
matched pose/input preview, rate-limited nonlinear rollout **from measured
current pose**, Euler-discretized stage dynamics, rearward-hitch sign mapping,
segment direction lock and command-based steering-rate history. The new
thesis MPC instead uses RK4 stage maps/Jacobians at planned reference states.
These are distinct controllers despite their similar stagewise structure.
The existing mathematical implementation was left unchanged.

## Recording and validation

App/RViz bags include `/control/thesis/configuration` (latched JSON: core
origin/identity, simulation profile, resolved geometry, limits and executor)
and `/control/thesis/diagnostic_data` (pipeline time, 50 ms deadline misses,
errors/debug, progress and stop reason). Both overnight workers and AgileX
already use single-thread BLAS; the timing discrepancy has not been attributed
to threading. Offline simulation does not establish real-time performance.

```bash
./scripts/test_software.sh controller --basetemp .cache/pytest/thesis-controller -p no:cacheprovider
```

Offline tests compare adapter commands directly with shared simulation cores
for forward/reverse straight/curved cases over repeated command histories.
They also check geometry/profiles, no learned additions, stationary progress,
measured cusp dwell, endpoint-clock recovery, identity and command-age guards.
ROS/colcon launch, app lifecycle and live robot checks still require target
Linux ROS; none was executed on the Windows host. No robot was commanded.
