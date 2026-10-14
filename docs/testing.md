# Test components independently

## Plug the laptop into the robot

These are optional independent diagnostics. Once `./setup.sh mapping` has
completed, `./scripts/map.sh record <name>` runs the normal recording/mapping
workflow; it already checks for incoming samples from all three sensors.


```bash
./scripts/build.sh sensors
./scripts/can_up.sh can0
./scripts/test_hardware.sh lidar
./scripts/test_hardware.sh imu imu_port:=/dev/ttyUSB0
./scripts/test_hardware.sh can
./scripts/test_hardware.sh all
```

Each check starts only its requested drivers, waits for a ROS sample, writes
the driver log and sample under `log/runtime_...`, reports PASS/FAIL, then
stops its processes. Missing/down CAN and inaccessible IMU ports fail with
setup instructions. No LiDAR message within 40 s fails the LiDAR check;
inspect its log, Ethernet address, and UDP ports 6699/7788. Set
`SENSOR_TIMEOUT=60` to change the wait. A check refuses an already-running
driver with the expected name, so it cannot pass using that driver's sample.

CAN checks are receive-only: no chassis-mode requests, brake release, or
motion frames. A PASS means messages arrived; it does not validate axes,
units, calibration, emergency stops, or actuator behaviour. Do not run
another command-producing CAN session alongside these checks.

## Watch one component

```bash
./scripts/run_component.sh lidar
./scripts/run_component.sh imu imu_port:=/dev/ttyUSB0
./scripts/run_component.sh can receive_only:=true
./scripts/run_component.sh tf
./scripts/run_component.sh localization map:=tractor_trailer_rl_lab_parking_map
./scripts/run_component.sh hitch
./scripts/run_component.sh planning sim:=true
./scripts/run_component.sh control sim:=true
./scripts/run_component.sh sim sim:=true
./scripts/run_component.sh visualization
```

All are ordinary foreground commands; Ctrl+C stops the selected component.
Sensors, hitch, control and simulator can launch without loading a map or
resolving an unrelated package's configuration. These commands don't supply
their upstream inputs automatically. For planning/control tests, use
`./launch.sh sim` to supply localization, trailer state, map and trajectories,
then choose goals with RViz. Truck-only simulation uses
`./launch.sh sim trailer:=false planner:=straight_line_planner`; the existing
truck-only controller slot still publishes a stop until implemented.

## Software regression checks, without hardware

```bash
./scripts/test_software.sh hardware
./scripts/test_software.sh localization
./scripts/test_software.sh planner
./scripts/test_software.sh controller
./scripts/test_software.sh sim
./scripts/test_software.sh all
```

Build the relevant profile first and install its dependencies. `TEST_PYTHON`
can select an interpreter; by default the helper uses `.venv-mapping` when
it exists, otherwise system Python. Hardware node tests use a fake CAN bus.
Workflow tests cover passive launch selection, map output compatibility,
sensor-frame filtering, map-independent components and process cleanup,
including flushing the recorder before stopping sensors. Localization tests
exercise scan matching with synthetic geometry.

For the ROS package test runner after a full build:

```bash
source install/lyrical/local_setup.bash
colcon --log-base log/test_lyrical test --build-base build/lyrical --install-base install/lyrical
colcon test-result --test-result-base build/lyrical --verbose
```

The Terminator command uses documented `--no-dbus`, `--title`, and `-x`
options to open separate managed windows; see the [Terminator manual](https://gnome-terminator.readthedocs.io/en/latest/advancedusage.html).
The command/process lifecycle was checked using a mocked terminal backend;
opening windows on the physical laptop desktop and live hardware checks
remain manual validation.
