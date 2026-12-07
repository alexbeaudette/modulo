# Live obstacles and pedestrian yielding (foundation)

This document describes the sensor-independent Python foundation for live occupancy and pedestrian yielding in `agilex_bringup`. For the active ROS 2 runtime integration, see [pedestrian_operation.md](pedestrian_operation.md). For the lab ROS 1 perception setup, see [sensor_node_integration.md](sensor_node_integration.md).

## Architecture

```text
timestamped sensor observations -> map-frame obstacle layer
                                      + continuing-route body forecast
                                      -> obstacle assessment
                                      -> slow / brake / hold / clear / resume
                                      -> controller and guarded vehicle command
```

Separating observation validity from yield decisions keeps sensors independent of controller selection and avoids duplicating vehicle kinematic models inside the yield policy.

## 1. Source contract (`obstacle_layer.py`)

[`obstacle_layer.py`](../src/bringup/agilex_bringup/agilex_bringup/obstacle_layer.py) consumes immutable `ObservationFrame` snapshots:

* **Timing:** Requires a registered source name, strictly increasing acquisition timestamps, and receipt timestamps in the execution module's monotonic clock.
* **Obstacles:** Source-local IDs, conservative map-frame bounding boxes, velocity estimates, and optional position/velocity uncertainty bounds (metres, seconds, radians).
* **Verified coverage:** Rectangles where the source can account for obstacles (including occlusion). A nominal field of view or empty detection list alone does not prove clear space.

**Rules:**
* Every configured source is required; missing, delayed, or stale observations mark the snapshot unavailable.
* An absent obstacle ID clears only if its predicted enclosure lies wholly inside that source's verified coverage. Otherwise, it is retained as unresolved until the same source observes it again or clears its space.
* `overlay_grid` returns a new occupancy grid with live obstacles added without mutating or clearing static obstacles.

## 2. Forecast & obstacle assessment (`obstacle_monitor.py`)

[`obstacle_monitor.py`](../src/bringup/agilex_bringup/agilex_bringup/obstacle_monitor.py) evaluates observations against a contiguous sequence of `ForecastInterval` objects supplied by the runtime adapter:

* Each interval contains named `BodySweep` enclosures in the `map` frame covering the **entire swept body motion** over that interval (including motion between samples).
* `required_bodies` must match the active mode (truck-only vs. truck + trailer).
* Intervals must start at `0`, remain contiguous, and span at least the required reaction + braking horizon. `distance_m` is a non-negative lower bound on travel from the current tracking point to the interval start.
* The monitor checks both current path occupancy and constant-velocity obstacle predictions with uncertainty growth, continuing to evaluate the upcoming route while the vehicle is held at rest.

## 3. Yield supervisor (`yield_supervisor.py`)

[`yield_supervisor.py`](../src/bringup/agilex_bringup/agilex_bringup/yield_supervisor.py) exposes `YieldConfig`, `YieldSupervisor.step`, and `YieldDecision`.

Given measured speed, requested speed, observation availability, obstruction distance, predicted conflict, and enable state, it outputs an unsigned speed-limit magnitude, a stop request, and a state (`CRUISE`, `SLOWING`, `BRAKING`, `HOLD`, `CLEARING`, or `DISABLED`).

* A predicted conflict or unavailable observation requests a stop.
* Once braking begins, the policy commits to measured rest before requiring sustained fresh clearance to resume.
* Disabling forces zero speed and requires the fresh-clear gate on re-enable.

## Offline tests and replay

Run the offline unit tests and synthetic replay without ROS:

```bash
pytest -q \
  tests/test_obstacle_layer.py \
  tests/test_obstacle_monitor.py \
  tests/test_yield_supervisor.py \
  tests/test_obstacle_yield_replay.py

python3 -m agilex_bringup.yield_replay --output .cache/obstacle_yield/replay.json
```

The replay exercises crossing/lingering pedestrians, sensor dropouts, clearance flicker, and disappearance outside verified coverage using synthetic observations and forecasts.