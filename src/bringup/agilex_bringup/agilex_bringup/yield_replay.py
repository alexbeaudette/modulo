"""Replay synthetic observations through the offline occupancy/yield core.

Measured speeds and body sweeps are scripted inputs, not vehicle simulation.
No ROS imports, commands, planner searches or hardware are involved.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

from .obstacle_layer import Bounds, Obstacle, ObstacleLayer, ObservationFrame
from .obstacle_monitor import BodySweep, ForecastInterval, assess_obstacles
from .yield_supervisor import YieldConfig, YieldSupervisor


def synthetic_forecast():
    """Illustrative enclosures; deliberately unrelated to a qualified profile."""
    return tuple(ForecastInterval(i, i+1, i*.5, (
        BodySweep("truck", Bounds(i*.5, -.5, 1+i*.5, .5)),
        BodySweep("trailer", Bounds(-3+i*.5, -.4, -1+i*.5, .4)),
    )) for i in range(4))


def replay_scenarios():
    """Return deterministic raw input and decision evidence for four cases."""
    config = YieldConfig(max_deceleration_mps2=.5, reaction_time_s=.2,
                         stopping_margin_m=.2, clear_hold_s=.5, stopped_speed_mps=.03)
    coverage = (Bounds(-20, -20, 20, 20),)
    crossing = Obstacle("person", Bounds(.5, 1., .8, 1.3), vy=-1.)
    lingering = Obstacle("person", Bounds(.5, -.1, .8, .2))
    # Each tuple is (execution time, scripted measured speed, complete frame or
    # None for sensor silence). Rest is an input, never inferred from a command.
    cases = {
        "crossing_and_lingering": [
            (0., .5, (crossing,)), (.2, .3, (crossing,)), (.4, 0., (lingering,)),
            (.6, 0., (lingering,)), (.8, 0., ()), (1.1, 0., ()), (1.4, 0., ()),
        ],
        "sensor_dropout_and_recovery": [
            (0., .5, ()), (.4, .3, None), (.5, 0., None), (.6, 0., ()),
            (.9, 0., ()), (1.2, 0., ()),
        ],
        "clearance_flicker": [
            (0., 0., (lingering,)), (.1, 0., ()), (.3, 0., (lingering,)),
            (.4, 0., ()), (.7, 0., ()), (1., 0., ()),
        ],
        "disappearance_outside_coverage": [
            (0., 0., (lingering,)), (.1, 0., ()), (.3, 0., ()), (.6, 0., ()),
        ],
    }
    forecast = synthetic_forecast()
    results = {}
    for name, ticks in cases.items():
        layer, policy, records = ObstacleLayer({"external": .3}), YieldSupervisor(config), []
        for now, speed, objects in ticks:
            frame = None
            if objects is not None:
                visible = (() if name == "disappearance_outside_coverage" and now > 0 else coverage)
                frame = ObservationFrame("external", now, objects, visible)
                layer.update(frame, received_at_s=now)
            snapshot = layer.snapshot(now)
            assessment = assess_obstacles(snapshot, forecast, margin_m=.1,
                                           minimum_horizon_s=4., required_bodies=("truck", "trailer"))
            decision = policy.step(now, speed, .5, available=assessment.available,
                                   obstacle_distance_m=assessment.obstacle_distance_m,
                                   predicted_conflict=assessment.predicted_conflict)
            records.append(dict(time_s=now, measured_speed_mps=speed, requested_speed_mps=.5,
                                observation=None if frame is None else asdict(frame),
                                snapshot_revision=snapshot.revision,
                                assessment=asdict(assessment), decision=asdict(decision)))
        results[name] = records
    directory = Path(__file__).parent
    hashes = {name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
              for name in ("obstacle_layer.py", "obstacle_monitor.py", "yield_supervisor.py", "yield_replay.py")}
    return dict(schema="agilex_obstacle_yield_replay/v1",
                qualification="synthetic observation/forecast replay; no closed-loop or hardware validation",
                python_version=platform.python_version(), source_sha256=hashes,
                settings=asdict(config), source_timeouts_s={"external": .3},
                obstacle_margin_m=.1, minimum_horizon_s=4., required_bodies=["truck", "trailer"],
                vehicle_profile=None, forecast_description="illustrative full-interval AABBs; not measured geometry",
                forecast=[asdict(f) for f in forecast], scenarios=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = replay_scenarios()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for name, records in report["scenarios"].items():
        print(f"{name}: {' -> '.join(row['decision']['state'] for row in records)}")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
