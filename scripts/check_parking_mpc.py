#!/usr/bin/env python3
"""Replay a V5 parking plan through the MPC and simulated actuator model.

Runs from source without ROS. Defaults reproduce the Nov 8 lab T maneuver
from rounded runtime-log poses. Exit success requires every segment to finish
and the final trailer pose to meet the planner's configured goal tolerances.
This checks tracking, not the map/LiDAR collision-stop supervision.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

# Small QPs are much slower with a large BLAS thread pool.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
for package in (
    "src/control/truck_trailer_mpc",
    "src/planning/truck_trailer_hybrid_astar/planner",
    "src/planning/truck_trailer_hybrid_astar/planner_core",
    "src/sim/agilex_sim",
):
    sys.path.insert(0, str(ROOT / package))

import numpy as np
import yaml

from agilex_sim.model import ModelParams, TruckTrailerModel
from planner.lanelet2_map import load_lanelet2_map
from planner.v5_adapter import GoalPose, ReferenceSample, RobotV5Planner, StartState, robot_from_parameters
from truck_trailer_mpc.core import TruckTrailerMpcController, load_controller_config
from truck_trailer_mpc.path_conversion import (
    TrajectoryPoint2D,
    build_path_reference,
    remaining_distance_to_path_end,
)


def trailer_state(model):
    s = model.state
    return np.array([
        s.x - model.params.hitch_offset * math.cos(s.yaw)
        - model.params.trailer_wheelbase * math.cos(s.trailer_yaw),
        s.y - model.params.hitch_offset * math.sin(s.yaw)
        - model.params.trailer_wheelbase * math.sin(s.trailer_yaw),
        s.trailer_yaw, s.gamma,
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=ROOT / "maps/lab_T_map_oct_21/lanelet2_map.osm")
    parser.add_argument("--planner-params", type=Path, default=ROOT /
                        "src/planning/truck_trailer_hybrid_astar/planner/config/v5_planner.param.yaml")
    parser.add_argument("--controller-config", type=Path, default=ROOT /
                        "src/control/truck_trailer_mpc/config/core/default.yaml")
    parser.add_argument("--start", type=float, nargs=3, default=[2.89, -0.04, -2.9],
                        metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--hitch-deg", type=float, default=0.0)
    parser.add_argument("--goal", type=float, nargs=3, default=[6.07, 8.42, -82.5],
                        metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--steer-delay-s", type=float, default=0.09)
    parser.add_argument("--max-segment-seconds", type=float, default=180.0)
    parser.add_argument("--native-reference", type=Path,
                        help="replay cpp_v5_plan_offline's real-unit .reference.csv instead of running Python V5")
    args = parser.parse_args(argv)
    params = yaml.safe_load(args.planner_params.read_text())["/**"]["ros__parameters"]
    robot, settings = robot_from_parameters(params)
    start = StartState(*args.start[:2], math.radians(args.start[2]), math.radians(args.hitch_deg))
    goal = GoalPose(*args.goal[:2], math.radians(args.goal[2]))
    if args.native_reference is None:
        planner = RobotV5Planner(load_lanelet2_map(str(args.map)), robot, settings)
        plan = planner.plan(start, goal)
        print(plan.summary(), flush=True)
    else:
        segments = []
        with args.native_reference.open(newline="") as stream:
            for row in csv.DictReader(stream):
                index = int(row["segment"])
                if index == len(segments):
                    segments.append([])
                if index != len(segments) - 1:
                    raise ValueError("native reference segments must be contiguous and ordered")
                segments[index].append(ReferenceSample(*(float(row[name]) for name in (
                    "truck_x", "truck_y", "truck_yaw", "trailer_x", "trailer_y", "trailer_yaw", "velocity_mps"))))
        for segment in segments:
            if len(segment) < 2 or segment[-1].velocity_mps != 0.0:
                raise ValueError("native reference must have moving segments with stopped endpoints")
            if not any(point.velocity_mps for point in segment):
                raise ValueError("native reference segment has no signed motion")
            if any(math.hypot(b.trailer_x-a.trailer_x, b.trailer_y-a.trailer_y) <= 1e-6
                   for a, b in zip(segment, segment[1:])):
                raise ValueError("native trailer reference station must strictly increase")
        plan = SimpleNamespace(success=bool(segments), segments=segments)
        print(f"Replaying native C++ V5 reference: {len(segments)} segment(s)", flush=True)
    if not plan.success:
        return 1
    controller = TruckTrailerMpcController(load_controller_config(args.controller_config))
    # Read the same simulation defaults used by the ROS node.
    sim_path = ROOT / "src/sim/agilex_sim/config/sim.param.yaml"
    sim = yaml.safe_load(sim_path.read_text())["/**"]["ros__parameters"]
    plant_params = {key: sim[key] for key in ModelParams.__dataclass_fields__ if key in sim}
    plant_params["steer_delay_s"] = args.steer_delay_s
    model = TruckTrailerModel(ModelParams(**plant_params))
    model.reset(start.x, start.y, start.yaw)
    model.state.gamma = start.hitch_angle
    period = controller.config.Ts
    for leg, segment in enumerate(plan.segments, 1):
        path = build_path_reference([
            TrajectoryPoint2D(p.trailer_x, p.trailer_y, p.trailer_yaw, p.velocity_mps)
            for p in segment
        ], gamma=[math.remainder(p.truck_yaw - p.trailer_yaw, 2 * math.pi) for p in segment])
        index, previous_speed, stopped_s, max_error = 0, 0.0, 0.0, 0.0
        previous_delta = model.state.steer
        first_motion_s = None
        for tick in range(math.ceil(args.max_segment_seconds / period)):
            state = trailer_state(model)
            nearest = index + int(np.argmin(np.hypot(path.x[index:] - state[0],
                                                    path.y[index:] - state[1])))
            remaining = remaining_distance_to_path_end(path, state[0], state[1], nearest)
            if remaining is not None and remaining <= 0.03:
                # Match the node's endpoint hold and the planner's stopped hold.
                for _ in range(math.ceil(1.1 / period)):
                    model.command(0.0, model.state.steer)
                    model.advance(period)
                print(f"segment {leg}: finished in {tick * period:.2f} s; "
                      f"max tracking error {max_error:.3f} m; "
                      f"first motion at {first_motion_s} s", flush=True)
                break
            speed_ref = float(path.velocity[nearest])
            if speed_ref == 0.0:
                speed_ref = float(path.velocity[max(0, nearest - 1)])
            output = controller.step(state, [previous_delta, previous_speed],
                                     speed_ref, path, index, measured_V1=model.state.velocity,
                                     measured_delta=model.state.steer)
            index = output.search_start_idx
            previous_speed = output.command.V1
            previous_delta = output.command.delta
            max_error = max(max_error, output.debug["ref"].errors)
            model.command(previous_speed, output.command.delta)
            model.advance(period)
            if first_motion_s is None and abs(model.state.velocity) >= 0.02:
                first_motion_s = round((tick + 1) * period, 3)
            stopped_s = stopped_s + period if abs(model.state.velocity) < 0.005 else 0.0
            stall_limit = float(params["stall_replan_s"])
            if model.jackknifed or (stall_limit > 0 and stopped_s >= stall_limit):
                reason = "jackknife" if model.jackknifed else "stall"
                print(f"FAIL: {reason} on segment {leg}, {path.s[-1] - path.s[index]:.2f} m remaining")
                return 1
            deviation_limit = float(params["replan_deviation_m"])
            if deviation_limit > 0 and max_error > deviation_limit:
                print(f"FAIL: tracking error exceeds replan threshold on segment {leg}")
                return 1
        else:
            print(f"FAIL: segment {leg} exceeded {args.max_segment_seconds} s")
            return 1
    state = trailer_state(model)
    position_error = math.hypot(state[0] - goal.x, state[1] - goal.y)
    yaw_error = math.degrees(abs(math.remainder(state[2] - goal.yaw, 2 * math.pi)))
    passed = (position_error <= params["goal_position_tolerance_m"]
              and yaw_error <= params["goal_yaw_tolerance_deg"])
    print(f"{'PASS' if passed else 'FAIL'}: goal position error {position_error:.3f} m, "
          f"heading error {yaw_error:.2f} deg", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
