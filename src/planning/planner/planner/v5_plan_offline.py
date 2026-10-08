"""Plan one V5 mission on a lanelet2 map without ROS or the robot.

Use it to check a new map before driving: it reads the map exactly as the
``v5_planner`` node does, with the node's parameter file, and reports what V5
would publish (gear segments, length, target bay) or why it failed.

    ros2 run planner v5_plan_offline --map ~/Alex/maps/my_map \\
        --start 0 0 0 --goal 3.5 7.0 90 --plot /tmp/plan.png

Poses are ``x y yaw_deg`` in the map frame: the start is the TRUCK rear-axle
pose (as /localization/kinematic_state reports it, add ``--hitch`` for a bent
trailer), the goal is the parked TRAILER rear-axle pose (as sent on
/planning/mission_planning/goal). ``--list-spaces`` prints the parking bays.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import yaml

from .lanelet2_map import load_lanelet2_map
from .v5_adapter import (
    PARAMETER_DEFAULTS,
    GoalPose,
    RobotV5Planner,
    StartState,
    robot_from_parameters,
)


def _default_parameter_file() -> str | None:
    try:
        from ament_index_python.packages import get_package_share_directory

        path = Path(get_package_share_directory("planner")) / "config" / "v5_planner.param.yaml"
        return str(path) if path.is_file() else None
    except Exception:  # noqa: BLE001 - ROS not sourced: built-in defaults
        return None


def _parameters(path: str | None) -> dict:
    if not path:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for node in data.values():
        if isinstance(node, dict) and "ros__parameters" in node:
            return {key: value for key, value in node["ros__parameters"].items() if key in PARAMETER_DEFAULTS}
    return {}


def _osm_path(path: str) -> str:
    candidate = Path(path).expanduser()
    return str(candidate / "lanelet2_map.osm") if candidate.is_dir() else str(candidate)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", required=True, help="lanelet2_map.osm or the Autoware map directory")
    parser.add_argument("--params", default=None, help="v5_planner.param.yaml (default: installed one)")
    parser.add_argument("--start", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--hitch", type=float, default=0.0, help="start hitch angle [deg], psi_truck - psi_trailer")
    parser.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--arrival", choices=("forward", "reverse"), help="override default_arrival_direction")
    parser.add_argument("--occupied", nargs="*", default=None, help="occupied parking_space way ids")
    parser.add_argument("--total-seconds", type=float, default=None)
    parser.add_argument("--plot", help="write a PNG of the map, bays and plan")
    parser.add_argument("--list-spaces", action="store_true")
    args = parser.parse_args(argv)

    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        print("note: set OPENBLAS_NUM_THREADS=1 for representative planning time on the Jetson", file=sys.stderr)
    params = _parameters(args.params or _default_parameter_file())
    if args.arrival:
        params["default_arrival_direction"] = args.arrival
    if args.occupied is not None:
        params["occupied_parking_spaces"] = args.occupied or [""]
    if args.total_seconds is not None:
        params["total_seconds"] = args.total_seconds
    robot, settings = robot_from_parameters(params)
    yard_map = load_lanelet2_map(_osm_path(args.map))
    planner = RobotV5Planner(yard_map, robot, settings)
    x0, y0, x1, y1 = yard_map.bounds()
    print(f"map: {len(yard_map.drivable)} drivable area(s), {len(yard_map.parking_spaces)} parking space(s), "
          f"{len(yard_map.obstacles)} obstacle(s), bounds x [{x0:.2f}, {x1:.2f}] y [{y0:.2f}, {y1:.2f}]")
    if args.list_spaces:
        for space in yard_map.parking_spaces:
            cx = sum(x for x, _ in space.polygon) / len(space.polygon)
            cy = sum(y for _, y in space.polygon) / len(space.polygon)
            tags = ", ".join(tag for tag in (
                "occupied" if space.occupied or space.space_id in settings.occupied_space_ids else "",
                space.parking_type,
                {1: "arrive forward", -1: "arrive reverse"}.get(space.arrival_direction, ""),
            ) if tag)
            print(f"  parking_space {space.space_id}: centre ({cx:.2f}, {cy:.2f}) {tags}")
    if args.start is None or args.goal is None:
        if not args.list_spaces:
            parser.error("--start and --goal are required to plan")
        return 0

    start = StartState(args.start[0], args.start[1], math.radians(args.start[2]), math.radians(args.hitch))
    goal = GoalPose(args.goal[0], args.goal[1], math.radians(args.goal[2]))
    space = planner.target_space(goal)
    arrival = settings.default_arrival_direction
    if space is not None and space.arrival_direction is not None:
        arrival = space.arrival_direction
    for name, state in (("start", planner.start_state(start)), ("goal", planner.goal_state(goal, arrival))):
        reason = planner.real_checker.state_invalid_reason(state, planner.real_geometry)
        if reason:
            print(f"{name} pose is not collision-free: {reason}")
    result = planner.plan(start, goal)
    print(result.summary())
    for index, segment in enumerate(result.segments):
        length = sum(math.hypot(b.trailer_x - a.trailer_x, b.trailer_y - a.trailer_y)
                     for a, b in zip(segment, segment[1:]))
        gamma = max(abs(math.degrees(math.remainder(s.truck_yaw - s.trailer_yaw, 2 * math.pi))) for s in segment)
        print(f"  segment {index + 1}: {'forward' if segment[0].velocity_mps > 0 else 'reverse'}, "
              f"{len(segment)} points, trailer path {length:.2f} m, max articulation {gamma:.1f} deg")
    if args.plot:
        _plot(planner, result, start, goal, arrival, args.plot)
        print(f"plot: {args.plot}")
    return 0 if result.success else 1


def _plot(planner, result, start, goal, arrival, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from planner_core.common import articulated_footprint_corners

    raster = planner.raster
    extent = (raster.origin_x, raster.origin_x + raster.width * raster.resolution,
              raster.origin_y, raster.origin_y + raster.height * raster.resolution)
    figure, axis = plt.subplots(figsize=(10, 10))
    axis.imshow(raster.data, origin="lower", cmap="Greys", vmin=0, vmax=150, extent=extent)
    for space in planner.yard_map.parking_spaces:
        ring = (*space.polygon, space.polygon[0])
        color = "orange" if space.space_id == result.target_space_id else (
            "darkred" if space.occupied or space.space_id in planner.settings.occupied_space_ids else "royalblue")
        axis.plot(*zip(*ring), "-", color=color, lw=0.8)
    for index, segment in enumerate(result.segments):
        color = "tab:green" if segment[0].velocity_mps > 0 else "tab:red"
        axis.plot([s.trailer_x for s in segment], [s.trailer_y for s in segment], "-", color=color, lw=1.6,
                  label=f"segment {index + 1} trailer axle ({'F' if segment[0].velocity_mps > 0 else 'R'})")
        axis.plot([s.truck_x for s in segment], [s.truck_y for s in segment], ":", color=color, lw=0.8)
    for state, color in ((planner.start_state(start), "tab:blue"), (planner.goal_state(goal, arrival), "gold")):
        corners = articulated_footprint_corners(state, planner.real_geometry)
        for body in (corners.truck, corners.trailer):
            axis.plot(*zip(*(*body, body[0])), "-", color=color, lw=1.2)
    for state in result.states[::max(1, len(result.states) // 25)]:
        corners = articulated_footprint_corners(state, planner.real_geometry)
        for body in (corners.truck, corners.trailer):
            axis.plot(*zip(*(*body, body[0])), "-", color="0.5", lw=0.3)
    axis.set_aspect("equal")
    axis.set_title(result.summary(), fontsize=9)
    if result.segments:
        axis.legend(fontsize=8)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
