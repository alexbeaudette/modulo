"""Profile-driven robot bringup, with independently runnable components.

Every vehicle/sensor/motion launch requires vehicle_profile:=/path/to/vehicle.json.
Geometry, mounting transforms, limits and device connections come from that saved
profile. An empty profile never selects hardware or a vehicle model. The rviz
component opens only a viewer and can run before a profile has been selected.

sim:=true replaces hardware with the compatible kinematic simulator. operation
is auto, manual or autonomy; available operations depend on registered adapters.
component:=all starts the selected runtime; app sessions supervise its individual
components and start planning/control only after Engage.
"""

from __future__ import annotations

import os
from math import isfinite
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter

def _share(package: str, *parts: str) -> str:
    return str(Path(get_package_share_directory(package), *parts))


def _maps_dir() -> Path | None:
    """<stack>/maps, found from this file (works with and without --symlink-install)."""
    if os.environ.get("AGILEX_MAPS"):
        return Path(os.environ["AGILEX_MAPS"])
    for parent in Path(__file__).resolve().parents:
        if (parent / "maps").is_dir() and (parent / "src").is_dir():
            return parent / "maps"
    return None


def _resolve_map(name: str) -> Path:
    candidate = Path(name).expanduser()
    if candidate.is_absolute():
        map_dir = candidate
    else:
        maps = _maps_dir()
        if maps is None:
            raise RuntimeError("cannot find the maps/ folder; set AGILEX_MAPS or pass map:=/abs/path")
        map_dir = maps / name
    if not (map_dir / "pointcloud_map.pcd").is_file():
        raise RuntimeError(f"no pointcloud_map.pcd in {map_dir}")
    return map_dir


def _map_localization_parameters(map_dir: Path) -> dict:
    """Match the scan crop to the selected map's retained wall heights."""
    metadata = map_dir / "map_metadata.yaml"
    data = {}
    if metadata.is_file():
        import yaml

        data = yaml.safe_load(metadata.read_text()) or {}
    mode = str(data.get("localization_mode", "3d")).lower()
    parameters = dict(LOCALIZATION_PROFILES.get(mode, {}))
    band = (data.get("parking") or {}).get("wall_band_m")
    if mode == "2d" and band is not None:
        try:
            if not isinstance(band, (list, tuple)) or len(band) != 2:
                raise ValueError
            low, high = map(float, band)
            if not (isfinite(low) and isfinite(high) and low < high):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{metadata}: parking.wall_band_m must be two finite increasing heights") from exc
        # Planar localization holds base_link at map z=0; the generated map's
        # absolute wall heights therefore also describe the base-frame crop.
        parameters.update(scan_min_z_m=low, scan_max_z_m=high)
    return parameters


def _check_lidar_projection(map_dir: Path, profile: dict) -> None:
    """Prevent matching corrected live Airy clouds against an old projection."""
    lidar = next((sensor for sensor in profile["sensors"] if sensor["type"] == "airy"), None)
    if lidar is None:
        return
    expected = lidar.get("lidar_projection_version", "legacy_airy_horizontal")
    metadata = map_dir / "map_metadata.yaml"
    import yaml

    data = yaml.safe_load(metadata.read_text()) or {} if metadata.is_file() else {}
    recorded = data.get("lidar_projection_version", "legacy_airy_horizontal")
    if recorded != expected:
        raise RuntimeError(
            f"{map_dir} uses Airy projection {recorded}; this robot uses {expected}. "
            "Select the map rebuilt with the corrected Airy calibration."
        )


# Scan matching settings per map type. The lab maps are a walls-only slab
# (floor and ceiling removed), so scans are cut to the wall band and the pose
# is matched in x, y, yaw only. Generated maps supply their exact wall band;
# 0..2 m is the legacy lab-map fallback. The 3D map keeps ground and ramps.
LOCALIZATION_PROFILES = {
    "2d": {"planar_mode": True, "scan_min_z_m": 0.0, "scan_max_z_m": 2.0},
    "3d": {},
}


COMPONENTS = ("all", "tf", "can", "base", "imu", "lidar", "localization", "planning",
              "control", "hitch", "visualization", "sim", "joy", "rviz", "slam")


def _rviz_environment(rendering="auto"):
    # Use XWayland when available; preserve an explicitly chosen Qt backend.
    wayland = os.environ.get("XDG_SESSION_TYPE") == "wayland" or os.environ.get("WAYLAND_DISPLAY")
    if rendering not in ("auto", "hardware", "software"):
        raise RuntimeError("rviz_rendering must be auto, hardware or software")
    # RViz's pose/goal tools assume one screen pixel per Qt pixel. With Qt's
    # high-DPI scaling (fractional or font scaling) the arrows land away from the
    # cursor and the view looks zoomed out, so render 1:1; text sized in points
    # still follows the desktop's font DPI.
    environment = {"QT_ENABLE_HIGHDPI_SCALING": "0", "QT_AUTO_SCREEN_SCALE_FACTOR": "0", "QT_SCALE_FACTOR": "1"}
    if wayland and os.environ.get("DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
        environment["QT_QPA_PLATFORM"] = "xcb"
    # auto keeps the computer's own OpenGL driver, which presents frames in sync
    # under XWayland. Mesa's software renderer flickered there constantly (lab
    # T14s, Wayland); keep it only as an explicit fallback for a misbehaving GPU.
    if rendering != "auto":
        software = rendering == "software"
        environment["LIBGL_ALWAYS_SOFTWARE"] = "1" if software else "0"
    else:
        software = os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1"
    # GLVND hands GLX to the GPU vendor's library, and NVIDIA's ignores
    # LIBGL_ALWAYS_SOFTWARE: select Mesa too, or "software" still renders on the GPU.
    if software and "__GLX_VENDOR_LIBRARY_NAME" not in os.environ:
        environment["__GLX_VENDOR_LIBRARY_NAME"] = "mesa"
    return environment


def _supervise(actions):
    handlers = [RegisterEventHandler(OnProcessExit(
        target_action=action,
        on_exit=[EmitEvent(event=Shutdown(reason="A component process exited"))],
    )) for action in actions if isinstance(action, Node)]
    return handlers + actions


def _setup(context) -> list:
    arg = lambda name: LaunchConfiguration(name).perform(context)
    flag = lambda name: arg(name).lower() in ("true", "1", "yes")
    component = arg("component")
    if component not in COMPONENTS:
        raise RuntimeError(f"unknown component {component}; choose {', '.join(COMPONENTS)}")
    if component == "rviz":
        return _supervise([Node(package="rviz2", executable="rviz2", name="rviz2",
            additional_env=_rviz_environment(context.launch_configurations.get("rviz_rendering", "auto")),
            arguments=["-d", _share("agilex_bringup", "rviz", "agilex.rviz")])])
    sim, trailer = flag("sim"), flag("trailer")
    profile_path = context.launch_configurations.get("vehicle_profile", "")
    if not profile_path:
        raise RuntimeError("Select a saved vehicle profile (vehicle_profile:=/path/to/vehicle.json)")
    from agilex_bringup.vehicle_profiles import load_profile, parameter_overrides, robot_description
    from agilex_bringup.vehicle_runtime import resolve_runtime
    profile = load_profile(profile_path)
    operation = context.launch_configurations.get("operation", "auto")
    if operation == "auto":
        operation = "manual" if profile["kinematics"] == "differential" and not sim else "autonomy"
    runtime = resolve_runtime(profile, mode="simulation" if sim else "robot", trailer=trailer, operation=operation)
    runtime.require_supported()
    if operation in ("manual", "mapping"):
        return _manual_actions(profile, runtime, component, profile_path)
    if profile["kinematics"] == "differential":
        return _differential_actions(context, profile, runtime, component, sim)
    from agilex_bringup.session import default_planner, planner_options, controller_options
    overrides = parameter_overrides(profile, trailer=trailer)
    selected = lambda name: component in ("all", name)
    actions = []
    map_dir = None
    if component in ("all", "localization", "planning", "visualization"):
        map_dir = _resolve_map(arg("map"))
    if selected("tf"):
        actions.append(Node(package="robot_state_publisher", executable="robot_state_publisher",
                            name="robot_state_publisher",
                            parameters=[{"robot_description": robot_description(profile, trailer=trailer)}]))
    planner = context.launch_configurations.get("planner", "auto")
    if planner == "auto":
        planner = default_planner(trailer)
    if planner not in planner_options("simulation" if sim else "robot", trailer):
        raise RuntimeError(f"Planner {planner} is incompatible with this mode and trailer setting")
    hybrid_astar = planner == "truck_hybrid_astar"
    if selected("planning"):
        osm = map_dir / "lanelet2_map.osm"
        if planner in ("truck_hybrid_astar", "v5_planner") and not osm.is_file():
            raise RuntimeError(f"{planner} needs reviewed drivable geometry: missing {osm}")
        map_specific = map_dir / f"{planner}.param.yaml"
        package = "truck_hybrid_astar" if hybrid_astar else "planner"
        params = arg("planner_param_file") or (
            str(map_specific) if map_specific.is_file() else _share(package, "config", f"{planner}.param.yaml")
        )
        planning = overrides["planning"] if hybrid_astar else overrides["paired_planning"]
        if planner == "straight_line_planner":
            planning = {**planning, "velocity_mps": _smoke_test_speed(params, profile)}
        # Explicit namespace makes launch_ros emit node-specific parameter files;
        # otherwise an older node-specific tuning file can beat profile overrides.
        actions.append(Node(package=package, executable="truck_hybrid_astar_node" if hybrid_astar else planner,
                            name="planner", namespace="/", output="screen",
                            parameters=[params, {"map_file" if hybrid_astar else "lanelet2_map_path": str(osm)}, planning]))
    if selected("control"):
        controller = arg("controller")
        expected = controller_options(trailer)
        if controller == "auto":
            controller = expected[0]
        if controller not in expected:
            raise RuntimeError(f"controller {controller} is incompatible with trailer:={str(trailer).lower()}; use {' or '.join(expected)}")
        if controller == "truck_mpc":
            overrides["control"]["min_acceleration_mps2"] = -profile["limits"]["acceleration"]
        elif controller in ("truck_lqr", "truck_trailer_lqr"):
            overrides["control"]["gain_floor_mps"] = min(.05, profile["limits"]["forward_speed"], profile["limits"]["reverse_speed"])
        reference = {} if controller == "truck_trailer_mpc" else {
            "reference_format": "hybrid_astar" if hybrid_astar else "agilex",
            "reference_trajectory_topic": "/planning/hybrid_astar/trajectory" if hybrid_astar else "/planning/planner/trajectory"}
        actions.append(Node(package=controller, executable=controller, name=controller, namespace="/",
                            output="screen", parameters=[_share(controller, "config", f"{controller}.param.yaml"),
                                reference, overrides["control"]]))
    if selected("visualization"):
        actions.append(Node(package="agilex_localization", executable="map_cloud_publisher", name="map_cloud_publisher",
                            parameters=[{"map_pcd_path": str(map_dir / "pointcloud_map.pcd")}]))
        actions.append(Node(package="agilex_bringup", executable="viz", name="agilex_viz",
                            parameters=[{"trailer": trailer}, overrides["viz"]]))
        goal_description = robot_description(profile, static=True, trailer=trailer)
        # A static copy under goal/: viz_node places goal/base_link at the goal.
        actions.append(Node(package="robot_state_publisher", executable="robot_state_publisher",
                            name="goal_state_publisher", namespace="goal",
                            parameters=[{"robot_description": goal_description,
                                         "frame_prefix": "goal/"}]))
    if component == "rviz" or (selected("visualization") and flag("rviz")):
        actions.append(Node(package="rviz2", executable="rviz2", name="rviz2",
                            additional_env=_rviz_environment(context.launch_configurations.get("rviz_rendering", "auto")),
                            arguments=["-d", _share("agilex_bringup", "rviz", "agilex.rviz")]))
    if sim:
        if selected("sim"):
            sim_overrides = {"trailer_enabled": trailer, **overrides.get("sim", {})}
            steer_delay = LaunchConfiguration("steer_delay_s", default="").perform(context)
            if steer_delay:
                sim_overrides["steer_delay_s"] = float(steer_delay)
            actions.append(Node(package="agilex_sim", executable="sim", name="agilex_sim", namespace="/", output="screen",
                                parameters=[_share("agilex_sim", "config", "sim.param.yaml"), sim_overrides]))
        return _supervise(actions)
    if any(selected(name) for name in ("can", "imu", "lidar")):
        for spec in runtime.nodes:
            if selected(spec.component):
                actions.append(_driver_node(spec, {"receive_only": flag("receive_only")} if spec.component == "can" else {}))
    if selected("lidar"):
        # Obstacle points for the V5 planner's collision stop: the scan without floor, truck and trailer.
        actions.append(Node(package="lidar_obstacles", executable="lidar_obstacles", name="lidar_obstacles",
                            output="screen",
                            parameters=[_share("lidar_obstacles", "config", "lidar_obstacles.param.yaml"),
                                        {"trailer": trailer, **overrides["obstacles"]}]))
    if selected("localization"):
        localization = arg("localization")
        if localization not in ("scan_matching", "dead_reckoning"):
            raise RuntimeError("localization must be scan_matching or dead_reckoning")
        actions.append(Node(package="agilex_localization", executable="localization", name="localization", output="screen",
                            parameters=[_share("agilex_localization", "config", "localization.param.yaml"),
                                        {"map_pcd_path": str(map_dir / "pointcloud_map.pcd"),
                                         "scan_matching_enabled": localization == "scan_matching",
                                         **overrides["localization"],
                                         **_map_localization_parameters(map_dir)}]))
    if selected("hitch") and trailer:
        calibration_file = str((_maps_dir().parent if _maps_dir() else Path.cwd()) / "config" / "hitch_calibration.yaml")
        actions.append(Node(package="lidar_hitch_angle", executable="hitchangle_filtered", name="hitch_angle_estimator", output="screen",
                            parameters=[_share("lidar_hitch_angle", "config", "lidar_hitch_angle.param.yaml"),
                                        {"calibration_file": calibration_file, **overrides["hitch"]}]))
    if selected("joy") and flag("joy"):
        actions.append(Node(package="joy", executable="joy_node", name="joy_node"))
    return _supervise([LogInfo(msg=f"agilex component={component}, sim={sim}, trailer={trailer}")] + actions)


def _smoke_test_speed(parameter_file, profile):
    """Keep the configured travel direction while respecting profile limits."""
    import math
    import yaml
    values = yaml.safe_load(Path(parameter_file).read_text()) or {}
    speed = .3
    for section in ("/**", "planner", "/planner"):
        speed = values.get(section, {}).get("ros__parameters", {}).get("velocity_mps", speed)
    speed = float(speed)
    if not math.isfinite(speed):
        raise RuntimeError("Straight-line speed must be finite")
    limit = profile["limits"]["forward_speed" if speed >= 0 else "reverse_speed"]
    return math.copysign(min(abs(speed), limit), speed)


def _differential_actions(context, profile, runtime, component, simulation):
    from agilex_bringup.vehicle_profiles import parameter_overrides, robot_description

    selected = lambda name: component in ("all", name)
    arg = lambda name: context.launch_configurations.get(name, "")
    if component not in ("all", "planning", "control", "rviz", *runtime.components):
        raise RuntimeError(f"{component} is not part of this differential session")
    if arg("planner") not in ("", "auto", "differential_planner"):
        raise RuntimeError("Differential autonomy requires differential_planner")
    if arg("controller") not in ("", "auto", "differential_controller"):
        raise RuntimeError("Differential autonomy requires differential_controller")
    overrides = parameter_overrides(profile)
    sensor_localization = any(spec.name == "localization" for spec in runtime.nodes)
    needs_map = component in ("all", "planning", "control", "visualization") or (selected("localization") and sensor_localization)
    map_dir = _resolve_map(arg("map")) if needs_map else None
    if not simulation and map_dir is not None and component in ("all", "localization", "planning"):
        _check_lidar_projection(map_dir, profile)
    actions = []
    for spec in runtime.nodes:
        if not selected(spec.component):
            continue
        parameters = {}
        if spec.name == "localization":
            mode = arg("localization") or "scan_matching"
            if mode not in ("scan_matching", "dead_reckoning"):
                raise RuntimeError("localization must be scan_matching or dead_reckoning")
            matching = spec.parameters["scan_matching_enabled"] and mode == "scan_matching"
            cloud = map_dir / "pointcloud_map.pcd"
            if matching and not cloud.is_file():
                raise RuntimeError(f"LiDAR localization needs {cloud}; record and create a map first")
            parameters = {**_map_localization_parameters(map_dir),
                          **overrides["localization"], "map_pcd_path": str(cloud) if matching else "",
                          "scan_matching_enabled": matching}
        actions.append(_driver_node(spec, parameters))
    if selected("planning"):
        map_file = map_dir / "planning_occupancy.yaml"
        if not map_file.is_file():
            map_file = map_dir / "lanelet2_map.osm"
        if not map_file.is_file():
            map_file = map_dir / "map.yaml"
        if not map_file.is_file():
            raise RuntimeError(f"Differential planner needs lanelet2_map.osm or map.yaml in {map_dir}")
        actions.append(Node(package="differential_planner", executable="differential_planner", name="planner",
                            output="screen", parameters=[*([arg("planner_param_file")] if arg("planner_param_file") else []),
                                                        {"map_file": str(map_file), **overrides["planning"],
                                                         "live_mapping": not simulation and any(node.component == "lidar" for node in runtime.nodes),
                                                         "obstacle_min_z": _map_localization_parameters(map_dir).get("scan_min_z_m", .25),
                                                         "obstacle_max_z": _map_localization_parameters(map_dir).get("scan_max_z_m", 1.5),
                                                         "self_return_boxes": overrides["obstacles"]["self_return_boxes"],
                                                         "footprint_model": "oriented_rectangle" if
                                                         (map_dir / "planning_occupancy.yaml").is_file() else "circle"}]))
    if selected("control"):
        actions.append(Node(package="differential_controller", executable="differential_controller",
                            name="differential_controller", output="screen", parameters=[{
                                **overrides["control"], "require_session": not simulation,
                                "footprint_model": "oriented_rectangle" if
                                (map_dir / "planning_occupancy.yaml").is_file() else "circle",
                                "require_lidar": any(node.component == "lidar" for node in runtime.nodes)}]))
    if selected("lidar") and not simulation and any(node.component == "lidar" for node in runtime.nodes):
        g = profile["geometry"]
        actions.append(Node(package="lidar_obstacles", executable="lidar_obstacles", name="lidar_obstacles",
                            output="screen", parameters=[_share("lidar_obstacles", "config", "lidar_obstacles.param.yaml"), {
                                "trailer": False, "truck_wheelbase": 0.,
                                "truck_front_overhang": float(g["length"] - g["rear_overhang"]),
                                "truck_rear_overhang": float(g["rear_overhang"]),
                                "truck_width": float(max(g["width"], g["track_width"] + g["wheel_width"])),
                                **overrides["obstacles"]}]))
    if selected("visualization"):
        actions.extend([
            Node(package="robot_state_publisher", executable="robot_state_publisher", name="robot_state_publisher",
                 parameters=[{"robot_description": robot_description(profile)}]),
            Node(package="robot_state_publisher", executable="robot_state_publisher", name="goal_state_publisher",
                 namespace="goal", parameters=[{"robot_description": robot_description(profile, static=True), "frame_prefix": "goal/"}]),
            Node(package="agilex_localization", executable="map_cloud_publisher", name="map_cloud_publisher",
                 parameters=[{"map_pcd_path": str(map_dir / "pointcloud_map.pcd")}]),
            Node(package="agilex_bringup", executable="viz", name="agilex_viz",
                 parameters=[{"trailer": False, **overrides["viz"]}]),
        ])
    if component == "rviz" or (selected("visualization") and arg("rviz").lower() in ("true", "1", "yes")):
        actions.append(Node(package="rviz2", executable="rviz2", name="rviz2",
                            additional_env=_rviz_environment(arg("rviz_rendering") or "auto"),
                            arguments=["-d", _share("agilex_bringup", "rviz", "agilex.rviz")]))
    return _supervise(actions)


def _manual_actions(profile, runtime, component, profile_path=""):
    """Manual sessions need neither a map nor an autonomous planner/controller."""
    from agilex_bringup.vehicle_profiles import robot_description

    selected = lambda name: (name in runtime.components if component == "all" else component == name)
    actions = []
    lifecycle = []
    for spec in runtime.nodes:
        if not selected(spec.component):
            continue
        if spec.name == "slam_bridge":
            actions.append(_driver_node(spec, {
                "vehicle_profile": profile_path, "maps_root": str((_maps_dir() or Path.cwd() / "maps") / "generated")}))
        elif spec.name == "slam_toolbox" and os.environ.get("ROS_DISTRO") != "humble":
            from launch_ros.actions import LifecycleNode
            from launch_ros.event_handlers import OnStateTransition
            from launch_ros.events.lifecycle import ChangeState
            from launch.events import matches_action
            from launch.event_handlers import OnProcessStart
            from lifecycle_msgs.msg import Transition
            node = LifecycleNode(package=spec.package, executable=spec.executable, name=spec.name,
                                 namespace="", output="screen",
                                 parameters=[_share(*path) for path in spec.parameter_files])
            actions.append(node)
            lifecycle.extend([
                RegisterEventHandler(OnProcessStart(target_action=node, on_start=[EmitEvent(event=ChangeState(
                    lifecycle_node_matcher=matches_action(node), transition_id=Transition.TRANSITION_CONFIGURE))])),
                RegisterEventHandler(OnStateTransition(target_lifecycle_node=node, start_state="configuring",
                    goal_state="inactive", entities=[EmitEvent(event=ChangeState(
                        lifecycle_node_matcher=matches_action(node), transition_id=Transition.TRANSITION_ACTIVATE))])),
            ])
        else:
            actions.append(_driver_node(spec))
    if selected("visualization"):
        # No measured wheel angles/pose yet. A fixed model accurately displays
        # the configured rig in base_link without publishing fictitious odometry.
        actions.append(Node(package="robot_state_publisher", executable="robot_state_publisher",
                            name="robot_state_publisher", parameters=[{
                                "robot_description": robot_description(profile, static=True)}]))
    if component != "all" and component not in (*runtime.components, *(spec.component for spec in runtime.nodes)):
        raise RuntimeError(f"{component} is not part of this manual session")
    return lifecycle + _supervise(actions)


def _driver_node(spec, overrides=None):
    parameters = {**spec.parameters,
                  **{name: _share(*path) for name, path in spec.parameter_paths}, **(overrides or {})}
    return Node(package=spec.package, executable=spec.executable, name=spec.name, output="screen",
                parameters=[*[_share(*path) for path in spec.parameter_files], parameters])


def generate_launch_description() -> LaunchDescription:
    args = {
        "vehicle_profile": ("", "required saved vehicle profile JSON path"),
        "operation": ("auto", "auto | autonomy | manual | mapping; supported operations depend on the vehicle"),
        "component": ("all", "all or one independently runnable subsystem"),
        "receive_only": ("false", "CAN telemetry only; never transmit or request control"),
        "sim": ("false", "true: simulator instead of the robot"),
        "steer_delay_s": ("", "simulator steering dead time in seconds; empty uses sim.param.yaml"),
        "trailer": ("false", "attach the trailer configured in the saved vehicle profile"),
        "planner": ("auto", "auto | truck_hybrid_astar | v5_planner | planner | straight_line_planner | differential_planner"),
        "controller": ("auto", "auto | truck_mpc | truck_trailer_mpc | truck_lqr | truck_trailer_lqr | differential_controller"),
        "map": ("lab_T_map_oct_21", "map folder under maps/, or an absolute path"),
        "localization": ("scan_matching", "scan_matching | dead_reckoning (real robot only)"),
        "rviz": ("true", "start RViz"),
        "rviz_rendering": ("auto", "auto | hardware | software; auto keeps the computer's own OpenGL driver"),
        "joy": ("false", "start joy_node for the joystick deadman"),
        "planner_param_file": ("", "override the planner parameter file"),
        "use_sim_time": ("false", "true when replaying a bag with --clock"),
    }
    blas = [SetEnvironmentVariable(name, "1") for name in
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")]
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=text)
         for name, (default, text) in args.items()]
        + blas
        + [SetParameter(name="use_sim_time", value=LaunchConfiguration("use_sim_time"))]
        + [OpaqueFunction(function=_setup)]
    )
