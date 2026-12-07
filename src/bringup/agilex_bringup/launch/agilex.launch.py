"""The whole stack in one launch.

    ros2 launch agilex_bringup agilex.launch.py                      # real robot, trailer, V5 planner
    ros2 launch agilex_bringup agilex.launch.py sim:=true            # simulator instead of the robot
    ros2 launch agilex_bringup agilex.launch.py trailer:=false planner:=straight_line_planner

Arguments (all optional):
    sim           false | true      true: agilex_sim replaces the vehicle, sensors and localization
    trailer       true  | false     trailer attached, including hitch-angle estimator
    controller    auto | truck_mpc | truck_trailer_mpc | truck_lqr | truck_trailer_lqr |
                  thesis_lqr | thesis_baseline_mpc | thesis_new_mpc
                  must match trailer setting; auto retains the MPC defaults
    planner       auto | truck_hybrid_astar | v5_planner | cpp_v5_planner | planner | straight_line_planner
                  auto: C++ V5 with trailer, Hybrid A* without trailer
    map           map folder name under maps/, or an absolute path
    localization  scan_matching | dead_reckoning     (real robot only)
    rviz_rendering auto | hardware | software   auto: the computer's own OpenGL driver
    rviz          true | false
    joy           false | true      start joy_node for the vehicle node's joystick deadman
    can_interface can1              (real robot only)
    imu_port      /dev/ttyUSB_IMU      (real robot only)
    max_speed_mps 0.05 to 0.50       autonomous limit; empty keeps package defaults
    planner_param_file              override the planner's parameter file
    use_sim_time  false | true      replaying a bag with `ros2 bag play --clock`
    component     all | tf | can | imu | lidar | localization | planning | control |
                  hitch | visualization | sim | joy    one subsystem at a time
                  rviz: only the RViz window (the GUI keeps it open across sessions)
    receive_only  false | true      true: CAN telemetry only, including shutdown

Every node gets single-threaded BLAS: multithreaded OpenBLAS made the MPC's
small matrix products ~17x slower (see the truck-trailer MPC launch notes), and
it must be set in the process environment, before numpy loads.
"""

from __future__ import annotations

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter

PLANNERS = ("truck_hybrid_astar", "v5_planner", "cpp_v5_planner", "planner", "straight_line_planner")

# Sensor mounting relative to base_link (truck rear-axle centre on the ground),
# Translation from the sensor-kit calibration. LiDAR yaw is a
# December 2 observation trial: four labelled +/-30 and +/-45 degree captures
# imply -1.41 to -1.69 degrees. Validate both sides and the box before driving.
STATIC_TRANSFORMS = {
    "lidar": (0.82, 0.0, 0.305, 0.0, 0.0, -0.026179938779914945),  # -1.5 deg
    "imu_link": (0.0, 0.0, 0.15, 0.0, 0.0, 0.0),
}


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


def _map_localization_mode(map_dir: Path) -> str:
    """'2d' or '3d' from the map's map_metadata.yaml (default 3d)."""
    metadata = map_dir / "map_metadata.yaml"
    if metadata.is_file():
        import yaml

        mode = (yaml.safe_load(metadata.read_text()) or {}).get("localization_mode", "3d")
        return str(mode).lower()
    return "3d"


# Scan matching settings per map type. The lab maps are a walls-only slab
# (floor and ceiling removed), so scans are cut to the wall band and the pose
# is matched in x, y, yaw only. The 3D map keeps the ground and its ramps.
LOCALIZATION_PROFILES = {
    "2d": {"planar_mode": True, "scan_min_z_m": 0.0, "scan_max_z_m": 2.0},
    "3d": {},
}


COMPONENTS = ("all", "tf", "can", "imu", "lidar", "localization", "planning",
              "control", "hitch", "visualization", "sim", "joy", "rviz")


def _robot_description(trailer: bool, static: bool = False) -> str:
    """agilex_description's model; static fixes every joint (goal preview)."""
    import xacro

    path = _share("agilex_description", "urdf", "agilex.urdf.xacro")
    mappings = {"trailer": str(trailer).lower(), "static": str(static).lower()}
    return xacro.process_file(path, mappings=mappings).toxml()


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


def _pedestrian_truck_body(parameter_file):
    """Resolve the planner node's body settings, including wildcard overrides."""
    import yaml
    data = yaml.safe_load(Path(parameter_file).read_text())
    if not isinstance(data, dict) or not set(data).issubset({'/**', 'planner', '/planner'}):
        raise RuntimeError('pedestrian geometry requires /** or /planner parameter sections')
    body = {'length': 1.10, 'width': .74, 'rear_overhang': .15}
    margin = .10
    found = False
    for key in ('/**', 'planner', '/planner'):
        if key not in data:
            continue
        values = data[key]['ros__parameters']
        margin = values.get('planner.collision_margin', values.get('planner', {}).get('collision_margin', margin))
        found = True
        for name in body:
            body[name] = values.get('vehicle.'+name, values.get('vehicle', {}).get(name, body[name]))
    if not found:
        raise RuntimeError('cannot resolve active planner geometry for pedestrian forecasts')
    from agilex_bringup.pedestrian_runtime import TruckBody
    TruckBody(**body)  # validate before starting any motion process
    from agilex_bringup.obstacle_layer import finite
    finite('planner collision margin', margin, minimum=0)
    return {'planner_collision_margin': float(margin), **{'truck_'+name: value for name, value in body.items()}}


def _pedestrian_rig_body(parameter_file):
    import yaml
    from agilex_bringup.pedestrian_runtime import ArticulatedBody, TruckBody
    data = yaml.safe_load(Path(parameter_file).read_text())
    if not isinstance(data, dict) or not set(data).issubset({'/**', 'planner', '/planner'}):
        raise RuntimeError('pedestrian geometry requires /** or /planner parameter sections')
    values = {}
    for key in ('/**', 'planner', '/planner'):
        if key in data:
            values.update(data[key]['ros__parameters'])
    # Same explicit defaults as the Hunter V5 adapters, never thesis geometry.
    l1, l1c, l2 = (values.get(k, v) for k, v in (('l1', .65), ('l1c', .28), ('l2', 2.75)))
    width, front, rear = (values.get(k, v) for k, v in
        (('truck_width', .74), ('truck_front_overhang', .30), ('truck_rear_overhang', .15)))
    tw, tf, tr = (values.get(k, v) for k, v in
        (('trailer_width', .62), ('trailer_front_overhang', .395), ('trailer_rear_overhang', .51)))
    ArticulatedBody(TruckBody(l1+front+rear, width, rear), TruckBody(l2+tf+tr, tw, tr), l1c, l2)
    from agilex_bringup.obstacle_layer import finite
    margin = values.get('collision_margin', .10)
    finite('planner collision margin', margin, minimum=0)
    return dict(truck_length=l1+front+rear, truck_width=width, truck_rear_overhang=rear,
                hitch_offset=l1c, trailer_wheelbase=l2, trailer_width=tw,
                trailer_front_overhang=tf, trailer_rear_overhang=tr, planner_collision_margin=float(margin))


def _setup(context) -> list:
    arg = lambda name: LaunchConfiguration(name).perform(context)
    flag = lambda name: arg(name).lower() in ("true", "1", "yes")
    component = arg("component")
    if component not in COMPONENTS:
        raise RuntimeError(f"unknown component {component}; choose {', '.join(COMPONENTS)}")
    sim, trailer = flag("sim"), flag("trailer")
    speed_text = LaunchConfiguration("max_speed_mps", default="").perform(context)
    max_speed = None
    if speed_text:
        from agilex_bringup.speed_limits import validate_max_speed
        max_speed = validate_max_speed(float(speed_text))
    selected = lambda name: component in ("all", name)
    actions = []
    map_dir = None
    pedestrian_config = LaunchConfiguration("pedestrian_config", default=os.environ.get("AGILEX_PEDESTRIAN_CONFIG", "")).perform(context)
    # Humble's ros2 launch CLI rejects empty argument values. Managed sessions
    # use this explicit sentinel to override an inherited environment setting.
    if pedestrian_config == "disabled":
        pedestrian_config = ""
    pedestrian_enabled = bool(pedestrian_config) and component in ("all", "planning", "control")
    if component in ("all", "localization", "planning", "visualization") or pedestrian_enabled:
        map_dir = _resolve_map(arg("map"))
    if selected("tf"):
        for child, (x, y, z, roll, pitch, yaw) in STATIC_TRANSFORMS.items():
            actions.append(Node(
                package="tf2_ros", executable="static_transform_publisher", name=f"tf_base_link_{child}",
                arguments=["--x", str(x), "--y", str(y), "--z", str(z), "--roll", str(roll),
                           "--pitch", str(pitch), "--yaw", str(yaw),
                           "--frame-id", "base_link", "--child-frame-id", child],
            ))
    planner = context.launch_configurations.get("planner", "auto")
    if planner == "auto":
        planner = "cpp_v5_planner" if trailer else "truck_hybrid_astar"
    if planner not in PLANNERS:
        raise RuntimeError(f"unknown planner {planner}")
    if planner == "truck_hybrid_astar" and trailer:
        raise RuntimeError("truck_hybrid_astar requires trailer:=false")
    if pedestrian_enabled:
        from agilex_bringup.pedestrian_node import load_runtime_config
        if planner not in ('truck_hybrid_astar', 'v5_planner', 'cpp_v5_planner'):
            raise RuntimeError('pedestrian protection requires Truck Hybrid A*, V5 or C++ V5')
        settings, _ = load_runtime_config(pedestrian_config, map_id=arg("map"),
                                          map_file=map_dir / "lanelet2_map.osm")
        if settings.get("deployment") != ("simulation" if sim else "robot_experiment"):
            raise RuntimeError("pedestrian configuration deployment must match simulation or robot_experiment")
    if selected("planning"):
        if planner in ("v5_planner", "cpp_v5_planner") and not trailer:
            raise RuntimeError(f"{planner} requires trailer:=true; use truck_hybrid_astar or straight_line_planner")
        osm = map_dir / "lanelet2_map.osm"
        if planner in ("v5_planner", "cpp_v5_planner", "truck_hybrid_astar") and not osm.is_file():
            raise RuntimeError(f"{planner} needs reviewed drivable geometry: missing {osm}")
        map_specific = map_dir / f"{planner}.param.yaml"
        package = planner if planner in ("truck_hybrid_astar", "cpp_v5_planner") else "planner"
        params = arg("planner_param_file") or (
            str(map_specific) if map_specific.is_file() else _share(package, "config", f"{planner}.param.yaml")
        )
        speed_parameters = {}
        if max_speed is not None:
            from agilex_bringup.speed_limits import planner_speed_parameters
            speed_parameters = planner_speed_parameters(planner, max_speed, params)
        actions.append(Node(package=package,
                            executable="truck_hybrid_astar_node" if planner == "truck_hybrid_astar" else planner,
                            name="planner", output="screen",
                            parameters=[params, {"map_file" if planner == "truck_hybrid_astar" else "lanelet2_map_path": str(osm),
                                                **speed_parameters},
                                        *([{"pedestrian_safety_enabled": True}] if pedestrian_enabled else [])]))
    if selected("control"):
        controller = arg("controller")
        thesis_controllers = ("thesis_lqr", "thesis_baseline_mpc", "thesis_new_mpc")
        expected = ("truck_trailer_mpc", "truck_trailer_lqr", *thesis_controllers) if trailer else ("truck_mpc", "truck_lqr")
        if controller == "auto":
            controller = expected[0]
        if controller not in expected:
            raise RuntimeError(f"controller {controller} is incompatible with trailer:={str(trailer).lower()}; use {' or '.join(expected)}")
        speed_parameters = {"max_speed_mps": max_speed} if max_speed is not None else {}
        if controller == "thesis_new_mpc" and max_speed is not None:
            speed_parameters["stagewise_minimum_moving_speed_mps"] = min(.1, max_speed)
        if pedestrian_enabled:
            package = planner if planner in ('truck_hybrid_astar', 'cpp_v5_planner') else 'planner'
            planner_params = arg('planner_param_file') or str(map_dir / f'{planner}.param.yaml')
            if not Path(planner_params).is_file():
                planner_params = _share(package, 'config', f'{planner}.param.yaml')
            body = _pedestrian_rig_body(planner_params) if trailer else _pedestrian_truck_body(planner_params)
            actions.append(Node(package='agilex_bringup', executable='pedestrian_supervisor',
                                name='pedestrian_supervisor', output='screen', parameters=[{
                                    'configuration_file': str(Path(pedestrian_config).resolve()),
                                    'map_id': arg('map'), 'map_file': str(map_dir / 'lanelet2_map.osm'),
                                    'trailer': trailer,
                                    'reference_format': 'agilex' if trailer else 'hybrid_astar', **body}]))
        if trailer:
            package = "thesis_controllers" if controller in thesis_controllers else controller
            actions.append(Node(
                package=package, executable=controller,
                name=controller, namespace=controller, output="screen",
                parameters=[_share(package, "config", "thesis_controllers.param.yaml"
                                   if controller in thesis_controllers else f"{controller}.param.yaml"),
                            {"pedestrian_safety_enabled": pedestrian_enabled, **speed_parameters}],
            ))
        else:
            actions.append(Node(package=controller, executable=controller, name=controller,
                                output="screen", parameters=[_share(controller, "config", f"{controller}.param.yaml"),
                                    {"reference_format": "hybrid_astar" if planner == "truck_hybrid_astar" else "agilex",
                                     "reference_trajectory_topic": "/planning/hybrid_astar/trajectory" if planner == "truck_hybrid_astar" else "/planning/planner/trajectory",
                                     **({"pedestrian_safety_enabled": True} if pedestrian_enabled else {}), **speed_parameters}]))
    if selected("visualization"):
        actions.append(Node(package="agilex_localization", executable="map_cloud_publisher", name="map_cloud_publisher",
                            parameters=[{"map_pcd_path": str(map_dir / "pointcloud_map.pcd")}]))
        actions.append(Node(package="agilex_bringup", executable="viz", name="agilex_viz", parameters=[{"trailer": trailer}]))
        actions.append(Node(package="robot_state_publisher", executable="robot_state_publisher",
                            name="robot_state_publisher",
                            parameters=[{"robot_description": _robot_description(trailer)}]))
        # A static copy under goal/: viz_node places goal/base_link at the goal.
        actions.append(Node(package="robot_state_publisher", executable="robot_state_publisher",
                            name="goal_state_publisher", namespace="goal",
                            parameters=[{"robot_description": _robot_description(trailer, static=True),
                                         "frame_prefix": "goal/"}]))
    if component == "rviz" or (selected("visualization") and flag("rviz")):
        actions.append(Node(package="rviz2", executable="rviz2", name="rviz2",
                            additional_env=_rviz_environment(context.launch_configurations.get("rviz_rendering", "auto")),
                            arguments=["-d", _share("agilex_bringup", "rviz", "agilex.rviz")]))
    if sim:
        if selected("sim"):
            sim_overrides = {"trailer_enabled": trailer}
            if max_speed is not None:
                sim_overrides["max_speed"] = max_speed
            steer_delay = LaunchConfiguration("steer_delay_s", default="").perform(context)
            if steer_delay:
                sim_overrides["steer_delay_s"] = float(steer_delay)
            actions.append(Node(package="agilex_sim", executable="sim", name="agilex_sim", output="screen",
                                parameters=[_share("agilex_sim", "config", "sim.param.yaml"), sim_overrides]))
        return _supervise(actions)
    if selected("can"):
        actions.append(Node(package="agilex_vehicle", executable="hunter_can", name="hunter_can", output="screen",
                            parameters=[_share("agilex_vehicle", "config", "hunter_can.param.yaml"),
                                        {"can_interface": arg("can_interface"), "receive_only": flag("receive_only")},
                                        *([{"max_speed_mps": max_speed}] if max_speed is not None else [])]))
    if selected("imu"):
        actions.append(Node(package="agilex_vehicle", executable="wt905_imu", name="wt905_imu", output="screen",
                            parameters=[_share("agilex_vehicle", "config", "wt905_imu.param.yaml"), {"port": arg("imu_port")}]))
    if selected("lidar"):
        actions.append(Node(package="rslidar_sdk", executable="rslidar_sdk_node", name="rslidar_sdk_node", output="screen",
                            parameters=[{"config_path": _share("agilex_bringup", "config", "rslidar_helios.yaml")}]))
        # Obstacle points for the V5 planner's collision stop: the scan without floor, truck and trailer.
        actions.append(Node(package="lidar_obstacles", executable="lidar_obstacles", name="lidar_obstacles",
                            output="screen",
                            parameters=[_share("lidar_obstacles", "config", "lidar_obstacles.param.yaml"),
                                        {"trailer": trailer}]))
    if selected("localization"):
        localization = arg("localization")
        if localization not in ("scan_matching", "dead_reckoning"):
            raise RuntimeError("localization must be scan_matching or dead_reckoning")
        map_mode = _map_localization_mode(map_dir)
        actions.append(Node(package="agilex_localization", executable="localization", name="localization", output="screen",
                            parameters=[_share("agilex_localization", "config", "localization.param.yaml"),
                                        {"map_pcd_path": str(map_dir / "pointcloud_map.pcd"),
                                         "scan_matching_enabled": localization == "scan_matching",
                                         **LOCALIZATION_PROFILES.get(map_mode, {})}]))
    if selected("hitch") and trailer:
        calibration_file = str((_maps_dir().parent if _maps_dir() else Path.cwd()) / "config" / "hitch_calibration.yaml")
        actions.append(Node(package="lidar_hitch_angle", executable="hitchangle_filtered", name="hitch_angle_estimator", output="screen",
                            parameters=[_share("lidar_hitch_angle", "config", "lidar_hitch_angle.param.yaml"),
                                        {"calibration_file": calibration_file}]))
    if selected("joy") and flag("joy"):
        actions.append(Node(package="joy", executable="joy_node", name="joy_node"))
    return _supervise([LogInfo(msg=f"agilex component={component}, sim={sim}, trailer={trailer}")] + actions)


def generate_launch_description() -> LaunchDescription:
    args = {
        "component": ("all", "all or one independently runnable subsystem"),
        "receive_only": ("false", "CAN telemetry only; never transmit or request control"),
        "sim": ("false", "true: simulator instead of the robot"),
        "steer_delay_s": ("", "simulator steering dead time in seconds; empty uses sim.param.yaml"),
        "max_speed_mps": ("", "autonomous speed limit, 0.05 to 0.50 m/s; empty uses package defaults"),
        "trailer": ("true", "true: trailer attached; false: truck only"),
        "planner": ("auto", "auto | truck_hybrid_astar | v5_planner | cpp_v5_planner | planner | straight_line_planner"),
        "controller": ("auto", "auto | truck_mpc | truck_trailer_mpc | truck_lqr | truck_trailer_lqr | thesis_lqr | thesis_baseline_mpc | thesis_new_mpc (must match trailer setting)"),
        "map": ("lab_T_map_oct_21", "map folder under maps/, or an absolute path"),
        "localization": ("scan_matching", "scan_matching | dead_reckoning (real robot only)"),
        "rviz": ("true", "start RViz"),
        "rviz_rendering": ("auto", "auto | hardware | software; auto keeps the computer's own OpenGL driver"),
        "joy": ("false", "start joy_node for the joystick deadman"),
        "can_interface": ("can1", "SocketCAN interface of the PCAN-USB adapter"),
        "imu_port": ("/dev/ttyUSB_IMU", "WT905 serial port"),
        "planner_param_file": ("", "override the planner parameter file"),
        "pedestrian_config": (os.environ.get("AGILEX_PEDESTRIAN_CONFIG", ""), "map-bound pedestrian JSON; disabled explicitly turns protection off"),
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
