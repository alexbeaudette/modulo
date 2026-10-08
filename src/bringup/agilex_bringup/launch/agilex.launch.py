"""The whole stack in one launch.

    ros2 launch agilex_bringup agilex.launch.py                      # real robot, trailer, V5 planner
    ros2 launch agilex_bringup agilex.launch.py sim:=true            # simulator instead of the robot
    ros2 launch agilex_bringup agilex.launch.py trailer:=false planner:=straight_line_planner

Arguments (all optional):
    sim           false | true      true: agilex_sim replaces the vehicle, sensors and localization
    trailer       true  | false     true: four-state MPC + hitch-angle estimator
                                    false: truck_controller (your truck-only controller slot)
    planner       v5_planner | planner | straight_line_planner
    map           map folder name under maps/, or an absolute path
    localization  scan_matching | dead_reckoning     (real robot only)
    rviz          true | false
    joy           false | true      start joy_node for the vehicle node's joystick deadman
    can_interface can0              (real robot only)
    imu_port      /dev/ttyUSB0      (real robot only)
    planner_param_file              override the planner's parameter file
    use_sim_time  false | true      replaying a bag with `ros2 bag play --clock`

Every node gets single-threaded BLAS: multithreaded OpenBLAS made the MPC's
small matrix products ~17x slower (see the four-state MPC launch notes), and
it must be set in the process environment, before numpy loads.
"""

from __future__ import annotations

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter

PLANNERS = ("v5_planner", "planner", "straight_line_planner")

# Sensor mounting relative to base_link (truck rear-axle centre on the ground),
# from the Electrans sensor-kit calibration.
STATIC_TRANSFORMS = {
    "lidar": (0.82, 0.0, 0.305, 0.0, 0.0, 0.0),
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


def _setup(context) -> list:
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    flag = lambda name: arg(name).lower() in ("true", "1", "yes")  # noqa: E731
    sim, trailer, rviz = flag("sim"), flag("trailer"), flag("rviz")
    planner = arg("planner")
    if planner not in PLANNERS:
        raise RuntimeError(f"planner:={planner} is not one of {', '.join(PLANNERS)}")
    if planner == "v5_planner" and not trailer:
        raise RuntimeError(
            "v5_planner plans for the truck and trailer together; with trailer:=false use "
            "planner:=planner (your slot) or planner:=straight_line_planner"
        )
    localization = arg("localization")
    if localization not in ("scan_matching", "dead_reckoning"):
        raise RuntimeError(f"localization:={localization} must be scan_matching or dead_reckoning")

    map_dir = _resolve_map(arg("map"))
    pcd = str(map_dir / "pointcloud_map.pcd")
    osm = str(map_dir / "lanelet2_map.osm")
    map_mode = _map_localization_mode(map_dir)

    planner_params = arg("planner_param_file")
    if not planner_params:
        # A map may ship its own V5 settings (e.g. the lab parking map's clearance).
        map_specific = map_dir / f"{planner}.param.yaml"
        planner_params = str(map_specific) if map_specific.is_file() else _share(
            "planner", "config", f"{planner}.param.yaml"
        )

    actions: list = [
        LogInfo(msg=(
            f"agilex: {'SIM' if sim else 'ROBOT'} | trailer={trailer} | planner={planner} | "
            f"map={map_dir} | planner params={planner_params}"
            + ("" if sim else f" | localization={localization} ({map_mode} map)")
        )),
    ]

    # --- always: static TF, map cloud, planner, controller, viz -----------------
    for child, (x, y, z, roll, pitch, yaw) in STATIC_TRANSFORMS.items():
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name=f"tf_base_link_{child}",
            arguments=["--x", str(x), "--y", str(y), "--z", str(z), "--roll", str(roll),
                       "--pitch", str(pitch), "--yaw", str(yaw),
                       "--frame-id", "base_link", "--child-frame-id", child],
        ))
    actions.append(Node(
        package="agilex_localization", executable="map_cloud_publisher", name="map_cloud_publisher",
        parameters=[{"map_pcd_path": pcd}],
    ))
    actions.append(Node(
        package="planner", executable=planner, name="planner", output="screen",
        parameters=[planner_params, {"lanelet2_map_path": osm}],
    ))
    if trailer:
        actions.append(Node(
            package="four_state_mpc_controller", executable="four_state_mpc_controller",
            name="four_state_mpc_controller", namespace="four_state_mpc", output="screen",
            parameters=[_share("four_state_mpc_controller", "config", "four_state_mpc.param.yaml")],
        ))
    else:
        actions.append(Node(
            package="truck_controller", executable="truck_controller", name="truck_controller",
            output="screen",
            parameters=[_share("truck_controller", "config", "truck_controller.param.yaml")],
        ))
    actions.append(Node(
        package="agilex_bringup", executable="viz", name="agilex_viz",
        parameters=[{"trailer": trailer}],
    ))
    if rviz:
        actions.append(Node(
            package="rviz2", executable="rviz2", name="rviz2",
            arguments=["-d", _share("agilex_bringup", "rviz", "agilex.rviz")],
        ))

    # --- simulator ----------------------------------------------------------------
    if sim:
        actions.append(Node(
            package="agilex_sim", executable="sim", name="agilex_sim", output="screen",
            parameters=[_share("agilex_sim", "config", "sim.param.yaml"), {"trailer_enabled": trailer}],
        ))
        return actions

    # --- real robot -----------------------------------------------------------------
    actions += [
        Node(
            package="agilex_vehicle", executable="hunter_can", name="hunter_can", output="screen",
            parameters=[_share("agilex_vehicle", "config", "hunter_can.param.yaml"),
                        {"can_interface": arg("can_interface")}],
        ),
        Node(
            package="agilex_vehicle", executable="wt905_imu", name="wt905_imu", output="screen",
            parameters=[_share("agilex_vehicle", "config", "wt905_imu.param.yaml"),
                        {"port": arg("imu_port")}],
        ),
        Node(
            package="rslidar_sdk", executable="rslidar_sdk_node", name="rslidar_sdk_node", output="screen",
            parameters=[{"config_path": _share("agilex_bringup", "config", "rslidar_helios.yaml")}],
        ),
        Node(
            package="agilex_localization", executable="localization", name="localization", output="screen",
            parameters=[
                _share("agilex_localization", "config", "localization.param.yaml"),
                {"map_pcd_path": pcd, "scan_matching_enabled": localization == "scan_matching",
                 **LOCALIZATION_PROFILES.get(map_mode, {})},
            ],
        ),
    ]
    if trailer:
        actions.append(Node(
            package="lidar_hitch_angle", executable="hitchangle", name="hitch_angle_estimator",
            output="screen",
            parameters=[_share("lidar_hitch_angle", "config", "lidar_hitch_angle.param.yaml")],
        ))
    if flag("joy"):
        actions.append(Node(package="joy", executable="joy_node", name="joy_node"))
    return actions


def generate_launch_description() -> LaunchDescription:
    args = {
        "sim": ("false", "true: simulator instead of the robot"),
        "trailer": ("true", "true: trailer attached (four-state MPC); false: truck only (truck_controller)"),
        "planner": ("v5_planner", "v5_planner | planner (your slot) | straight_line_planner"),
        "map": ("tractor_trailer_rl_lab_parking_map", "map folder under maps/, or an absolute path"),
        "localization": ("scan_matching", "scan_matching | dead_reckoning (real robot only)"),
        "rviz": ("true", "start RViz"),
        "joy": ("false", "start joy_node for the joystick deadman"),
        "can_interface": ("can0", "SocketCAN interface of the PCAN-USB adapter"),
        "imu_port": ("/dev/ttyUSB0", "WT905 serial port"),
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
