"""Resolve vehicle profiles into operation-specific sessions, without ROS or Qt.

Drivers own protocol details and launch parameters. The session supervisor and
both launch/UI consumers use the same resolved capabilities and feedback rules.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Setting:
    label: str
    default: object
    minimum: float = 0
    maximum: float = 1000000


@dataclass(frozen=True)
class Driver:
    label: str
    role: str
    transport: str
    package: str
    executable: str
    settings: dict


DRIVERS = {
    "hunter_can": Driver("AgileX Hunter CAN", "base", "can", "agilex_vehicle", "hunter_can", {}),
    "esp32_serial": Driver("ESP32 differential base", "base", "serial", "vehicle_serial", "vehicle_serial_node", {
        "max_rpm": Setting("Wheel limit (RPM)", 150.0, 1, 250),
        "device_id": Setting("Gamepad device", 0, 0, 32),
        "throttle_axis": Setting("Throttle axis", 1, 0, 32),
        "steering_axis": Setting("Turn axis", 0, 0, 32),
        "invert_throttle_axis": Setting("Invert throttle", True),
        "invert_steering_axis": Setting("Invert turn", False),
        "gamepad_enable_button": Setting("Manual enable button", 4, 0, 64),
        "ros_enable_button": Setting("ROS enable button", 5, 0, 64),
        "up_button": Setting("Raise button", 3, 0, 64),
        "down_button": Setting("Lower button", 0, 0, 64),
        "deadzone": Setting("Stick deadzone", .08, 0, .95),
        "swap_wheels": Setting("Swap encoder feedback channels", True),
        "swap_command_wheels": Setting("Swap autonomous command channels", True),
        "left_command_sign": Setting("Left autonomous RPM sign", 1.0, -1, 1),
        "right_command_sign": Setting("Right autonomous RPM sign", 1.0, -1, 1),
        "left_feedback_sign": Setting("Left encoder forward sign", -1.0, -1, 1),
        "right_feedback_sign": Setting("Right encoder forward sign", 1.0, -1, 1),
    }),
    "helios": Driver("Helios LiDAR", "sensor", "udp", "rslidar_sdk", "rslidar_sdk_node", {
        "difop_port": Setting("DIFOP port", 7788, 1, 65535),
    }),
    "airy": Driver("RoboSense Airy", "sensor", "udp", "airy_lidar", "airy_lidar_node", {
        "difop_port": Setting("DIFOP port", 7788, 1, 65535),
    }),
    "wt905": Driver("WIT WT905", "sensor", "serial", "agilex_vehicle", "wt905_imu", {}),
}


def adapter_id(connection):
    if connection.get("adapter"):
        return connection["adapter"]
    # Existing builder profiles used package/executable metadata. Resolve only
    # known pairs; arbitrary executables are never treated as supported drivers.
    pair = (connection.get("driver_package"), connection.get("driver_executable"))
    return next((name for name, driver in DRIVERS.items()
                 if pair == (driver.package, driver.executable)), "none")


def driver_settings(connection):
    driver = DRIVERS.get(adapter_id(connection))
    if driver is None:
        return {}
    values = {name: setting.default for name, setting in driver.settings.items()}
    values.update(connection.get("parameters", {}))
    if adapter_id(connection) == "esp32_serial" and "swap_command_wheels" not in connection.get("parameters", {}):
        # Older profiles used one swap for commands and feedback.
        values["swap_command_wheels"] = values["swap_wheels"]
    for name, setting in driver.settings.items():
        if type(setting.default) is float and type(values[name]) is int:
            values[name] = float(values[name])
    return values


def validate_driver(connection):
    if "adapter" in connection and not isinstance(connection["adapter"], str):
        raise ValueError("Driver adapter must be text")
    if "parameters" in connection and not isinstance(connection["parameters"], dict):
        raise ValueError("Driver settings must be an object")
    name = adapter_id(connection)
    if name == "none":
        return
    if name not in DRIVERS:
        raise ValueError(f"Unknown driver adapter: {name}")
    driver = DRIVERS[name]
    if connection["transport"] != driver.transport:
        raise ValueError(f"{driver.label} requires {driver.transport}")
    parameters = connection.get("parameters", {})
    if not isinstance(parameters, dict) or parameters.keys() - driver.settings.keys():
        raise ValueError(f"Unsupported settings for {driver.label}")
    for key, value in driver_settings(connection).items():
        setting = driver.settings[key]
        expected = type(setting.default)
        valid_type = type(value) is expected or expected is float and type(value) is int
        if not valid_type or (expected in (int, float) and
                             (not isfinite(value) or not setting.minimum <= value <= setting.maximum)):
            raise ValueError(f"Invalid {setting.label}")
    if name == "esp32_serial":
        values = driver_settings(connection)
        if values["gamepad_enable_button"] == values["ros_enable_button"]:
            raise ValueError("Manual and ROS enable buttons must be different")
        if any(values[key] not in (-1., 1.) for key in
               ("left_command_sign", "right_command_sign", "left_feedback_sign", "right_feedback_sign")):
            raise ValueError("Wheel direction signs must be +1 or -1")


@dataclass(frozen=True)
class NodeSpec:
    component: str
    package: str
    executable: str
    name: str
    parameters: dict
    parameter_files: tuple = ()
    parameter_paths: tuple = ()


@dataclass(frozen=True)
class RuntimePlan:
    operation: str
    components: tuple
    feedback: tuple
    sensors: tuple
    nodes: tuple = ()
    connections: tuple = ()
    restart_on_engage: tuple = ()
    engage_feedback: tuple = ()
    operations: tuple = ("autonomy",)
    problem: str = ""
    mapping_problem: str = ""
    check_backend: str = "runtime"

    def require_supported(self):
        if self.problem:
            raise RuntimeError(self.problem)


def sensor_nodes(profile):
    """Resolve registered sensor adapters identically for every vehicle type."""
    from .vehicle_profiles import sensor_connection
    nodes, connections, sensors, problems = [], [], [], []
    for sensor in profile["sensors"]:
        connection = sensor.get("connection", sensor_connection(sensor["type"]))
        name = adapter_id(connection)
        if connection["transport"] == "none":
            continue
        if name not in ("helios", "airy", "wt905"):
            problems.append(f"No launch adapter for sensor {sensor['name']}")
            continue
        driver = DRIVERS[name]
        component = "imu" if name == "wt905" else "lidar"
        if any(node.component == component for node in nodes):
            problems.append(f"Only one {component} input is currently supported")
            continue
        parameters, parameter_paths = {"frame_id": sensor["name"]}, ()
        if name == "helios":
            if (sensor["name"] != "lidar" or connection["port"] not in (0, 6699)
                    or driver_settings(connection)["difop_port"] != 7788):
                problems.append("The Helios SDK adapter requires frame lidar and ports 6699/7788.")
            parameter_paths = (("config_path", ("agilex_bringup", "config", "rslidar_helios.yaml")),)
        elif name == "airy":
            parameters.update(sensor_ip=connection["endpoint"], msop_port=connection["port"] or 6699,
                              difop_port=driver_settings(connection)["difop_port"], topic="/rslidar_points")
        else:
            parameters.update(port=connection["endpoint"], baud=connection["baud_rate"], topic="/sensing/imu/imu_data")
        nodes.append(NodeSpec(component, driver.package, driver.executable, f"vehicle_{component}", parameters,
                              parameter_paths=parameter_paths))
        connections.append((component, connection))
        sensors.append((component, "IMU" if component == "imu" else "LiDAR"))
    return nodes, connections, sensors, problems


def resolve_runtime(profile, *, mode="simulation", trailer=False, operation="autonomy"):
    """A deterministic plan, shared by launch, session, preflight and display.

    Software availability is checked by check_launch; live readiness is checked
    by the manager. Neither is confused with profile/schema validity here.
    """
    from .vehicle_profiles import axle_count, hitch_geometry, sensor_connection

    if profile is None:
        return RuntimePlan(operation, (), (), (), operations=(), problem="Select a saved vehicle profile",
                           mapping_problem="Select a saved vehicle profile")

    kind = profile["kinematics"]
    hardware = profile.get("hardware", {})
    base = adapter_id(hardware)
    operations = (("manual", "autonomy", "mapping") if kind == "differential" and mode == "robot" else ("autonomy",))
    trailer_problem = ("Configure a trailer in Vehicle Builder → Trailer." if profile.get("trailer") is None else
                       "Fit a rear hitch in Vehicle Builder → Geometry." if not hitch_geometry(profile)["enabled"] else
                       "Trailer planning requires a positive rear hitch offset." if hitch_geometry(profile)["offset"] <= 0 else "")
    problem = ""
    if mode == "simulation":
        if kind == "differential":
            from .vehicle_profiles import parameter_overrides
            problem = ("Differential trailer integration is a placeholder." if trailer else
                       "Manual simulation is not supported; choose Autonomous driving." if operation != "autonomy" else
                       "Differential simulation supports one axle." if axle_count(profile) != 1 else "")
            parameters = parameter_overrides(profile)["state"]
            return RuntimePlan(operation, ("sim", "visualization"), ("Pose",), (),
                               nodes=(NodeSpec("sim", "differential_drive", "differential_state", "differential_state",
                                               {**parameters, "simulation": True}),),
                               operations=operations, problem=problem,
                               mapping_problem="Choose Robot to record mapping sensors.", check_backend="none")
        if kind != "ackermann":
            problem = f"{kind} simulation is a placeholder; choose Robot / Manual for a supported base."
        elif axle_count(profile) != 2:
            problem = "Multi-axle Ackermann simulation is a placeholder."
        elif trailer and trailer_problem:
            problem = trailer_problem
        elif operation != "autonomy":
            problem = "Manual simulation is not supported by this simulator."
        return RuntimePlan(operation, ("tf", "sim", "visualization"),
                           ("Pose", "Steering") + (("Hitch angle",) if trailer else ()), (),
                           operations=operations, problem=problem,
                           mapping_problem="Choose Robot to record mapping sensors.", check_backend="none")

    if kind == "ackermann" and base == "hunter_can":
        if axle_count(profile) != 2:
            problem = "Hunter CAN requires a two-axle Ackermann vehicle."
        elif trailer:
            problem = trailer_problem
        sensor_specs, sensor_connections, sensors, sensor_problems = sensor_nodes(profile)
        if trailer and any(sensor["type"] in ("helios", "airy") and
                           any(abs(sensor[axis]) > 1e-6 for axis in ("roll", "pitch", "yaw"))
                           for sensor in profile["sensors"]):
            sensor_problems.append("Trailer hitch estimation requires a level, forward-facing LiDAR mounting.")
        if not {"lidar", "imu"} <= {node.component for node in sensor_specs}:
            sensor_problems.append("Ackermann localization requires configured LiDAR and IMU adapters.")
        if sensor_problems and not problem:
            problem = "; ".join(sensor_problems)
        g, limits = profile["geometry"], profile["limits"]
        nodes = (NodeSpec("can", "agilex_vehicle", "hunter_can", "hunter_can", {
                     "can_interface": hardware["endpoint"], "wheel_base": float(g["wheelbase"]),
                     "max_speed_mps": float(limits["forward_speed"]),
                     "max_reverse_speed_mps": float(limits["reverse_speed"])},
                     (("agilex_vehicle", "config", "hunter_can.param.yaml"),)), *sensor_specs)
        return RuntimePlan(operation, ("tf", "can", *(node.component for node in sensor_specs), "localization") +
                           (("hitch",) if trailer else ()) + ("visualization",),
                           ("Pose", "Steering") + (("Hitch angle",) if trailer else ()) + ("LiDAR", "IMU"),
                           (*sensors, ("can", "CAN")), nodes=nodes,
                           connections=(("can", hardware), *sensor_connections),
                           restart_on_engage=("can",), engage_feedback=("CAN", "Steering"),
                           problem="This base adapter delegates manual driving to its RC transmitter." if operation != "autonomy" else problem,
                           mapping_problem=problem)

    if kind != "differential" or base != "esp32_serial":
        problem = "Custom vehicle hardware drivers are placeholders. Select a supported base adapter."
    elif trailer:
        problem = "Differential trailer integration is a placeholder."
    elif axle_count(profile) != 1 and operation == "autonomy":
        problem = "Differential autonomy supports one axle."

    nodes, connections, sensors = [], [], [("base", "Base"), ("joy", "Gamepad")]
    if base == "esp32_serial":
        settings = driver_settings(hardware)
        nodes.extend((
            NodeSpec("base", "vehicle_serial", "vehicle_serial_node", "vehicle_serial", {
                "port": hardware["endpoint"], "baud": hardware["baud_rate"], "max_rpm": settings["max_rpm"]}),
            NodeSpec("base", "vehicle_serial", "vehicle_joy_node", "vehicle_control", {
                **{key: value for key, value in settings.items()
                   if key not in ("device_id", "swap_command_wheels", "left_feedback_sign", "right_feedback_sign")},
                "swap_wheels": settings["swap_command_wheels"],
                "require_session": True}),
            NodeSpec("joy", "joy", "joy_node", "gamepad", {
                "device_id": settings["device_id"], "autorepeat_rate": 20.0, "deadzone": 0.0}),
        ))
        connections.append(("base", hardware))
    sensor_specs, sensor_connections, sensor_labels, sensor_problems = sensor_nodes(profile)
    nodes.extend(sensor_specs)
    connections.extend(sensor_connections)
    sensors.extend(sensor_labels)
    if sensor_problems and not problem:
        problem = "; ".join(sensor_problems)
    if operation == "mapping":
        from .vehicle_profiles import parameter_overrides
        if kind != "differential" or base != "esp32_serial" or axle_count(profile) != 1:
            problem = problem or "2D mapping requires a single-axle ESP32 differential base."
        if not any(node.component == "lidar" for node in sensor_specs):
            problem = problem or "2D mapping requires a configured LiDAR adapter."
        if kind == "differential":
            overrides = parameter_overrides(profile)
            nodes.append(NodeSpec("slam", "differential_drive", "differential_state", "differential_state", {
                **overrides["state"], "odom_frame": "odom", "odom_topic": "/odom"}))
            nodes.append(NodeSpec("slam", "agilex_localization", "slam_bridge", "slam_bridge", {}))
            nodes.append(NodeSpec("slam", "slam_toolbox", "async_slam_toolbox_node", "slam_toolbox", {},
                                  (("agilex_localization", "config", "slam_toolbox.yaml"),)))
        return RuntimePlan(operation, ("base", "joy", "visualization", *dict.fromkeys(
            node.component for node in sensor_specs), "slam"),
            ("Base", "Gamepad", "LiDAR", "Pose"), tuple(sensors), tuple(nodes), tuple(connections),
            operations=operations, problem=problem,
            mapping_problem="Use Save SLAM map during a 2D mapping session; switch operation for recording-based mapping.")
    if kind == "differential" and operation == "manual" and sensor_specs:
        from .vehicle_profiles import parameter_overrides
        nodes.append(NodeSpec("base", "differential_drive", "differential_state", "differential_state",
                              {**parameter_overrides(profile)["state"], "velocity_only": True}))
    if kind == "differential" and operation == "autonomy":
        from .vehicle_profiles import parameter_overrides
        nodes.append(NodeSpec("localization", "differential_drive", "differential_state", "differential_state",
                              {**parameter_overrides(profile)["state"], "velocity_only": bool(sensor_specs)}))
        if sensor_specs:
            nodes.append(NodeSpec("localization", "agilex_localization", "localization", "localization", {
                **parameter_overrides(profile)["localization"],
                "use_imu": any(node.component == "imu" for node in sensor_specs),
                "require_imu": any(node.component == "imu" for node in sensor_specs),
                "require_velocity": True, "scan_match_timeout_s": 2.0,
                "scan_matching_enabled": any(node.component == "lidar" for node in sensor_specs),
            }, (("agilex_localization", "config", "localization.param.yaml"),)))
    components = ("base", "joy", "visualization", *dict.fromkeys(
        node.component for node in nodes if node.component not in ("base", "joy")))
    if operation == "manual":
        # Keep sensor specifications available for explicit checks/recordings,
        # without making them prerequisites for ordinary gamepad driving.
        components = ("base", "joy", "visualization")
    feedback = ("Base", "Gamepad") + (("Pose",) if operation == "autonomy" else ())
    if operation == "autonomy" and any(node.component == "lidar" for node in nodes):
        feedback += ("LiDAR",)
    if operation == "autonomy" and any(node.component == "imu" for node in nodes):
        feedback += ("IMU",)
    return RuntimePlan(operation, components, feedback, tuple(sensors), tuple(nodes),
                       tuple(connections), operations=operations, problem=problem,
                       mapping_problem=problem or ("Mapping requires configured LiDAR and IMU adapters." if
                           not {"lidar", "imu"} <= {node.component for node in sensor_specs} else ""))
