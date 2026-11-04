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


def resolve_runtime(profile, *, mode="simulation", trailer=False, operation="autonomy", builtin=False):
    """A deterministic plan, shared by launch, session, preflight and display.

    Software availability is checked by check_launch; live readiness is checked
    by the manager. Neither is confused with profile/schema validity here.
    """
    from .vehicle_profiles import axle_count, sensor_connection

    kind = profile["kinematics"]
    hardware = profile.get("hardware", {})
    base = adapter_id(hardware)
    operations = ("manual",) if kind == "differential" else ("autonomy",)
    problem = ""
    if mode == "simulation":
        if kind != "ackermann":
            problem = f"{kind} simulation is a placeholder; choose Robot / Manual for a supported base."
        elif not builtin and axle_count(profile) != 2:
            problem = "Multi-axle Ackermann simulation is a placeholder."
        elif not builtin and trailer:
            problem = "Custom trailer integration is a placeholder."
        elif operation != "autonomy":
            problem = "Manual simulation is not supported by this simulator."
        return RuntimePlan(operation, (("tf",) if builtin or base == "hunter_can" else ()) + ("sim", "visualization"),
                           ("Pose", "Steering") + (("Hitch angle",) if trailer else ()), (),
                           operations=operations, problem=problem,
                           mapping_problem="Choose Robot to record mapping sensors.", check_backend="none")

    if builtin or (kind == "ackermann" and base == "hunter_can"):
        if not builtin:
            if axle_count(profile) != 2:
                problem = "Hunter CAN requires a two-axle Ackermann vehicle."
            elif trailer:
                problem = "Custom trailer integration is a placeholder; use the built-in Hunter for its trailer."
        sensors = (("lidar", "LiDAR"), ("imu", "IMU"), ("can", "CAN"))
        imu = next((sensor for sensor in profile["sensors"] if adapter_id(sensor.get("connection", sensor_connection(sensor["type"]))) == "wt905"), None)
        lidar = next((sensor for sensor in profile["sensors"] if adapter_id(sensor.get("connection", sensor_connection(sensor["type"]))) == "helios"), None)
        if imu is None or lidar is None:
            return RuntimePlan(operation, (), (), (), problem="Hunter autonomy requires Helios LiDAR and WT905 IMU connections.")
        lidar_connection = lidar.get("connection", sensor_connection("helios"))
        if (lidar["name"] != "lidar" or lidar_connection["port"] not in (0, 6699)
                or driver_settings(lidar_connection)["difop_port"] != 7788):
            problem = "The Helios SDK configuration requires frame lidar and ports 6699/7788."
        if len(profile["sensors"]) != 2:
            problem = "Hunter autonomy currently supports one Helios LiDAR and one WT905 IMU."
        imu_connection = imu.get("connection", sensor_connection("imu"))
        g, limits = profile["geometry"], profile["limits"]
        nodes = (
            NodeSpec("can", "agilex_vehicle", "hunter_can", "hunter_can",
                     {"can_interface": hardware["endpoint"], **({} if builtin else {
                         "wheel_base": float(g["wheelbase"]),
                         "max_speed_mps": float(min(limits["forward_speed"], limits["reverse_speed"]))})},
                     (("agilex_vehicle", "config", "hunter_can.param.yaml"),)),
            NodeSpec("imu", "agilex_vehicle", "wt905_imu", "wt905_imu",
                     {"port": imu_connection["endpoint"], "baud": imu_connection["baud_rate"], "frame_id": imu["name"]},
                     (("agilex_vehicle", "config", "wt905_imu.param.yaml"),)),
            NodeSpec("lidar", "rslidar_sdk", "rslidar_sdk_node", "rslidar_sdk_node", {},
                     parameter_paths=(("config_path", ("agilex_bringup", "config", "rslidar_helios.yaml")),)),
        )
        return RuntimePlan(operation, ("tf", "can", "lidar", "imu", "localization") +
                           (("hitch",) if trailer else ()) + ("visualization",),
                           ("Pose", "Steering") + (("Hitch angle",) if trailer else ()) + ("LiDAR", "IMU"),
                           sensors, nodes=nodes, connections=(("can", hardware), ("imu", imu_connection)),
                           restart_on_engage=("can",), engage_feedback=("CAN", "Steering"),
                           problem="Hunter manual operation is managed by its RC transmitter." if operation != "autonomy" else problem,
                           check_backend="hunter" if builtin else "runtime")

    if kind != "differential" or base != "esp32_serial":
        problem = "Custom vehicle hardware drivers are placeholders. Select a supported base adapter."
    elif operation != "manual":
        problem = "Differential autonomy needs a planner, controller and calibrated odometry; use Manual."
    elif trailer:
        problem = "Differential trailer integration is a placeholder."

    nodes, connections, sensors = [], [], [("base", "Base"), ("joy", "Gamepad")]
    if base == "esp32_serial":
        settings = driver_settings(hardware)
        nodes.extend((
            NodeSpec("base", "vehicle_serial", "vehicle_serial_node", "vehicle_serial", {
                "port": hardware["endpoint"], "baud": hardware["baud_rate"], "max_rpm": settings["max_rpm"]}),
            NodeSpec("base", "vehicle_serial", "vehicle_joy_node", "vehicle_control", {
                **{key: value for key, value in settings.items() if key != "device_id"},
                "require_session": True}),
            NodeSpec("joy", "joy", "joy_node", "gamepad", {
                "device_id": settings["device_id"], "autorepeat_rate": 20.0, "deadzone": 0.0}),
        ))
        connections.append(("base", hardware))
    sensor_problems = []
    for sensor in profile["sensors"]:
        connection = sensor.get("connection", sensor_connection(sensor["type"]))
        name = adapter_id(connection)
        if connection["transport"] == "none":
            continue
        if name not in ("airy", "wt905"):
            sensor_problems.append(f"No launch adapter for sensor {sensor['name']}")
            continue
        driver = DRIVERS[name]
        component = "lidar" if name == "airy" else "imu"
        if any(node.component == component for node in nodes):
            sensor_problems.append(f"Only one {component} input is currently supported")
            continue
        parameters = {"frame_id": sensor["name"]}
        if name == "airy":
            parameters.update(sensor_ip=connection["endpoint"], msop_port=connection["port"] or 6699,
                              difop_port=driver_settings(connection)["difop_port"],
                              topic="/rslidar_points")
        else:
            parameters.update(port=connection["endpoint"])
            parameters.update(baud=connection["baud_rate"], topic="/sensing/imu/imu_data")
        nodes.append(NodeSpec(component, driver.package, driver.executable, f"vehicle_{component}", parameters))
        connections.append((component, connection))
        sensors.append((component, "LiDAR" if component == "lidar" else "IMU"))
    if sensor_problems and not problem:
        problem = "; ".join(sensor_problems)
    components = ("base", "joy", "visualization", *dict.fromkeys(
        node.component for node in nodes if node.component not in ("base", "joy")))
    # Mapping remains explicitly unavailable until wheel-feedback calibration
    # and the recording/mapping consumers share the vehicle geometry.
    return RuntimePlan(operation, components, ("Base", "Gamepad"), tuple(sensors), tuple(nodes),
                       tuple(connections), operations=operations, problem=problem,
                       mapping_problem="Differential mapping needs calibrated wheel odometry; manual driving and run recording are available.")
