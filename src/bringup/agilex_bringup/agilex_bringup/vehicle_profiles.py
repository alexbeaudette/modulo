"""Versioned vehicle profiles, shared by the builder and launch (no ROS or Qt)."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

KINEMATICS = {"ackermann": "Ackermann", "differential": "Differential drive", "four_wheel_steering": "Four-wheel steering"}
SENSORS = {"helios": "Helios LiDAR", "airy": "Airy LiDAR", "camera": "Camera", "imu": "IMU", "generic": "Generic sensor"}
CONNECTIONS = {"none": "Not connected", "can": "SocketCAN", "serial": "Serial / USB serial", "usb": "USB device",
               "udp": "UDP / Ethernet", "tcp": "TCP / Ethernet", "ros": "ROS topic"}


def connection_defaults(kind="none"):
    return {"transport": kind, "endpoint": "", "port": 0, "baud_rate": 115200,
            "driver_package": "", "driver_executable": ""}


def sensor_connection(kind):
    connection = connection_defaults({"helios": "udp", "airy": "udp", "imu": "serial", "camera": "usb"}.get(kind, "none"))
    if kind == "helios":
        connection.update(driver_package="rslidar_sdk", driver_executable="rslidar_sdk_node")
    elif kind == "airy":
        connection.update(adapter="airy", endpoint="192.168.1.200", port=6699,
                          driver_package="airy_lidar", driver_executable="airy_lidar_node")
    elif kind == "imu":
        connection.update(endpoint="/dev/ttyUSB0", driver_package="agilex_vehicle", driver_executable="wt905_imu")
    return connection


DEFAULT = {
    "version": 1, "name": "Hunter 2.0", "kinematics": "ackermann", "visual_model": "hunter",
    "geometry": {"length": 1.10, "width": 0.74, "height": 0.40, "wheelbase": 0.65,
                 "track_width": 0.585, "wheel_radius": 0.164, "wheel_width": 0.12, "rear_overhang": 0.15},
    "limits": {"forward_speed": 0.5, "reverse_speed": 0.5, "acceleration": 0.5,
               "steering_angle_deg": 25.0, "steering_rate_deg_s": math.degrees(1.18),
               "yaw_rate_deg_s": 90.0, "steering_delay": 0.09},
    "running_gear": {"axle_count": 2},
    "hardware": {**connection_defaults("can"), "endpoint": "can0", "driver_package": "agilex_vehicle", "driver_executable": "hunter_can"},
    "hitch": {"enabled": True, "offset": 0.28, "height": 0.408},
    "sensors": [{"name": "lidar", "type": "helios", "x": 0.82, "y": 0.0, "z": 0.305,
                 "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                {"name": "imu_link", "type": "imu", "x": 0.0, "y": 0.0, "z": 0.15,
                 "roll": 0.0, "pitch": 0.0, "yaw": 0.0}],
}


def stack_root():
    if os.environ.get("AGILEX_STACK_ROOT"):
        return Path(os.environ["AGILEX_STACK_ROOT"])
    for parent in Path(__file__).resolve().parents:
        if (parent / "src").is_dir() and (parent / "launch.sh").is_file():
            return parent
    raise RuntimeError("Set AGILEX_STACK_ROOT to the workspace")


def profiles_dir():
    return stack_root() / "config" / "vehicles"


def new_profile(kind="ackermann"):
    profile = deepcopy(DEFAULT)
    profile.update(name="New vehicle", kinematics=kind, visual_model="generic")
    profile["sensors"] = []
    profile["hitch"]["enabled"] = False
    profile['running_gear']['axle_count'] = 1 if kind == 'differential' else 2
    profile['hardware'] = connection_defaults()
    if kind == 'differential':
        profile['geometry']['rear_overhang'] = profile['geometry']['length'] / 2
    return profile


def axle_count(profile):
    return profile.get('running_gear', {}).get('axle_count', 2)


def axle_positions(profile):
    count = axle_count(profile)
    return [0.] if count == 1 else [i * profile['geometry']['wheelbase'] / (count - 1) for i in range(count)]


def axle_name(index, count):
    return 'rear' if index == 0 else 'front' if index == count - 1 else f'axle_{index + 1}'


def validate_connection(connection):
    if not isinstance(connection, dict) or connection.get('transport') not in CONNECTIONS:
        raise ValueError('Choose a supported connection type')
    for key in ('endpoint', 'driver_package', 'driver_executable'):
        if not isinstance(connection.get(key), str):
            raise ValueError(f'Connection {key} must be text')
    for key, low, high in (('port', 0, 65535), ('baud_rate', 1, 10000000)):
        value = connection.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f'Connection {key} must be between {low} and {high}')
    from .vehicle_runtime import validate_driver
    validate_driver(connection)


def hitch_geometry(profile):
    """Optional rear coupling; older custom profiles default to no hitch."""
    return profile.get("hitch", {**DEFAULT["hitch"], "enabled": profile.get("visual_model") == "hunter"})


def validate(profile):
    """Reject malformed/ambiguous profiles before they reach launch or storage."""
    if not isinstance(profile, dict) or profile.get("version") != 1:
        raise ValueError("Unsupported vehicle profile version (expected 1)")
    if not isinstance(profile.get("name"), str) or not profile["name"].strip():
        raise ValueError("Give the vehicle a name")
    if profile.get("kinematics") not in KINEMATICS:
        raise ValueError("Choose a supported robot type")
    if profile.get("visual_model") not in ("hunter", "generic"):
        raise ValueError("Choose Hunter or generic geometry")
    for group in ("geometry", "limits"):
        if not isinstance(profile.get(group), dict):
            raise ValueError(f"Missing {group}")
        for key in DEFAULT[group]:
            value = profile[group].get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
            if value < 0 or (value == 0 and key not in ("rear_overhang", "steering_delay")):
                raise ValueError(f"{key} must be positive")
    g, limits = profile["geometry"], profile["limits"]
    if not isinstance(profile.get("running_gear", {}), dict):
        raise ValueError("Running gear must contain an axle count")
    count = axle_count(profile)
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 6:
        raise ValueError("Choose between one and six axles")
    if profile['kinematics'] != 'differential' and count < 2:
        raise ValueError("Steered vehicles require at least two axles")
    validate_connection(profile.get('hardware', connection_defaults()))
    if (g["wheelbase"] if count > 1 else 0) + g["rear_overhang"] > g["length"]:
        raise ValueError("Body length must cover the wheelbase and rear overhang")
    if limits["steering_angle_deg"] >= 80:
        raise ValueError("Steering angle must be less than 80 degrees")
    hitch = hitch_geometry(profile)
    if not isinstance(hitch, dict) or not isinstance(hitch.get("enabled"), bool):
        raise ValueError("Hitch enabled must be true or false")
    for key in ("offset", "height"):
        value = hitch.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Hitch {key} must be finite and nonnegative")
    if hitch["enabled"] and hitch["offset"] < g["rear_overhang"]:
        raise ValueError("Hitch offset must reach beyond the rear body")
    if not isinstance(profile.get("sensors"), list):
        raise ValueError("Sensors must be a list")
    names = {"base_link", "chassis", "hitch_mount", "hitch_coupling", "front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel",
             "front_left_steer_link", "front_right_steer_link", "rear_left_steer_link", "rear_right_steer_link"}
    for index in range(count):
        for side in ('left', 'right'):
            prefix = f'{axle_name(index, count)}_{side}'
            names.update((prefix + '_wheel', prefix + '_steer_link'))
    for sensor in profile["sensors"]:
        if not isinstance(sensor, dict):
            raise ValueError("Invalid sensor")
        name = sensor.get("name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or name in names:
            raise ValueError("Sensor frame names must be unique letters/digits/underscores and start with a letter")
        names.add(name)
        if sensor.get("type") not in SENSORS:
            raise ValueError("Unknown sensor type")
        validate_connection(sensor.get("connection", sensor_connection(sensor["type"])))
        for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
            value = sensor.get(axis)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Sensor {name}: {axis} must be finite")
    return profile


def load_profile(path=""):
    profile = validate(json.loads(Path(path).read_text())) if path else deepcopy(DEFAULT)
    profile.setdefault("hitch", deepcopy(hitch_geometry(profile)))
    profile.setdefault('running_gear', {'axle_count': 2})
    profile.setdefault('hardware', connection_defaults())
    for sensor in profile['sensors']:
        sensor.setdefault('connection', sensor_connection(sensor['type']))
    return profile


def save_profile(profile, path=None):
    validate(profile)
    directory = profiles_dir()
    directory.mkdir(parents=True, exist_ok=True)
    if path is None:
        slug = re.sub(r"[^a-z0-9]+", "_", profile["name"].lower()).strip("_") or "vehicle"
        path = directory / f"{slug}.json"
        index = 2
        while path.exists():
            path = directory / f"{slug}_{index}.json"
            index += 1
    path = Path(path)
    # Replace atomically: launch never reads a half-written configuration.
    fd, temporary = tempfile.mkstemp(prefix=".vehicle_", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(profile, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return str(path.resolve())


def available_profiles():
    entries = [("Hunter 2.0 (built-in)", "")]
    for path in sorted(profiles_dir().glob("*.json")):
        try:
            entries.append((load_profile(path)["name"], str(path.resolve())))
        except (ValueError, OSError):
            entries.append((f"Invalid profile: {path.stem}", str(path.resolve())))
    return entries


def runtime_problem(profile, sim, trailer):
    from .vehicle_runtime import resolve_runtime
    return resolve_runtime(profile, mode="simulation" if sim else "robot", trailer=trailer,
                           operation="manual" if profile["kinematics"] == "differential" else "autonomy").problem


def parameter_overrides(profile):
    """Explicit adapters to existing ROS parameter names; profile wins over map tuning."""
    g = {key: float(value) for key, value in profile["geometry"].items()}
    limits = {key: float(value) for key, value in profile["limits"].items()}
    angle, rate = math.radians(limits["steering_angle_deg"]), math.radians(limits["steering_rate_deg_s"])
    speed = min(limits["forward_speed"], limits["reverse_speed"])
    hitch = hitch_geometry(profile)
    collision_rear = max(g["rear_overhang"], hitch["offset"] + .035) if hitch["enabled"] else g["rear_overhang"]
    collision_length = g["length"] + collision_rear - g["rear_overhang"]
    return {
        "sim": {"wheel_base": g["wheelbase"], "max_speed": speed, "max_steer": angle,
                "steer_rate_limit": rate, "steer_delay_s": limits["steering_delay"]},
        "control": {"wheel_base": g["wheelbase"], "max_speed_mps": speed, "max_steer_rad": angle,
                    "max_steer_rate_rad_s": rate, "max_acceleration_mps2": limits["acceleration"]},
        "planning": {"vehicle.wheelbase": g["wheelbase"], "vehicle.length": collision_length,
                     "vehicle.width": g["width"], "vehicle.rear_overhang": collision_rear,
                     "vehicle.max_steer": angle, "speed.max_speed_forward": min(limits["forward_speed"], speed),
                     "speed.max_speed_reverse": min(limits["reverse_speed"], speed), "speed.max_steer_rate": rate,
                     "speed.max_accel": limits["acceleration"], "speed.max_decel": limits["acceleration"],
                     "speed.min_speed": min(0.08, speed)},
        "viz": {"wheelbase": g["wheelbase"], "track_width": g["track_width"], "wheel_radius": g["wheel_radius"]},
    }


def robot_description(profile, static=False):
    """Primitive URDF for editable geometry; same joint names as the existing viz adapter."""
    g = profile["geometry"]
    robot = ET.Element("robot", name="custom_vehicle")
    ET.SubElement(robot, "link", name="base_link")

    def part(name, parent, xyz, shape, size, color, joint_name=None, steer=False, spin=False):
        link = ET.SubElement(robot, "link", name=name)
        visual = ET.SubElement(link, "visual")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, shape, **size)
        if shape == "cylinder":
            ET.SubElement(visual, "origin", rpy=f"{math.pi / 2} 0 0")
        ET.SubElement(ET.SubElement(visual, "material", name=name + "_material"), "color", rgba=color)
        joint = ET.SubElement(robot, "joint", name=joint_name or name + "_joint",
                              type="fixed" if static or not (steer or spin) else "continuous" if spin else "revolute")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(joint, "origin", xyz=" ".join(map(str, xyz)))
        if steer or spin:
            ET.SubElement(joint, "axis", xyz="0 0 1" if steer else "0 1 0")
            if steer and not static:
                ET.SubElement(joint, "limit", lower="-1.5", upper="1.5", effort="1", velocity="10")

    part("chassis", "base_link", (g["length"] / 2 - g["rear_overhang"], 0, g["wheel_radius"] + g["height"] / 2),
         "box", {"size": f"{g['length']} {g['width']} {g['height']}"}, "0.40 0.69 0.74 1")
    positions = axle_positions(profile)
    for index, x in enumerate(positions):
        axle = axle_name(index, len(positions))
        for side, sign in (("left", 1), ("right", -1)):
            prefix = f"{axle}_{side}"
            parent, location = "base_link", (x, sign * g["track_width"] / 2, g["wheel_radius"])
            steering = profile["kinematics"] == "four_wheel_steering" and axle in ("rear", "front") or (axle == "front" and profile["kinematics"] == "ackermann")
            if steering:
                # Empty steering link, wheel spins below it.
                parent = prefix + "_steer_link"
                ET.SubElement(robot, "link", name=parent)
                joint = ET.SubElement(robot, "joint", name=prefix + "_steer", type="fixed" if static else "revolute")
                ET.SubElement(joint, "parent", link="base_link")
                ET.SubElement(joint, "child", link=parent)
                ET.SubElement(joint, "origin", xyz=" ".join(map(str, location)))
                ET.SubElement(joint, "axis", xyz="0 0 1")
                if not static:
                    ET.SubElement(joint, "limit", lower="-1.5", upper="1.5", effort="1", velocity="10")
                location = (0, 0, 0)
            part(prefix + "_wheel", parent, location, "cylinder", {"radius": str(g["wheel_radius"]), "length": str(g["wheel_width"])},
                 "0.10 0.18 0.24 1", joint_name=prefix + "_wheel_spin", spin=True)
    hitch = hitch_geometry(profile)
    if hitch["enabled"]:
        extension = hitch["offset"] - g["rear_overhang"]
        part("hitch_mount", "base_link", (-(hitch["offset"] + g["rear_overhang"]) / 2, 0, hitch["height"] - .025),
             "box", {"size": f"{max(extension, .01)} 0.06 0.05"}, "0.28 0.34 0.42 1")
        part("hitch_coupling", "base_link", (-hitch["offset"], 0, hitch["height"]),
             "sphere", {"radius": "0.035"}, "0.65 0.72 0.80 1")
    # Sensors' geometry and transforms share one source; no duplicate TF publishers.
    for sensor in profile["sensors"]:
        part(sensor["name"], "base_link", tuple(sensor[a] for a in ("x", "y", "z")),
             "box", {"size": "0.08 0.08 0.08"}, "0.96 0.65 0.14 1")
        joint = robot.findall("joint")[-1]
        joint.find("origin").set("rpy", " ".join(str(math.radians(sensor[a])) for a in ("roll", "pitch", "yaw")))
    return ET.tostring(robot, encoding="unicode")
