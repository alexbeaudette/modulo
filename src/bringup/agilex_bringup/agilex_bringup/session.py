"""Shared simulation/experiment lifecycle, independent of the display."""
from dataclasses import dataclass, replace
import json
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

from .speed_limits import DEFAULT_MAX_SPEED_MPS, validate_max_speed

MODES = ("simulation", "robot")
# id: (label, required trailer setting or None for either, simulation only)
PLANNERS = {
    "v5_planner": ("Trailer parking (V5)", True, False),
    "cpp_v5_planner": ("Trailer parking (C++ V5)", True, False),
    "truck_hybrid_astar": ("Truck parking (Hybrid A*)", False, False),
    "planner": ("Hold still (empty planner slot)", None, False),
    "straight_line_planner": ("Straight-line smoke test", None, True),
}
# id: (label, trailer setting)
CONTROLLERS = {
    "truck_trailer_mpc": ("Truck-trailer MPC", True),
    "truck_mpc": ("Truck MPC", False),
    "truck_trailer_lqr": ("Truck-trailer LQR", True),
    "truck_lqr": ("Truck LQR", False),
    "thesis_lqr": ("Thesis two-input LQR", True),
    "thesis_baseline_mpc": ("Thesis baseline MPC", True),
    "thesis_new_mpc": ("Thesis stagewise MPC", True),
}
DEFAULT_MAP = "lab_T_map_oct_21"
# Everything needed to replay and analyse a run; raw LiDAR is left out (~20 MB/s).
RECORD_TOPICS = (
    "/localization/kinematic_state", "/localization/scan_matching/score",
    "/vehicle/status/velocity_status", "/vehicle/status/steering_status",
    "/vehicle/status/control_mode", "/vehicle/trailer_state", "/sensing/imu/imu_data",
    "/sensing/lidar/timing", "/hitch/calibration_status", "/hitch/selected_points",
    "/hitch_angle_raw", "/hitch_angle_kalman",
    "/perception/obstacle_points", "/safety/collision_stop/map", "/safety/collision_stop/lidar",
    "/safety/collision_override/command", "/safety/collision_override/status",
    "/safety/pedestrian/decision", "/safety/pedestrian/planner", "/safety/pedestrian/planner_status",
    "/safety/pedestrian/observations", "/safety/pedestrian/configuration",
    "/initialpose", "/planning/mission_planning/goal",
    "/planning/planner/trajectory", "/planning/planner/trailer_path", "/planner/status",
    "/planning/hybrid_astar/trajectory", "/planning/hybrid_astar/path", "/planning/hybrid_astar/status",
    "/control/command/control_cmd", "/control/predicted_path",
    "/control/truck_trailer_mpc/diagnostic_data",
    "/control/thesis/diagnostic_data", "/control/thesis/configuration",
    "/agilex/session/status", "/tf", "/tf_static", "/rosout",
)
# The robot's sensors, test_hardware.sh name: label
SENSORS = {"lidar": "LiDAR", "imu": "IMU", "can": "CAN"}
SENSOR_COMPONENTS = ("tf", "can", "lidar", "imu")  # as ./launch_terminals.sh mapping


def default_planner(trailer):
    return "cpp_v5_planner" if trailer else "truck_hybrid_astar"


def planner_options(mode, trailer):
    return [name for name, (_, needs, simulation_only) in PLANNERS.items()
            if needs in (None, trailer) and (mode == "simulation" or not simulation_only)]


def controller_options(trailer):
    return [name for name, (_, needs) in CONTROLLERS.items() if needs == trailer]


def map_names(root):
    maps = Path(root) / "maps"
    return sorted(str(path.parent.relative_to(maps)) for path in maps.rglob("pointcloud_map.pcd"))


def bag_root(root):
    return Path(os.environ.get("BAG_ROOT", Path(root) / "rosbags"))


def artifact_name(name):
    """An optional folder name, using the same naming rules as scripts/map.sh."""
    name = name.strip()
    if name and not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Use letters, digits, underscores or hyphens for the name")
    return name


def mapping_bags(root):
    """Recordings a map can be made from (they hold LiDAR), newest first."""
    bags = []
    for metadata in bag_root(root).glob("*/metadata.yaml"):
        try:
            if "sensor_msgs/msg/PointCloud2" in metadata.read_text(errors="replace"):
                bags.append((metadata.stat().st_mtime, metadata.parent.name))
        except OSError:
            continue
    return [name for _, name in sorted(bags, reverse=True)]


@dataclass(frozen=True)
class SessionConfig:
    mode: str = "simulation"
    trailer: bool = True
    map_name: str = DEFAULT_MAP
    planner: str = "cpp_v5_planner"
    controller: str = ""          # empty: the controller for the trailer setting
    can_interface: str = "can1"
    imu_port: str = "/dev/ttyUSB_IMU"
    steer_delay_s: float = 0.09
    pedestrian_config: str = ""
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS

    def __post_init__(self):
        validate_max_speed(self.max_speed_mps)
        if not isfinite(self.steer_delay_s) or self.steer_delay_s < 0:
            raise ValueError("Steering delay must be finite and nonnegative")
        if self.mode not in MODES:
            raise ValueError("Choose simulation or robot")
        if self.planner not in PLANNERS:
            raise ValueError(f"Unknown planner {self.planner}")
        _, needs, simulation_only = PLANNERS[self.planner]
        if needs is not None and needs != self.trailer:
            raise ValueError(f"{PLANNERS[self.planner][0]} needs the trailer {'attached' if needs else 'disabled'}")
        if simulation_only and self.mode == "robot":
            raise ValueError("The straight-line smoke test is simulation-only")
        if not self.controller:
            object.__setattr__(self, "controller", controller_options(self.trailer)[0])
        if self.controller not in controller_options(self.trailer):
            raise ValueError(f"Controller {self.controller} does not match the trailer setting")
        if not self.map_name.strip():
            raise ValueError("Choose a map")

    def updated(self, **changes):
        """Apply changes, swapping in defaults where a planner or controller no longer fits."""
        values = {name: value for name, value in changes.items()
                  if value is not None and (value != "" or name == "pedestrian_config")}
        mode, trailer = values.get("mode", self.mode), values.get("trailer", self.trailer)
        if values.get("planner", self.planner) not in planner_options(mode, trailer):
            values["planner"] = default_planner(trailer)
        if values.get("controller", self.controller) not in controller_options(trailer):
            values["controller"] = ""
        return replace(self, **values)

    @property
    def observation_components(self):
        if self.mode == "simulation":
            return ("tf", "sim", "visualization")
        return ("tf", "can", "lidar", "imu", "localization",
                *(("hitch",) if self.trailer else ()), "visualization")

    def arguments(self, component, active_can=False):
        # The modulo window stays open across sessions.
        return [f"component:={component}", f"sim:={str(self.mode == 'simulation').lower()}",
                f"trailer:={str(self.trailer).lower()}", f"planner:={self.planner}",
                f"controller:={self.controller}", f"map:={self.map_name}",
                f"max_speed_mps:={self.max_speed_mps}",
                f"can_interface:={self.can_interface}", f"imu_port:={self.imu_port}",
                f"pedestrian_config:={self.pedestrian_config or 'disabled'}",
                f"receive_only:={str(not active_can).lower()}",
                *([f"steer_delay_s:={self.steer_delay_s}"] if self.mode == "simulation" else [])]


def validate_pedestrian_config(config, root):
    if not config.pedestrian_config:
        return
    from .pedestrian_node import load_runtime_config

    if config.planner not in ("truck_hybrid_astar", "v5_planner", "cpp_v5_planner"):
        raise ValueError("Pedestrian protection requires Truck Hybrid A*, V5 or C++ V5")
    maps = Path(os.environ.get("AGILEX_MAPS") or Path(root) / "maps")
    settings, _ = load_runtime_config(config.pedestrian_config, map_id=config.map_name,
                                      map_file=maps / config.map_name / "lanelet2_map.osm")
    deployment = "simulation" if config.mode == "simulation" else "robot_experiment"
    if settings.get("deployment") != deployment:
        raise ValueError(f"Pedestrian configuration deployment must be {deployment}")


def can_is_up(interface):
    result = subprocess.run(["ip", "-details", "link", "show", interface], capture_output=True, text=True, timeout=5)
    if result.returncode:
        raise RuntimeError(f"No {interface}: is the CAN adapter plugged in?")
    return bool(re.search(r"<[^>]*\bUP\b", result.stdout))


def bring_up_can(interface):
    """Bring a down CAN interface up at 500 kbit/s, as scripts/can_up.sh does.

    Sessions have no terminal for sudo's prompt, so the password is asked in a dialog (pkexec)."""
    if not re.fullmatch(r"\w[\w.-]{0,14}", interface):
        raise RuntimeError(f"Invalid CAN interface {interface!r}")
    if can_is_up(interface):
        return
    command = [shutil.which("ip") or "ip", "link", "set", interface, "up", "type", "can", "bitrate", "500000"]
    attempts = [["sudo", "-n", *command]]
    if shutil.which("pkexec") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        attempts.append(["pkexec", *command])
    for attempt in attempts:
        try:
            result = subprocess.run(attempt, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            continue
        if result.returncode == 0 and can_is_up(interface):
            return
    raise RuntimeError(f"Could not bring up {interface}; run ./scripts/can_up.sh {interface} in a terminal")


def terminate(process, timeouts=((signal.SIGINT, 5), (signal.SIGTERM, 2), (signal.SIGKILL, 2))):
    """Stop a process started with start_new_session, and everything in its group."""
    # A launch process can exit before a child; signal its group regardless.
    for sig, timeout in timeouts:
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return


class Session:
    """Own only this session's process groups; never attach to another launch."""
    def __init__(self, root):
        self.root = Path(root)
        self.config = None
        self.processes = {}
        self.motion = False
        self.motion_since = None
        self.log_dir = None
        self.recorder = None
        self.recording_path = None
        self.sensor_recording = False  # only the sensors run, to record them
        self.recording_live = False    # record_bag.sh first waits for every sensor

    def _preflight(self, components, active_can=False):
        for component in components:
            result = subprocess.run([sys.executable, str(self.root / "scripts/check_launch.py"),
                                     *self.config.arguments(component, active_can)],
                                    capture_output=True, text=True, timeout=30)
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip())

    def _launch(self, component, active_can=False):
        # One log per component, appended across restarts, so scripts/watch_logs.sh can follow it.
        with (self.log_dir / f"{component}.log").open("a") as log:
            process = subprocess.Popen(
                ["ros2", "launch", "agilex_bringup", "agilex.launch.py",
                 *self.config.arguments(component, active_can)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.processes[component] = process

    def _stop_component(self, component):
        process = self.processes.get(component)
        if process is not None:
            terminate(process)
        self.processes.pop(component, None)

    def start(self, config, components=None):
        if self.processes:
            raise RuntimeError("Stop the current session before changing configuration")
        components = components or config.observation_components
        self.config = config
        # Validate protection before starting even observation/hardware processes.
        validate_pedestrian_config(config, self.root)
        if config.mode == "robot":
            bring_up_can(config.can_interface)
            if not os.access(config.imu_port, os.R_OK | os.W_OK):
                raise RuntimeError(f"IMU port missing or inaccessible: {config.imu_port}")
        self._preflight(components)
        self.log_dir = self.root / "log" / f"gui_{time.time_ns()}"
        self.log_dir.mkdir(parents=True)
        try:
            for component in components:
                self._launch(component)
        except Exception:
            self.stop()
            raise

    def set_max_speed(self, speed):
        """Change limits between motion runs, retaining the observation session."""
        if not self.processes or self.motion or self.sensor_recording:
            raise RuntimeError("Pause autonomous motion before updating max speed")
        updated = self.config.updated(max_speed_mps=speed)
        with (self.log_dir / "speed_limits.jsonl").open("a") as log:
            log.write(json.dumps(dict(stamp_ns=time.time_ns(),
                                      previous_max_speed_mps=self.config.max_speed_mps,
                                      max_speed_mps=updated.max_speed_mps)) + "\n")
        self.config = updated

    def record_sensors(self, config, name=""):
        """Start the sensors, CAN receive-only, and record them for a map, as ./launch_terminals.sh mapping does."""
        if config.mode != "robot":
            raise RuntimeError("Choose Robot to record its sensors")
        name = artifact_name(name)
        if name and (bag_root(self.root) / name).exists():
            raise RuntimeError(f"Recording {name} already exists; choose a new name")
        self.start(config, (*SENSOR_COMPONENTS, *(("hitch",) if config.trailer else ())))
        self.sensor_recording = True
        try:
            self.start_recording(name)
        except Exception:
            self.stop()
            raise

    def run(self, wait_for_feedback=None):
        if not self.processes or self.motion:
            raise RuntimeError("Start an observation session first")
        if self.failures():
            raise RuntimeError("A session component has exited; inspect its log")
        validate_pedestrian_config(self.config, self.root)
        self._preflight(("planning", "control", *(("can",) if self.config.mode == "robot" else ())),
                        active_can=True)
        try:
            if self.config.mode == "robot":
                self._stop_component("can")
                self._launch("can", active_can=True)
                if wait_for_feedback is not None:
                    wait_for_feedback()
            self._launch("control")
            self._launch("planning")
            self.motion = True
            self.motion_since = time.monotonic()
        except Exception:
            self.stop()
            raise

    def stop_motion(self):
        self._stop_component("control")
        self._stop_component("planning")
        if self.config and self.config.mode == "robot" and self.motion:
            # The command-mode driver's shutdown sends stop before closing CAN.
            self._stop_component("can")
            self._launch("can", active_can=False)
        self.motion = False

    def stop(self):
        # Flush the bag before its publishers stop.
        self.stop_recording()
        for component in ("control", "can", "planning", *tuple(self.processes)):
            self._stop_component(component)
        self.motion = self.sensor_recording = False

    def start_recording(self, name=""):
        if not self.processes:
            raise RuntimeError("Start a session before recording")
        if self.recorder is not None:
            raise RuntimeError("Already recording")
        bags = bag_root(self.root)
        name = artifact_name(name)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        default = f"mapping_{stamp}" if self.sensor_recording else \
            f"run_{stamp}_{self.config.mode}_{self.config.planner}"
        path = bags / (name or default)
        if name and path.exists():
            raise RuntimeError(f"Recording {path.name} already exists; choose a new name")
        suffix = 2
        while path.exists():
            path = bags / f"{default}_{suffix}"
            suffix += 1
        if self.sensor_recording:
            # The bag ./scripts/map.sh create makes a map from.
            command = [str(self.root / "scripts/record_bag.sh"), str(path)]
        else:
            # Humble takes the topics as plain arguments; later distributions need --topics.
            topics = RECORD_TOPICS if os.environ.get("ROS_DISTRO") == "humble" else ("--topics", *RECORD_TOPICS)
            command = ["ros2", "bag", "record", "-s", "mcap", "-o", str(path), *topics]
        bags.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / "record.log").open("a") as log:
            self.recorder = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.recording_path = path
        self.recording_live = False

    def stop_recording(self):
        if self.recorder is not None:
            # SIGINT lets rosbag2 write the bag's metadata.
            terminate(self.recorder, ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 2)))
        self.recorder = None

    @property
    def recording(self):
        return self.recorder is not None and (self.recording_live or not self.sensor_recording)

    def _record_log(self):
        try:
            return (self.log_dir / "record.log").read_text(errors="replace")
        except OSError:
            return ""

    def poll_recording(self):
        """True once, when record_bag.sh has heard from every sensor and starts writing the bag."""
        if self.recorder is None or self.recording_live or not self.sensor_recording:
            return False
        self.recording_live = "Recording to" in self._record_log()
        return self.recording_live

    def recording_problem(self):
        lines = [line.strip() for line in self._record_log().splitlines()
                 if line.strip() and not line.startswith("Flushing recording")]  # record_bag.sh's exit notice
        return lines[-1] if lines else f"see {self.log_dir / 'record.log'}"

    def failures(self):
        return [name for name, process in tuple(self.processes.items()) if process.poll() is not None]


class ScriptTask:
    """A stack script run for the GUI in its own process group; its output is kept in log_dir/<name>.log."""

    def __init__(self, root, name):
        self.root = Path(root)
        self.log_dir = self.root / "log" / f"{name}_{time.time_ns()}"
        self.log = self.log_dir / f"{name}.log"
        self.process = None
        self.stopped = False
        self._lock = threading.Lock()

    def _run(self, command, on_line, env=None):
        """Run the script to its end, passing on each output line; False if it was stopped."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self.log.open("w") as log:
            with self._lock:
                if self.stopped:
                    return False
                self.process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    start_new_session=True, env=env)
            for line in self.process.stdout:
                log.write(line)
                log.flush()
                on_line(line.strip())
            self.process.wait()
        return not self.stopped

    def stop(self):
        with self._lock:
            self.stopped = True
            process = self.process
        if process is not None:
            terminate(process)


class SensorCheck(ScriptTask):
    """scripts/test_hardware.sh: each sensor's result as its PASS or FAIL line arrives."""

    def __init__(self, root, config):
        super().__init__(root, "check")
        self.config = config
        self.results = dict.fromkeys(SENSORS.values(), "waiting")  # then "ok", "failed" or "" (not checked)

    def run(self):
        """Bring up CAN if needed, then check every sensor (up to a few minutes); returns a summary."""
        names, problems = list(SENSORS), []
        try:
            bring_up_can(self.config.can_interface)
        except RuntimeError as error:
            self.results["CAN"] = "failed"
            names.remove("can")
            problems.append(str(error) + ".")
        reason, answered = "", False  # the script's last words before any result, if it gives up early

        def read(line):
            nonlocal reason, answered
            result = re.match(r"(PASS|FAIL) (\w+):", line)
            if result and result[2] in SENSORS:
                self.results[SENSORS[result[2]]] = "ok" if result[1] == "PASS" else "failed"
                answered = True
            elif line and not answered:
                reason = line
        command = [str(self.root / "scripts/test_hardware.sh"), *names,
                   f"imu_port:={self.config.imu_port}", f"can_interface:={self.config.can_interface}"]
        finished = self._run(command, read, env=dict(os.environ, ROS_LOG_DIR=str(self.log_dir)))
        for name, value in self.results.items():
            if value == "waiting":
                self.results[name] = ""
        if not finished:
            return "Sensor check stopped."
        if all(value == "ok" for value in self.results.values()):
            return "LiDAR, IMU and CAN are sending data."
        silent = [SENSORS[name] for name in names if self.results[SENSORS[name]] == "failed"]
        if silent:
            problems.append(f"No data from {', '.join(silent)}; see Logs.")
        if "" in self.results.values():
            problems.append(reason or f"The check stopped early; see {self.log}")
        return " ".join(problems)


class MapMaker(ScriptTask):
    """./scripts/map.sh create: a named map under maps/generated/."""

    def __init__(self, root, bag, trailer, name=""):
        super().__init__(root, "map")
        self.bag = bag_root(root) / bag
        self.map_name = f"generated/{artifact_name(name) or artifact_name(bag)}"
        self.trailer = trailer
        self.progress = ""   # the script's latest line
        self.created = False

    def run(self):
        """Make the map (minutes for a long drive); returns a summary."""
        command = [str(self.root / "scripts/map.sh"), "create", str(self.bag), self.map_name.split("/")[-1],
                   *(("--trailer",) if self.trailer else ())]
        if not self._run(command, lambda line: setattr(self, "progress", line or self.progress)):
            return "Map creation stopped."
        self.created = self.process.returncode == 0 and \
            (self.root / "maps" / self.map_name / "pointcloud_map.pcd").is_file()
        if not self.created:
            return self.progress or f"Map creation failed; see {self.log}"
        return f"Map ready: {self.map_name}, now selected under Map. Check its walls and green floor."
