"""Shared simulation/experiment lifecycle, independent of the display."""
from dataclasses import dataclass, field, replace
from copy import deepcopy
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

from .vehicle_profiles import load_profile
from .vehicle_runtime import resolve_runtime
from .profile_changes import ProfileChanges

MODES = ("simulation", "robot")
# id: (label, required trailer setting or None for either, simulation only)
PLANNERS = {
    "v5_planner": ("Trailer parking (V5)", True, False),
    "truck_hybrid_astar": ("Truck parking (Hybrid A*)", False, False),
    "planner": ("Hold still (empty planner slot)", None, False),
    "straight_line_planner": ("Straight-line smoke test", None, True),
    "differential_planner": ("Differential straight-line / A*", False, False),
    "four_wheel_steering_planner": ("4WS planner (placeholder)", False, False),
}
# id: (label, trailer setting)
CONTROLLERS = {
    "truck_trailer_mpc": ("Truck-trailer MPC", True),
    "truck_mpc": ("Truck MPC", False),
    "truck_trailer_lqr": ("Truck-trailer LQR", True),
    "truck_lqr": ("Truck LQR", False),
    "differential_controller": ("Differential Pure Pursuit", False),
    "four_wheel_steering_controller": ("4WS controller (placeholder)", False),
}
DEFAULT_MAP = "lab_T_map_oct_21"
# Everything needed to replay and analyse a run; raw LiDAR is left out (~20 MB/s).
RECORD_TOPICS = (
    "/localization/kinematic_state", "/localization/scan_matching/score",
    "/vehicle/status/velocity_status", "/vehicle/status/steering_status",
    "/vehicle/status/control_mode", "/vehicle/trailer_state", "/sensing/imu/imu_data",
    "/sensing/lidar/timing", "/hitch/calibration_status", "/hitch_angle_raw", "/hitch_angle_kalman",
    "/perception/obstacle_points", "/safety/collision_stop/map", "/safety/collision_stop/lidar",
    "/initialpose", "/planning/mission_planning/goal",
    "/planning/planner/trajectory", "/planning/planner/trailer_path", "/planner/status",
    "/planning/hybrid_astar/trajectory", "/planning/hybrid_astar/path", "/planning/hybrid_astar/status",
    "/control/command/control_cmd", "/control/predicted_path",
    "/control/truck_trailer_mpc/diagnostic_data",
    "/agilex/session/status", "/tf", "/tf_static", "/rosout",
    "/joy", "/vehicle/status/base_ready", "/vehicle/status_json",
    "/vehicle/status/base_diagnostic", "/vehicle/status/command_sent",
    "/vehicle/command_json", "/vehicle/rpm_command", "/vehicle/manual_inhibit", "/vehicle/auto_inhibit",
    "/planning/differential/path", "/planning/differential/costmap", "/planning/differential/status",
    "/control/differential/cmd_vel", "/control/differential/status",
    "/planning/differential/markers",
)


def _compatible(name, kinematics):
    if kinematics == "ackermann":
        return not name.startswith(("differential_", "four_wheel_steering_"))
    return name.startswith(kinematics + "_")


def default_planner(trailer, kinematics="ackermann"):
    if kinematics != "ackermann":
        return kinematics + "_planner"
    return "v5_planner" if trailer else "truck_hybrid_astar"


def planner_options(mode, trailer, kinematics="ackermann"):
    return [name for name, (_, needs, simulation_only) in PLANNERS.items()
            if _compatible(name, kinematics) and needs in (None, trailer)
            and (mode == "simulation" or not simulation_only)]


def controller_options(trailer, kinematics="ackermann"):
    return [name for name, (_, needs) in CONTROLLERS.items()
            if _compatible(name, kinematics) and needs == trailer]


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
    trailer: bool = False
    map_name: str = DEFAULT_MAP
    planner: str = ""
    controller: str = ""          # empty: the controller for the trailer setting
    can_interface: str = ""  # compatibility fields; connections come from the profile
    imu_port: str = ""
    steer_delay_s: float | None = None
    max_speed_mps: float | None = None
    vehicle_profile: str = ""    # empty means no vehicle selected
    operation: str = ""          # empty selects the supported default for this vehicle
    kinematics: str = field(default="", init=False)

    def __post_init__(self):
        if self.vehicle_profile:
            object.__setattr__(self, "kinematics", load_profile(self.vehicle_profile)["kinematics"])
        if self.max_speed_mps is None:
            object.__setattr__(self, "max_speed_mps", load_profile(self.vehicle_profile)["limits"]["forward_speed"]
                               if self.vehicle_profile else 0.)
        if (not isfinite(self.max_speed_mps) or self.max_speed_mps < 0
                or (self.vehicle_profile and self.max_speed_mps == 0)):
            raise ValueError("Max speed must be finite and positive")
        if self.steer_delay_s is None:
            object.__setattr__(self, "steer_delay_s", self.profile["limits"]["steering_delay"] if self.vehicle_profile else 0.)
        if not self.operation:
            object.__setattr__(self, "operation", "manual" if self.kinematics == "differential" and self.mode == "robot" else "autonomy")
        if self.operation not in ("manual", "autonomy", "mapping"):
            raise ValueError("Choose manual driving, autonomy or 2D mapping")
        if not isfinite(self.steer_delay_s) or self.steer_delay_s < 0:
            raise ValueError("Steering delay must be finite and nonnegative")
        if self.mode not in MODES:
            raise ValueError("Choose simulation or robot")
        if not self.vehicle_profile:
            object.__setattr__(self, "planner", "")
            object.__setattr__(self, "controller", "")
            return
        if not self.planner:
            object.__setattr__(self, "planner", default_planner(self.trailer, self.kinematics))
        if self.planner not in PLANNERS:
            raise ValueError(f"Unknown planner {self.planner}")
        _, needs, simulation_only = PLANNERS[self.planner]
        if needs is not None and needs != self.trailer:
            raise ValueError(f"{PLANNERS[self.planner][0]} needs the trailer {'attached' if needs else 'disabled'}")
        if simulation_only and self.mode == "robot":
            raise ValueError("The straight-line smoke test is simulation-only")
        if self.planner not in planner_options(self.mode, self.trailer, self.kinematics):
            raise ValueError("Planner does not match the selected robot type")
        if not self.controller:
            object.__setattr__(self, "controller", controller_options(self.trailer, self.kinematics)[0])
        if self.controller not in controller_options(self.trailer, self.kinematics):
            raise ValueError(f"Controller {self.controller} does not match the trailer setting")
        if self.operation == "autonomy" and not self.map_name.strip():
            raise ValueError("Choose a map")

    def updated(self, **changes):
        """Apply changes, swapping in defaults where a planner or controller no longer fits."""
        values = {name: value for name, value in changes.items() if value not in (None, "")}
        if changes.get("vehicle_profile") == "":
            values["vehicle_profile"] = ""
        mode, trailer = values.get("mode", self.mode), values.get("trailer", self.trailer)
        path = values.get("vehicle_profile", self.vehicle_profile)
        if path != self.vehicle_profile and not changes.get("operation"):
            values["operation"] = ""
        if path and path != self.vehicle_profile and "steer_delay_s" not in changes:
            values["steer_delay_s"] = load_profile(path)["limits"]["steering_delay"]
        if path != self.vehicle_profile and "max_speed_mps" not in values:
            values["max_speed_mps"] = load_profile(path)["limits"]["forward_speed"] if path else 0.
        if not path:
            return replace(self, **{**values, "planner": "", "controller": "", "trailer": False})
        kinematics = load_profile(path)["kinematics"]
        if mode == "simulation":
            values["operation"] = "autonomy"
        if kinematics != "ackermann":
            trailer = values["trailer"] = False
        if values.get("planner", self.planner) not in planner_options(mode, trailer, kinematics):
            values["planner"] = default_planner(trailer, kinematics)
        if values.get("controller", self.controller) not in controller_options(trailer, kinematics):
            values["controller"] = ""
        return replace(self, **values)

    @property
    def observation_components(self):
        return self.runtime.components

    @property
    def runtime(self):
        return self.runtime_for_profile(self.profile if self.vehicle_profile else None)

    def runtime_for_profile(self, profile):
        return resolve_runtime(profile, mode=self.mode, trailer=self.trailer, operation=self.operation)

    @property
    def profile(self):
        return self.profile_with_limits(load_profile(self.vehicle_profile))

    def profile_with_limits(self, source):
        profile = deepcopy(source)
        profile["limits"]["forward_speed"] = self.max_speed_mps
        profile["limits"]["reverse_speed"] = min(profile["limits"]["reverse_speed"], self.max_speed_mps)
        return profile

    @property
    def runtime_key(self):
        return (self.vehicle_profile, self.mode, self.trailer, self.operation, self.max_speed_mps)

    def arguments(self, component, active_can=False):
        # The GUI's own RViz window stays open across sessions.
        return [f"vehicle_profile:={self.vehicle_profile}", f"component:={component}",
                f"operation:={self.operation}",
                f"sim:={str(self.mode == 'simulation').lower()}",
                f"trailer:={str(self.trailer).lower()}", f"planner:={self.planner}",
                f"controller:={self.controller}", f"map:={self.map_name}",
                "rviz:=false", f"receive_only:={str(not active_can).lower()}",
                *([f"steer_delay_s:={self.steer_delay_s}"] if self.mode == "simulation" else [])]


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
        self.profile_snapshot = ""
        self.profile_changes = ProfileChanges()
        self.runtime = None
        self._runtime_key = None
        self.processes = {}
        self.motion = False
        self.motion_since = None
        self.log_dir = None
        self.recorder = None
        self.recording_path = None
        self.sensor_recording = False  # only the sensors run, to record them
        self.recording_live = False    # record_bag.sh first waits for every sensor
        self.reverse_speed_limit = None

    def _arguments(self, component, active_can=False):
        config = replace(self.config, vehicle_profile=self.profile_snapshot) if self.profile_snapshot else self.config
        return config.arguments(component, active_can)

    def runtime_for(self, config):
        if self.runtime is not None and config.runtime_key == self._runtime_key:
            return self.runtime
        return config.runtime

    def _preflight(self, components, active_can=False):
        for component in components:
            result = subprocess.run([sys.executable, str(self.root / "scripts/check_launch.py"),
                                     *self._arguments(component, active_can)],
                                    capture_output=True, text=True, timeout=30)
            if self.log_dir is not None:
                with (self.log_dir / "preflight.log").open("a") as log:
                    log.write(f"[{component}] exit code {result.returncode}\n")
                    for output in (result.stdout, result.stderr):
                        if output:
                            log.write(output.rstrip("\n") + "\n")
            if result.returncode:
                reason = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
                raise RuntimeError(f"{component}: {reason}")

    def _launch(self, component, active_can=False):
        # One log per component, appended across restarts, so scripts/watch_logs.sh can follow it.
        with (self.log_dir / f"{component}.log").open("a") as log:
            process = subprocess.Popen(
                ["ros2", "launch", "agilex_bringup", "agilex.launch.py",
                 *self._arguments(component, active_can)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.processes[component] = process

    def _stop_component(self, component):
        process = self.processes.get(component)
        if process is not None:
            terminate(process)
        self.processes.pop(component, None)

    def start(self, config, components=None, log_dir=None):
        if self.processes:
            raise RuntimeError("Stop the current session before changing configuration")
        source = load_profile(config.vehicle_profile) if config.vehicle_profile else None
        profile = config.profile_with_limits(source) if source is not None else None
        self.reverse_speed_limit = source["limits"]["reverse_speed"] if source is not None else None
        runtime = config.runtime_for_profile(profile)
        runtime.require_supported()
        components = components or runtime.components
        self.config = config
        self.runtime = runtime
        self._runtime_key = config.runtime_key
        self.profile_snapshot = ""
        self.log_dir = Path(log_dir) if log_dir else self.root / "log" / f"gui_{time.time_ns()}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        import json
        from dataclasses import asdict
        snapshot = self.log_dir / "vehicle_profile.json"
        snapshot.write_text(json.dumps(profile, indent=2))
        (self.log_dir / "runtime.json").write_text(json.dumps(asdict(runtime), indent=2))
        if config.vehicle_profile:
            self.profile_snapshot = str(snapshot.resolve())
            self.profile_changes.start(config.vehicle_profile, source)
        if config.mode == "robot":
            for component, connection in runtime.connections:
                if component not in components:
                    continue
                if connection["transport"] == "can":
                    bring_up_can(connection["endpoint"])
                if connection["transport"] in ("serial", "usb"):
                    endpoint = connection["endpoint"]
                    if not endpoint or not os.access(endpoint, os.R_OK | os.W_OK):
                        raise RuntimeError(f"Device missing or inaccessible: {endpoint or '(no device selected)'}")
        self._preflight(components)
        try:
            for component in components:
                self._launch(component)
        except Exception:
            self.stop()
            raise

    def set_max_speed(self, speed):
        """Update the stopped session's snapshot without reloading its geometry."""
        if not self.processes or self.motion or self.sensor_recording:
            raise RuntimeError("Pause autonomous motion before updating max speed")
        updated = self.config.updated(max_speed_mps=speed)
        profile = load_profile(self.profile_snapshot)
        profile["limits"]["forward_speed"] = updated.max_speed_mps
        profile["limits"]["reverse_speed"] = min(self.reverse_speed_limit, updated.max_speed_mps)
        runtime = updated.runtime_for_profile(profile)
        runtime.require_supported()
        import json
        from dataclasses import asdict
        snapshot = Path(self.profile_snapshot)
        pending = snapshot.with_suffix(".json.tmp")
        pending.write_text(json.dumps(profile, indent=2))
        pending.replace(snapshot)
        (self.log_dir / "runtime.json").write_text(json.dumps(asdict(runtime), indent=2))
        with (self.log_dir / "speed_limits.jsonl").open("a") as log:
            log.write(json.dumps(dict(stamp_ns=time.time_ns(), previous_max_speed_mps=self.config.max_speed_mps,
                                      max_speed_mps=updated.max_speed_mps)) + "\n")
        self.config, self.runtime, self._runtime_key = updated, runtime, updated.runtime_key

    def record_sensors(self, config, name=""):
        """Start the sensors, CAN receive-only, and record them for a map, as ./launch_terminals.sh mapping does."""
        if config.mode != "robot":
            raise RuntimeError("Choose Robot to record its sensors")
        if config.runtime.mapping_problem:
            raise RuntimeError(config.runtime.mapping_problem)
        name = artifact_name(name)
        if name and (bag_root(self.root) / name).exists():
            raise RuntimeError(f"Recording {name} already exists; choose a new name")
        if config.kinematics == "differential":
            # Mapping needs the established manual deadman control and encoder
            # velocity, without a map, pose localizer or autonomous controller.
            config = config.updated(operation="manual")
            components = tuple(dict.fromkeys((*config.runtime.components,
                                              *(node.component for node in config.runtime.nodes))))
        else:
            components = tuple(dict.fromkeys(("tf", *(node.component for node in config.runtime.nodes),
                                              *(("hitch",) if config.trailer else ()))))
        self.start(config, components)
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
        runtime = self.runtime_for(self.config)
        if runtime.operation in ("manual", "mapping"):
            raise RuntimeError("Manual driving is available after Start; release both bumpers, then hold the manual enable bumper.")
        self._preflight(("planning", "control", *runtime.restart_on_engage),
                        active_can=True)
        try:
            for component in runtime.restart_on_engage:
                self._stop_component(component)
                self._launch(component, active_can=True)
            if runtime.restart_on_engage and wait_for_feedback is not None:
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
        if self.config and self.motion:
            # The command-mode driver's shutdown sends stop before closing CAN.
            for component in self.runtime_for(self.config).restart_on_engage:
                self._stop_component(component)
                self._launch(component, active_can=False)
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
        activity = "manual" if self.config.operation == "manual" else self.config.planner
        default = f"mapping_{stamp}" if self.sensor_recording else \
            f"run_{stamp}_{self.config.mode}_{activity}"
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
            if self.recording_path and self.recording_path.is_dir() and self.log_dir:
                for name in ("vehicle_profile.json", "runtime.json"):
                    source = self.log_dir / name
                    if source.is_file():
                        shutil.copyfile(source, self.recording_path / name)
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


class RuntimeSensorCheck(ScriptTask):
    """Check the resolved drivers with motion inhibited by the manager.

    The same Session owns preflight, processes, logs and cleanup as normal
    operation. The manager's subscriptions supply measured feedback freshness.
    """
    def __init__(self, root, config, fresh, timeout=15.0, detail=lambda name: None):
        super().__init__(root, "check")
        self.config, self.fresh, self.timeout = config, fresh, timeout
        self.detail = detail
        self.results = dict.fromkeys((label for _, label in config.runtime.sensors), "waiting")
        self.session = Session(root)

    def run(self):
        try:
            if self.stopped:
                return "Sensor check stopped."
            config = self.config
            if config.kinematics == "differential":
                config = config.updated(operation="manual")
                components = tuple(dict.fromkeys((*config.runtime.components,
                                                  *(node.component for node in config.runtime.nodes))))
            else:
                components = tuple(dict.fromkeys(("tf", *(node.component for node in config.runtime.nodes))))
            # Check drivers before a map exists. This separate session never
            # receives manual/autonomous permission from the manager.
            self.session.start(config, components=components, log_dir=self.log_dir)
            deadline = time.monotonic() + self.timeout
            while not self.stopped:
                for name in self.results:
                    self.results[name] = "ok" if self.fresh(name) else "waiting"
                if all(value == "ok" for value in self.results.values()):
                    return "Sending data: " + ", ".join(self.results) + "."
                failures = self.session.failures()
                if failures:
                    raise RuntimeError("Component exited: " + ", ".join(failures))
                if time.monotonic() >= deadline:
                    break
                time.sleep(.1)
            if self.stopped:
                return "Sensor check stopped."
            for name, value in self.results.items():
                if value == "waiting":
                    self.results[name] = "failed"
            return " ".join(self.detail(name) or f"No valid feedback: {name}."
                            for name, value in self.results.items() if value == "failed")
        finally:
            self.session.stop()

    def stop(self):
        self.stopped = True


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
