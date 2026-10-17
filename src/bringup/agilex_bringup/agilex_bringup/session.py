"""Shared simulation/experiment lifecycle, independent of the display."""
from dataclasses import dataclass, replace
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

MODES = ("simulation", "robot")
# id: (label, required trailer setting or None for either, simulation only)
PLANNERS = {
    "v5_planner": ("Trailer parking (V5)", True, False),
    "truck_hybrid_astar": ("Truck parking (Hybrid A*)", False, False),
    "planner": ("Hold still (empty planner slot)", None, False),
    "straight_line_planner": ("Straight-line smoke test", None, True),
}
# id: (label, trailer setting)
CONTROLLERS = {
    "truck_trailer_mpc": ("Truck-trailer MPC", True),
    "truck_mpc": ("Truck MPC", False),
}
DEFAULT_MAP = "tractor_trailer_rl_lab_parking_map"
# Everything needed to replay and analyse a run; raw LiDAR is left out (~20 MB/s).
RECORD_TOPICS = (
    "/localization/kinematic_state", "/localization/scan_matching/score",
    "/vehicle/status/velocity_status", "/vehicle/status/steering_status",
    "/vehicle/status/control_mode", "/vehicle/trailer_state", "/sensing/imu/imu_data",
    "/initialpose", "/planning/mission_planning/goal",
    "/planning/planner/trajectory", "/planning/planner/trailer_path", "/planner/status",
    "/planning/hybrid_astar/trajectory", "/planning/hybrid_astar/path", "/planning/hybrid_astar/status",
    "/control/command/control_cmd", "/control/predicted_path",
    "/control/truck_trailer_mpc/diagnostic_data",
    "/agilex/session/status", "/tf", "/tf_static", "/rosout",
)


def default_planner(trailer):
    return "v5_planner" if trailer else "truck_hybrid_astar"


def planner_options(mode, trailer):
    return [name for name, (_, needs, simulation_only) in PLANNERS.items()
            if needs in (None, trailer) and (mode == "simulation" or not simulation_only)]


def controller_options(trailer):
    return [name for name, (_, needs) in CONTROLLERS.items() if needs == trailer]


def map_names(root):
    maps = Path(root) / "maps"
    return sorted(str(path.parent.relative_to(maps)) for path in maps.rglob("pointcloud_map.pcd"))


@dataclass(frozen=True)
class SessionConfig:
    mode: str = "simulation"
    trailer: bool = True
    map_name: str = DEFAULT_MAP
    planner: str = "v5_planner"
    controller: str = ""          # empty: the controller for the trailer setting
    can_interface: str = "can0"
    imu_port: str = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"

    def __post_init__(self):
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
        values = {name: value for name, value in changes.items() if value not in (None, "")}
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
        # The GUI's own RViz window stays open across sessions.
        return [f"component:={component}", f"sim:={str(self.mode == 'simulation').lower()}",
                f"trailer:={str(self.trailer).lower()}", f"planner:={self.planner}",
                f"controller:={self.controller}", f"map:={self.map_name}",
                f"can_interface:={self.can_interface}", f"imu_port:={self.imu_port}",
                "rviz:=false", f"receive_only:={str(not active_can).lower()}"]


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

    def _preflight(self, components, active_can=False):
        for component in components:
            result = subprocess.run([sys.executable, str(self.root / "scripts/check_launch.py"),
                                     *self.config.arguments(component, active_can)],
                                    capture_output=True, text=True, timeout=30)
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip())

    def _launch(self, component, active_can=False):
        path = self.log_dir / f"{component}_{time.time_ns()}.log"
        with path.open("w") as log:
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

    def start(self, config):
        if self.processes:
            raise RuntimeError("Stop the current session before changing configuration")
        self.config = config
        if config.mode == "robot":
            result = subprocess.run(["ip", "-details", "link", "show", config.can_interface],
                                    capture_output=True, text=True, timeout=5)
            if result.returncode or not re.search(r"<[^>]*\bUP\b", result.stdout):
                raise RuntimeError(f"Bring up CAN first: ./scripts/can_up.sh {config.can_interface}")
            if not os.access(config.imu_port, os.R_OK | os.W_OK):
                raise RuntimeError(f"IMU port missing or inaccessible: {config.imu_port}")
        self._preflight(config.observation_components)
        self.log_dir = self.root / "log" / f"gui_{time.time_ns()}"
        self.log_dir.mkdir(parents=True)
        try:
            for component in config.observation_components:
                self._launch(component)
        except Exception:
            self.stop()
            raise

    def run(self):
        if not self.processes or self.motion:
            raise RuntimeError("Start an observation session first")
        if self.failures():
            raise RuntimeError("A session component has exited; inspect its log")
        self._preflight(("planning", "control", *(("can",) if self.config.mode == "robot" else ())),
                        active_can=True)
        try:
            if self.config.mode == "robot":
                self._stop_component("can")
                self._launch("can", active_can=True)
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
        self.motion = False

    def start_recording(self):
        if not self.processes:
            raise RuntimeError("Start a session before recording")
        if self.recorder is not None:
            raise RuntimeError("Already recording")
        bags = Path(os.environ.get("BAG_ROOT", self.root / "rosbags"))
        path = bags / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{self.config.mode}_{self.config.planner}"
        bags.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / "record.log").open("a") as log:
            self.recorder = subprocess.Popen(
                ["ros2", "bag", "record", "-s", "mcap", "-o", str(path), *RECORD_TOPICS],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.recording_path = path

    def stop_recording(self):
        if self.recorder is not None:
            # SIGINT lets rosbag2 write the bag's metadata.
            terminate(self.recorder, ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 2)))
        self.recorder = None

    def failures(self):
        return [name for name, process in tuple(self.processes.items()) if process.poll() is not None]
