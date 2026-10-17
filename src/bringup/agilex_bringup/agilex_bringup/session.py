"""Shared simulation/experiment lifecycle, independent of the desktop toolkit."""
from dataclasses import dataclass
from pathlib import Path
import os
import re
import signal
import subprocess
import sys
import time


@dataclass(frozen=True)
class SessionConfig:
    mode: str = "simulation"
    trailer: bool = True
    map_name: str = "tractor_trailer_rl_lab_parking_map"
    planner: str = "v5_planner"
    can_interface: str = "can0"
    imu_port: str = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"
    rviz: bool = True

    def __post_init__(self):
        if self.mode not in ("simulation", "robot"):
            raise ValueError("Choose simulation or robot")
        if self.planner not in ("v5_planner", "hybrid_astar_truck_planner", "planner", "straight_line_planner"):
            raise ValueError("Unknown planner")
        if self.planner == "v5_planner" and not self.trailer:
            raise ValueError("V5 requires a trailer")
        if self.planner == "hybrid_astar_truck_planner" and self.trailer:
            raise ValueError("Truck planner requires trailer disabled")
        if self.mode == "robot" and self.planner == "straight_line_planner":
            raise ValueError("The GUI's straight-line smoke test is simulation-only")
        if not self.map_name.strip():
            raise ValueError("Choose a map")

    @property
    def controller(self):
        return "truck_trailer_mpc" if self.trailer else "truck_mpc"

    @property
    def observation_components(self):
        if self.mode == "simulation":
            return ("tf", "sim", "visualization")
        return ("tf", "can", "lidar", "imu", "localization",
                *(("hitch",) if self.trailer else ()), "visualization")

    def arguments(self, component, active_can=False):
        return [f"component:={component}", f"sim:={str(self.mode == 'simulation').lower()}",
                f"trailer:={str(self.trailer).lower()}", f"planner:={self.planner}",
                f"controller:={self.controller}", f"map:={self.map_name}",
                f"can_interface:={self.can_interface}", f"imu_port:={self.imu_port}",
                f"rviz:={str(self.rviz).lower()}",
                f"receive_only:={str(not active_can).lower()}"]


class Session:
    """Own only this session's process groups; never attach to another launch."""
    def __init__(self, root):
        self.root = Path(root)
        self.config = None
        self.processes = {}
        self.motion = False
        self.motion_since = None
        self.log_dir = None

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
        if process is None:
            return
        # A launch process can exit before a child; signal its group regardless.
        for sig, timeout in ((signal.SIGINT, 5), (signal.SIGTERM, 2), (signal.SIGKILL, 2)):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                continue
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
        self.processes.pop(component, None)

    def start(self, config):
        if self.processes:
            raise RuntimeError("Stop the current session before changing configuration")
        self.config = config
        self.log_dir = self.root / "log" / f"gui_{time.time_ns()}"
        self.log_dir.mkdir(parents=True)
        if config.mode == "robot":
            result = subprocess.run(["ip", "-details", "link", "show", config.can_interface],
                                    capture_output=True, text=True, timeout=5)
            if result.returncode or not re.search(r"<[^>]*\bUP\b", result.stdout):
                raise RuntimeError(f"Bring up CAN first: ./scripts/can_up.sh {config.can_interface}")
            if not os.access(config.imu_port, os.R_OK | os.W_OK):
                raise RuntimeError(f"IMU port missing or inaccessible: {config.imu_port}")
        self._preflight(config.observation_components)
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
        for component in ("control", "can", "planning", *tuple(self.processes)):
            self._stop_component(component)
        self.motion = False

    def failures(self):
        return [name for name, process in tuple(self.processes.items()) if process.poll() is not None]
