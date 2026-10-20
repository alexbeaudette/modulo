"""LiDAR restart selection and shutdown, without ROS or sensor hardware."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


spec = importlib.util.spec_from_file_location(
    "stop_check_lidar", Path(__file__).resolve().parents[1] / "scripts/stop_check_lidar.py")
restart = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restart)


def test_only_same_user_exact_driver_and_domain_are_selected(tmp_path, monkeypatch):
    process = tmp_path / "123"
    process.mkdir()
    executable = process / "exe"
    executable.symlink_to("/drivers/rslidar_sdk_node")
    environment = process / "environ"
    environment.write_bytes(b"ROS_DOMAIN_ID=25\0OTHER=value\0")
    assert restart.matches_driver(process, 25)
    assert not restart.matches_driver(process, 0)
    monkeypatch.setattr(restart.os, "getuid", lambda: process.stat().st_uid + 1)
    assert not restart.matches_driver(process, 25)
    monkeypatch.undo()
    executable.unlink()
    executable.symlink_to("/drivers/unrelated_rslidar_sdk_node")
    assert not restart.matches_driver(process, 25)
    executable.unlink()
    executable.symlink_to("/drivers/rslidar_sdk_node")
    environment.write_bytes(b"OTHER=value\0")
    assert restart.matches_driver(process, 0)
    assert not restart.matches_driver(process, 25)
    environment.unlink()
    assert not restart.matches_driver(process, 0)


def test_restart_waits_for_selected_process_and_leaves_others_running(tmp_path, monkeypatch):
    selected = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (tmp_path / str(selected.pid)).mkdir()
    (tmp_path / str(unrelated.pid)).mkdir()
    monkeypatch.setattr(restart, "matches_driver", lambda process, domain: process.name == str(selected.pid))
    try:
        restart.stop_existing_lidar(tmp_path)
        assert selected.wait(timeout=1) is not None
        assert unrelated.poll() is None
    finally:
        for process in (selected, unrelated):
            if process.poll() is None:
                process.kill()
            process.wait()


def test_restart_escalates_and_reports_failure_before_new_driver(tmp_path, monkeypatch):
    (tmp_path / "123").mkdir()
    monkeypatch.setattr(restart, "matches_driver", lambda *args: True)
    read_fd, write_fd = os.pipe()
    monkeypatch.setattr(restart.os, "pidfd_open", lambda pid: read_fd)
    signals = []
    monkeypatch.setattr(restart.signal, "pidfd_send_signal", lambda fd, sig: signals.append(sig))
    class NeverExited:
        def register(self, *args):
            pass

        def poll(self, timeout):
            return []
    monkeypatch.setattr(restart.select, "poll", NeverExited)
    try:
        with pytest.raises(RuntimeError, match="did not stop"):
            restart.stop_existing_lidar(tmp_path)
        assert signals == [restart.signal.SIGINT, restart.signal.SIGTERM, restart.signal.SIGKILL]
    finally:
        os.close(write_fd)
