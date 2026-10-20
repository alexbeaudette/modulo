#!/usr/bin/env python3
"""Stop this user's local LiDAR driver in this ROS domain before a fresh check."""
import os
from pathlib import Path
import select
import signal
import sys


def matches_driver(process, domain):
    try:
        if process.stat().st_uid != os.getuid():
            return False
        if process.joinpath("exe").readlink().name != "rslidar_sdk_node":
            return False
        environment = dict(entry.split(b"=", 1) for entry in process.joinpath("environ").read_bytes().split(b"\0")
                           if b"=" in entry)
        return int(environment.get(b"ROS_DOMAIN_ID", b"0")) == domain
    except (OSError, ValueError):
        return False


def stop_existing_lidar(proc=Path("/proc")):
    domain = int(os.environ.get("ROS_DOMAIN_ID", "0"))
    for process in proc.iterdir():
        if not process.name.isdigit() or not matches_driver(process, domain):
            continue
        try:
            # A pidfd keeps signals bound to this process even if its PID is reused.
            fd = os.pidfd_open(int(process.name))
        except ProcessLookupError:
            continue
        try:
            if not matches_driver(process, domain):
                continue
            print(f"Restarting existing LiDAR driver (PID {process.name}) for sensor check.", flush=True)
            poller = select.poll()
            poller.register(fd, select.POLLIN)
            for sig, timeout_ms in ((signal.SIGINT, 5000), (signal.SIGTERM, 2000), (signal.SIGKILL, 2000)):
                try:
                    signal.pidfd_send_signal(fd, sig)
                except ProcessLookupError:
                    break
                if poller.poll(timeout_ms):
                    break
            else:
                raise RuntimeError(f"LiDAR driver {process.name} did not stop")
        finally:
            os.close(fd)


if __name__ == "__main__":
    try:
        stop_existing_lidar()
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Could not restart LiDAR: {error}", file=sys.stderr)
        sys.exit(1)
