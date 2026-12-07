#!/usr/bin/env python3
"""Resolve terminal panes and device checks from the same profile as the app."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/bringup/agilex_bringup"))
from agilex_bringup.session import SessionConfig, bring_up_can


def main():
    path, workflow, trailer, operation, dry_run, joy = sys.argv[1:]
    config = SessionConfig(vehicle_profile=str(Path(path).resolve()),
                           mode="simulation" if workflow == "sim" else "robot",
                           trailer=trailer == "true", operation="" if operation == "auto" else operation)
    runtime = config.runtime
    runtime.require_supported()
    if workflow == "mapping" and runtime.mapping_problem:
        raise RuntimeError(runtime.mapping_problem)
    if workflow == "mapping" and config.kinematics == "differential":
        raise RuntimeError("Use the app's Record rosbag for differential mapping; it supervises manual gamepad permission and saves sensor calibration.")
    components = list(runtime.components)
    if workflow in ("sensors", "mapping"):
        driver_components = {node.component for node in runtime.nodes}
        components = [name for name in components if name in ("tf", "hitch") or name in driver_components]
    elif config.operation == "autonomy":
        components += ["control", "planning"]
    if joy == "true" and "joy" not in components:
        components.append("joy")
    if config.mode == "robot" and dry_run != "true":
        for component, connection in runtime.connections:
            if component not in components:
                continue
            if connection["transport"] == "can":
                bring_up_can(connection["endpoint"])
            elif connection["transport"] in ("serial", "usb"):
                if not os.access(connection["endpoint"], os.R_OK | os.W_OK):
                    raise RuntimeError(f"Device missing or inaccessible: {connection['endpoint']}")
    print("\n".join(dict.fromkeys(components)))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
