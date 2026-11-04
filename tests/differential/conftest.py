from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for path in ("src/vehicle/differential_drive", "src/planning/differential_planner", "src/control/differential_controller",
             "src/vehicle/vehicle_serial", "src/bringup/agilex_bringup"):
    sys.path.insert(0, str(ROOT / path))
