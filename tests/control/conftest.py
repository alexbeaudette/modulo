"""Exercise the controllers in this checkout rather than stale installed copies."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src/control/truck_mpc",
    "src/control/truck_trailer_mpc",
    "src/sim/agilex_sim",
):
    sys.path.insert(0, str(ROOT / relative))
