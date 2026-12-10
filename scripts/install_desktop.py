#!/usr/bin/env python3
"""Install modulo's desktop launcher without requiring a sourced ROS environment."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/gui/agilex_app"))

from agilex_app.desktop import main


if __name__ == "__main__":
    main()
