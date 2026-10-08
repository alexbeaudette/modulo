"""Test path helpers for FourStateMPC."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from validation.path_generation import make_validation_path


def straight_path(direction: str = "forward"):
    """Return a simple straight validation path."""
    return make_validation_path("line", direction, ds=0.25)
