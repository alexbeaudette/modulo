"""Unit tests for validation path generation."""

from __future__ import annotations

import numpy as np

from validation.path_generation import make_validation_path


def test_sinusoid_path_has_lateral_motion():
    path = make_validation_path("sinusoid", "forward", ds=0.25)
    assert np.ptp(path.y) > 1.0
    assert np.all(path.direction == 1.0)


def test_spline_reverse_path_has_reverse_direction():
    path = make_validation_path("spline", "reverse", ds=0.25)
    assert np.ptp(path.y) > 1.0
    assert np.all(path.direction == -1.0)
