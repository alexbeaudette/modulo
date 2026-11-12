"""Projection edge cases and independent rollout checks for MPC optimizations."""

import numpy as np
import pytest

from thesis_controllers.core.mpc import PathReference
from thesis_controllers.core.mpc.qp_solver import build_prediction_matrices
from thesis_controllers.core.mpc.segment_manager import closest_point_on_segment


@pytest.mark.parametrize(
    "xy,theta,labels,point,label,expected",
    [
        ([[0, 0], [1, 0], [1, 1]], [0, .2, .4], [1, 1, 1],
         [.5, .25], 1, (.1, .25, [.5, 0], 0)),
        ([[0, 0], [1, 0], [1, 1]], [0, .2, .4], [1, 1, 1],
         [1, 0], 1, (.2, 0, [1, 0], 1)),
        ([[0, 0], [1, 0]], [3.1, -3.1], [1, 1],
         [.5, 1], 1, (-np.pi, 1, [.5, 0], 0)),
        ([[0, 0], [0, 0], [1, 0]], [.3, .4, .5], [1, 1, 1],
         [0, -1], 1, (.3, 1, [0, 0], 0)),
        ([[0, 0], [1, 0], [2, 0], [3, 0]], [0, .1, .2, .3], [1, 2, 1, 1],
         [1, 0], 1, (.2, 1, [2, 0], 2)),
        ([[0, 0], [1, 0], [2, 0]], [.1, .2, .3], [1, 2, 1],
         [1, 0], 1, (.1, np.inf, [0, 0], 0)),
        ([[0, 0]], [.3], [1], [1, 0], 1, (.3, 1, [0, 0], 0)),
        ([[0, 0]], [.3], [1], [1, 0], 2, (0, np.inf, [1, 0], 0)),
    ],
)
def test_projection_preserves_vertices_ties_labels_and_wrapped_headings(
    xy, theta, labels, point, label, expected
):
    xy = np.asarray(xy)
    n = len(xy)
    path = PathReference(
        xy[:, 0], xy[:, 1], theta, np.arange(n), np.zeros(n), np.ones(n), labels
    )
    angle, distance, projected, index = closest_point_on_segment(*point, label, path)
    assert angle == pytest.approx(expected[0], abs=1e-14)
    assert distance == pytest.approx(expected[1], abs=1e-14)
    np.testing.assert_allclose(projected, expected[2], rtol=0, atol=1e-14)
    assert index == expected[3]


@pytest.mark.parametrize("horizon", [1, 40])
@pytest.mark.parametrize("inputs", [1, 2])
def test_condensed_prediction_matches_direct_affine_rollout(horizon, inputs):
    rng = np.random.default_rng(123)
    a = np.eye(4) + .01 * rng.normal(size=(4, 4))
    b = .05 * rng.normal(size=(4, inputs))
    w = .01 * rng.normal(size=4)
    initial = rng.normal(size=4)
    commands = rng.normal(size=(horizon, inputs))
    ax, bu, d = build_prediction_matrices(a, b, w, horizon)
    condensed = (ax @ initial + bu @ commands.ravel() + d).reshape(horizon, 4)
    state = initial.copy()
    for stage, command in enumerate(commands):
        state = a @ state + b @ command + w
        np.testing.assert_allclose(condensed[stage], state, rtol=0, atol=1e-12)
