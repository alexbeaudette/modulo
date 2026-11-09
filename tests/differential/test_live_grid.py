"""Live planning evidence preserves visibility, blind zones and saved artifacts."""
import numpy as np
from differential_planner.grid import Grid
from differential_planner.live_grid import LiveGrid


def test_repeated_real_rays_clear_old_obstacle_but_not_occluded_space():
    saved = np.ones((30, 60), bool)
    grid = Grid(saved.copy(), .1, (-1., -1., 0.))
    live = LiveGrid(grid)
    sensor, endpoints = np.array([0., 0.]), np.array([[3., 0.]])
    old, wall, beyond = grid.cell((1., 0.)), grid.cell((3., 0.)), grid.cell((4., 0.))
    live.observe(sensor, endpoints, [True])
    assert not grid.free((1., 0.))  # A single scan cannot erase a saved obstacle.
    for _ in range(5):
        live.observe(sensor, endpoints, [True])
    assert grid.free((1., 0.))
    assert not grid.free((3., 0.)) and not grid.free((4., 0.))
    assert live.changes()[old[1], old[0]] == 0
    assert live.changes()[wall[1], wall[0]] == live.changes()[beyond[1], beyond[0]] == -1
    assert saved.all()  # Only the session's working copy changes.
    live.reset()
    np.testing.assert_array_equal(grid.blocked, saved)
    assert np.all(live.changes() == -1)


def test_new_obstacles_block_after_repeated_hits_and_empty_scans_do_not_clear():
    grid = Grid(np.zeros((30, 60), bool), .1, (-1., -1., 0.))
    live = LiveGrid(grid)
    for _ in range(2):
        live.observe(np.array([0., 0.]), np.array([[2., 0.]]), [True])
    assert not grid.free((2., 0.))
    for _ in range(10):
        live.observe(np.array([0., 0.]), np.empty((0, 2)), [])
    assert not grid.free((2., 0.))


def test_filtered_floor_or_self_return_still_occludes_more_distant_returns():
    grid = Grid(np.ones((30, 60), bool), .1, (-1., -1., 0.))
    live = LiveGrid(grid)
    for _ in range(8):
        live.observe(np.array([0., 0.]), np.array([[1., 0.], [3., 0.]]), [False, True])
    assert grid.free((.5, 0.))
    assert not grid.free((1.5, 0.))
    assert not grid.free((3., 0.))


def test_blind_zone_and_out_of_range_space_cannot_be_cleared():
    grid = Grid(np.ones((30, 120), bool), .1, (-1., -1., 0.))
    live = LiveGrid(grid, max_range=3.)
    for _ in range(8):
        live.observe(np.array([0., 0.]), np.array([[.2, 0.], [2., 0.], [8., 1.]]), [False, True, True])
    assert not grid.free((.1, 0.))
    assert not grid.free((1., 0.))  # A near return hides the farther one.
    assert not grid.free((4., .5))
