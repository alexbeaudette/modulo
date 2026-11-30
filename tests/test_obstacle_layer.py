"""Source freshness, visibility and occupancy retention without ROS."""
from math import pi

import pytest

from agilex_bringup.obstacle_layer import (
    Bounds, GridSpec, Obstacle, ObstacleLayer, ObservationFrame, overlay_grid,
)


VIEW = (Bounds(-10, -10, 10, 10),)


def frame(source="external", stamp=0., obstacles=(), coverage=VIEW):
    return ObservationFrame(source, stamp, obstacles, coverage)


def test_fresh_empty_frame_is_different_from_missing_or_stale_source():
    layer = ObstacleLayer({"external": .3})
    assert layer.snapshot(0).issues == ("missing:external",)
    layer.update(frame(), received_at_s=0)
    assert layer.snapshot(.2).available
    assert layer.snapshot(.31).issues == ("stale:external",)


def test_source_union_cannot_erase_another_sources_obstacle():
    layer = ObstacleLayer({"external": 1., "lidar": 1.})
    box = Obstacle("same-id", Bounds(1, 1, 2, 2))
    layer.update(frame(obstacles=(box,)), received_at_s=0)
    layer.update(frame("lidar", obstacles=(box,)), received_at_s=0)
    assert len(layer.snapshot(0).obstacles) == 2
    layer.update(frame(stamp=.1), received_at_s=.1)
    snapshot = layer.snapshot(.1)
    assert [(o.source, o.obstacle.id) for o in snapshot.obstacles] == [("lidar", "same-id")]
    assert snapshot.available


def test_detection_loss_outside_verified_coverage_latches_until_reobserved_or_cleared():
    layer = ObstacleLayer({"external": 1.})
    obj = Obstacle("person", Bounds(1, 1, 2, 2), vx=1)
    layer.update(frame(obstacles=(obj,)), received_at_s=0)
    layer.update(frame(stamp=.1, coverage=(Bounds(-3, -3, 0, 0),)), received_at_s=.1)
    assert layer.snapshot(.1).issues == ("unresolved:external:person",)
    layer.update(frame(stamp=.2, coverage=()), received_at_s=.2)
    assert len(layer.snapshot(.2).obstacles) == 1
    layer.update(frame(stamp=.3), received_at_s=.3)
    assert layer.snapshot(.3).available
    assert not layer.snapshot(.3).obstacles


def test_reappearing_id_resolves_loss_without_resetting_other_tracks():
    layer = ObstacleLayer({"external": 1.})
    obj = Obstacle("person", Bounds(1, 1, 2, 2))
    layer.update(frame(obstacles=(obj,)), received_at_s=0)
    layer.update(frame(stamp=.1, coverage=()), received_at_s=.1)
    layer.update(frame(stamp=.2, obstacles=(obj,)), received_at_s=.2)
    assert layer.snapshot(.2).available


def test_rejected_frame_cannot_refresh_heartbeat_or_overwrite_obstacle():
    layer = ObstacleLayer({"external": .3})
    obj = Obstacle("person", Bounds(1, 1, 2, 2))
    layer.update(frame(obstacles=(obj,)), received_at_s=0)
    for bad, received in [(frame(), .1), (frame(stamp=.2), .1), (frame(stamp=.01), .4)]:
        with pytest.raises(ValueError):
            layer.update(bad, received_at_s=received)
    assert layer.revision == 1
    assert layer.snapshot(.4).issues == ("stale:external",)
    assert len(layer.snapshot(.4).obstacles) == 1


def test_delayed_frames_do_not_extend_acquisition_freshness():
    layer = ObstacleLayer({"external": .3})
    layer.update(frame(stamp=0), received_at_s=.2)
    assert not layer.snapshot(.31).available


def test_clock_reversal_is_rejected_for_snapshot_and_receipt():
    layer = ObstacleLayer({"external": 1.})
    layer.snapshot(1.)
    with pytest.raises(ValueError):
        layer.snapshot(.9)
    with pytest.raises(ValueError):
        layer.update(frame(stamp=.8), received_at_s=.9)


def test_motion_and_uncertainty_use_acquisition_age():
    layer = ObstacleLayer({"external": 1.})
    obj = Obstacle("person", Bounds(0, 0, 1, 1), vx=2, vy=-1,
                   uncertainty_m=.1, uncertainty_rate_mps=.2)
    layer.update(frame(obstacles=(obj,)), received_at_s=.1)
    box = layer.snapshot(.5).obstacles[0].at(.5)
    assert box == Bounds(.8, -.7, 2.2, .7)


def test_overlay_preserves_static_unknown_and_static_input_on_clearance():
    layer = ObstacleLayer({"external": 1.})
    obj = Obstacle("person", Bounds(1.1, 1.1, 1.9, 1.9))
    layer.update(frame(obstacles=(obj,)), received_at_s=0)
    grid = GridSpec(4, 4, 1., 0., 0.)
    static = [-1, 100, 0, 0] + [0]*12
    combined = overlay_grid(static, grid, layer.snapshot(0))
    assert combined[0] == -1 and combined[1] == 100 and combined[5] == 100
    assert static[5] == 0
    layer.update(frame(stamp=.1), received_at_s=.1)
    assert overlay_grid(static, grid, layer.snapshot(.1)) == tuple(static)


def test_rotated_grid_negative_coordinates_and_out_of_bounds_clipping():
    layer = ObstacleLayer({"external": 1.})
    obj = Obstacle("person", Bounds(-1.9, -1.9, -1.1, -1.1))
    layer.update(frame(obstacles=(obj,)), received_at_s=0)
    grid = GridSpec(3, 3, 1., 0., -3., pi/2)
    combined = overlay_grid([0]*9, grid, layer.snapshot(0))
    assert combined[4] == 100
    grid = GridSpec(3, 3, 1., 100., 100.)
    assert overlay_grid([0]*9, grid, layer.snapshot(0)) == (0,)*9


@pytest.mark.parametrize("call", [
    lambda: Bounds(0, 0, 0, 1), lambda: Bounds(0, 0, float("nan"), 1),
    lambda: Obstacle("", Bounds(0, 0, 1, 1)),
    lambda: Obstacle("x", Bounds(0, 0, 1, 1), vx=float("inf")),
    lambda: ObstacleLayer({}), lambda: ObstacleLayer({"x": 0}),
    lambda: ObstacleLayer({"x": True}),
    lambda: ObservationFrame("x", 0, (), VIEW, frame_id="base_link"),
    lambda: ObservationFrame("x", 0, [], VIEW),
    lambda: GridSpec(True, 3, 1, 0, 0), lambda: GridSpec(3, 3, 0, 0, 0),
])
def test_invalid_sensor_and_grid_inputs(call):
    with pytest.raises(ValueError):
        call()
