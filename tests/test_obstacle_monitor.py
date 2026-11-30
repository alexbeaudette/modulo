"""Conservative future-path assessment including trailer and observation gaps."""
import pytest

from agilex_bringup.obstacle_layer import Bounds, Obstacle, ObstacleLayer, ObservationFrame
from agilex_bringup.obstacle_monitor import BodySweep, ForecastInterval, assess_obstacles


def snapshot(obstacles=(), coverage=(Bounds(-20, -20, 20, 20),)):
    layer = ObstacleLayer({"external": .3})
    layer.update(ObservationFrame("external", 0, obstacles, coverage), received_at_s=0)
    return layer.snapshot(0)


def forecast():
    return tuple(ForecastInterval(i, i+1, i*.5, (
        BodySweep("truck", Bounds(i*.5, -.5, 1+i*.5, .5)),
        BodySweep("trailer", Bounds(-3+i*.5, -.4, -1+i*.5, .4)),
    )) for i in range(4))


def assess(s, f=None):
    return assess_obstacles(s, forecast() if f is None else f, margin_m=.1, minimum_horizon_s=4.,
                            required_bodies=("truck", "trailer"))


def test_clear_covered_corridor_is_available():
    result = assess(snapshot())
    assert result.available and not result.predicted_conflict
    assert result.obstacle_distance_m is None


def test_crossing_person_is_predicted_before_current_path_is_occupied():
    obj = Obstacle("crossing", Bounds(.5, 1., .8, 1.3), vy=-1.)
    result = assess(snapshot((obj,)))
    assert result.available and result.predicted_conflict
    assert result.obstacle_distance_m is None
    assert "external:crossing:truck" in result.threats


def test_trailer_only_threat_is_not_ignored():
    obj = Obstacle("behind", Bounds(-2.5, -.1, -2., .1))
    result = assess(snapshot((obj,)))
    assert result.obstacle_distance_m == 0
    assert result.threats == ("external:behind:trailer",)


def test_omitting_trailer_for_entire_forecast_cannot_silently_select_solo_mode():
    truck_only = tuple(ForecastInterval(f.start_s, f.end_s, f.distance_m, (f.bodies[0],))
                       for f in forecast())
    result = assess(snapshot(), truck_only)
    assert not result.available and "missing_or_unexpected_body" in result.issues


def test_runtime_can_explicitly_request_solo_bodies():
    truck_only = tuple(ForecastInterval(f.start_s, f.end_s, f.distance_m, (f.bodies[0],))
                       for f in forecast())
    result = assess_obstacles(snapshot(), truck_only, margin_m=.1, minimum_horizon_s=4.,
                              required_bodies=("truck",))
    assert result.available


def test_present_occupancy_blocks_even_if_motion_prediction_moves_actor_away():
    obj = Obstacle("departing", Bounds(1.7, -.1, 1.8, .1), vy=10.)
    result = assess(snapshot((obj,)))
    assert result.obstacle_distance_m == 1.


def test_fast_crossing_between_interval_endpoints_still_intersects_swept_bounds():
    obj = Obstacle("fast", Bounds(.5, 2., .8, 2.2), vy=-5.)
    assert assess(snapshot((obj,))).predicted_conflict


def test_nominal_fov_or_uncovered_trailer_is_not_clearance():
    result = assess(snapshot(coverage=(Bounds(-.5, -1, 10, 1),)))
    assert not result.available and "unobserved_corridor" in result.issues


def test_missing_source_and_empty_forecast_hold():
    layer = ObstacleLayer({"external": .3})
    assert not assess(layer.snapshot(0)).available
    assert not assess(snapshot(), ()).available


@pytest.mark.parametrize("bad", [
    lambda f: f[1:],
    lambda f: f[:2]+f[3:],
    lambda f: f[:1]+(ForecastInterval(1, 2, .5, (f[1].bodies[0],)),)+f[2:],
    lambda f: f[:2],
    lambda f: f[:2]+(ForecastInterval(2, 3, .1, f[2].bodies),)+f[3:],
])
def test_incomplete_gapped_body_dropping_or_backwards_forecast_holds(bad):
    assert not assess(snapshot(), bad(forecast())).available


def test_negative_time_or_empty_body_forecast_is_rejected():
    with pytest.raises(ValueError):
        ForecastInterval(-1, 1, 0, ())
    with pytest.raises(ValueError):
        ForecastInterval(0, 1, 0, ())
