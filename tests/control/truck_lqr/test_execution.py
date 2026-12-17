import numpy as np
import pytest
from agilex_sim.model import ModelParams, TruckTrailerModel
from truck_lqr import PathFollower, TruckLQR
from truck_lqr.reference import truck_rows


def path(direction=1, curved=False):
    s = np.linspace(0, 3, 61)
    return np.column_stack(
        [
            direction * 5 * np.sin(s / 5) if curved else direction * s,
            5 * (1 - np.cos(s / 5)) if curved else s * 0,
            direction * s / 5 if curved else s * 0,
            np.full_like(s, direction * 0.3),
        ]
    )


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("curved", [False, True])
def test_delayed_velocity_plant_tracks_and_holds_endpoint(direction, curved):
    backend = TruckLQR()
    follower = PathFollower(backend)
    points = path(direction, curved)
    rows = truck_rows(points, backend.config)
    follower.set_path(rows)
    model = TruckTrailerModel(ModelParams(trailer_enabled=False))
    errors = []
    for _ in range(1000):
        s = model.state
        speed, steering = follower.step([s.x, s.y, s.yaw, s.yaw, s.velocity], s.steer)
        assert abs(speed) <= 0.5
        assert speed * direction >= 0
        assert abs(steering) <= backend.config.max_steering
        assert abs(steering - s.steer) <= 1.18 * 0.05 + 1e-12
        model.command(speed, steering)
        model.advance(0.05)
        errors.append(min(np.linalg.norm(points[:, :2] - [s.x, s.y], axis=1)))
        if follower.finished:
            break
    assert follower.finished
    assert max(errors) < 0.1
    assert np.linalg.norm(points[-1, :2] - [s.x, s.y]) < 0.065
    assert abs(s.velocity) < 0.03
    follower.set_path(rows.copy())
    assert follower.step([s.x, s.y, s.yaw, s.yaw, s.velocity], s.steer)[0] == 0


def test_cusp_waits_for_measured_stop_and_rate_limits_new_leg_presteering():
    backend = TruckLQR()
    follower = PathFollower(backend)
    points = np.array(
        [
            [0, 0, 0, 0.2, 0.1, 1],
            [1, 0, 0, 0, 0.1, 1],
            [0.9, 0, 0, -0.2, -0.2, -1],
            [0, 0, 0, 0, -0.2, -1],
        ]
    )
    follower.set_path(truck_rows(points, backend.config))
    assert follower.step([1, 0, 0, 0, 0.2], 0.1)[0] == 0
    assert follower.index == 0
    assert follower.step([1, 0, 0, 0, 0], 0.1)[0] == 0
    assert follower.index == 1
    speed, steer = follower.step([1, 0, 0, 0, 0], 0.1)
    assert speed == 0
    assert abs(steer - 0.1) <= 1.18 * 0.05 + 1e-12
    assert steer < 0.1


@pytest.mark.parametrize(
    "points",
    [
        [[0, 0, 0, 0.3], [1, 0, 0, -0.3]],
        [[0, 0, 0, 0.6], [1, 0, 0, 0.6]],
        [[0, 0, 0, 0.3], [float("nan"), 0, 0, 0.3]],
        [[0, 0, 0, 0.3], [0, 0, 0, 0.3]],
    ],
)
def test_invalid_replacement_cancels_previous_reference(points):
    backend = TruckLQR()
    follower = PathFollower(backend)
    follower.set_path(truck_rows(path(), backend.config))
    with pytest.raises(ValueError):
        follower.set_path(truck_rows(points, backend.config))
    assert follower.step([0, 0, 0, 0, 0], 0)[0] == 0


def test_slowdown_and_reset_preserve_measured_steering_continuity():
    backend = TruckLQR()
    follower = PathFollower(backend)
    follower.set_path(truck_rows(path(), backend.config))
    # Large lateral errors command standstill presteering, then governed speed.
    speed, steering = follower.step([0, 0.5, 0, 0, 0], 0.2)
    assert speed == 0
    assert abs(steering - 0.2) <= 1.18 * 0.05
    follower.reset()
    assert follower.step([0, 0.5, 0, 0, 0.2], 0.2) == (0.0, 0.2)


@pytest.mark.parametrize("direction", [-1, 1])
def test_nonzero_offset_recovers_with_delayed_actuation(direction):
    backend = TruckLQR()
    follower = PathFollower(backend)
    points = path(direction)
    follower.set_path(truck_rows(points, backend.config))
    model = TruckTrailerModel(ModelParams(trailer_enabled=False))
    model.reset(y=0.2)
    for _ in range(1000):
        s = model.state
        speed, steering = follower.step([s.x, s.y, s.yaw, s.yaw, s.velocity], s.steer)
        model.command(speed, steering)
        model.advance(0.05)
        if follower.finished:
            break
    assert follower.finished
    assert abs(s.y) < 0.05


def test_complete_forward_reverse_mission_waits_at_cusp():
    backend = TruckLQR()
    follower = PathFollower(backend)
    points = np.array([[0, 0, 0, 0.3], [1, 0, 0, 0], [0, 0, 0, -0.3]])
    follower.set_path(truck_rows(points, backend.config))
    model = TruckTrailerModel(ModelParams(trailer_enabled=False))
    observed_reverse = False
    old_index = 0
    for _ in range(1000):
        s = model.state
        speed, steering = follower.step([s.x, s.y, s.yaw, s.yaw, s.velocity], s.steer)
        if follower.index != old_index:
            assert abs(s.velocity) <= follower.stopped_speed
            assert speed == 0
            old_index = follower.index
        observed_reverse |= speed < 0
        model.command(speed, steering)
        model.advance(0.05)
        if follower.finished:
            break
    assert follower.finished and observed_reverse
    assert np.linalg.norm([s.x, s.y]) < 0.065


def test_reference_station_uses_backend_tracking_point_speed():
    class HalfSpeedTruck(TruckLQR):
        def station_speed(self, row, speed):
            return 0.5 * abs(speed)

    backend = HalfSpeedTruck()
    follower = PathFollower(backend)
    follower.set_path(truck_rows(path(), backend.config))
    follower.step([0, 0, 0, 0, 0], 0)
    assert follower.reference_station == pytest.approx(0.5 * 0.3 * 0.05)


def test_virtual_reference_at_endpoint_still_allows_lagging_vehicle_to_close():
    backend = TruckLQR()
    follower = PathFollower(backend)
    follower.set_path(truck_rows(path(), backend.config))
    follower.step([2.8, 0, 0, 0, 0], 0)
    follower.reference_station = 3.0
    assert follower.step([2.8, 0, 0, 0, 0], 0)[0] > 0


@pytest.mark.parametrize(
    "state,steering",
    [([0, 0, 0, 0, float("nan")], 0), ([0, float("nan"), 0, 0, 0], 0), ([0, 0, 0, 0, 0], 0.6)],
)
def test_invalid_measurements_rejected(state, steering):
    with pytest.raises(ValueError):
        PathFollower(TruckLQR()).step(state, steering)


def test_excessive_measured_speed_holds_zero_across_reset_until_rest():
    follower = PathFollower(TruckLQR())
    follower.set_path(truck_rows(path(), follower.config))
    assert follower.step([0, 0, 0, 0, 0], 0)[0] > 0
    assert follower.step([0, 0, 0, 0, 0.6], 0.1) == (0.0, 0.1)
    assert follower.status == "overspeed_stop"
    follower.reset()
    assert follower.step([0, 0, 0, 0, 0.1], 0)[0] == 0
    assert follower.status == "overspeed_stop"
    assert follower.step([0, 0, 0, 0, 0], 0)[0] > 0
