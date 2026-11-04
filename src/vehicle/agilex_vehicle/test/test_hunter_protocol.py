import math
import struct

from agilex_vehicle import hunter_protocol as hp

CAL = hp.Calibration()


def legacy_encode(velocity, steering_angle, max_speed_mps=0.6, max_speed_raw=333):
    """The calibrated canbridge's encoding, transcribed for comparison."""
    velocity = max(-max_speed_mps, min(max_speed_mps, velocity))
    speed = min(abs(int(velocity * 1000 / 1.804)), max_speed_raw)
    if velocity < 0:
        speed = -speed
    turn = max(-640, min(640, int(steering_angle * 1000 / 0.657)))
    return bytes([(speed >> 8) & 0xFF, speed & 0xFF, 0, 0, 0, 0, (turn >> 8) & 0xFF, turn & 0xFF])


def test_encoding_matches_legacy_canbridge_within_new_speed_cap():
    legacy_cal = hp.Calibration(wheel_base=0.65)
    for v in (-0.5, -0.31, -0.001, 0.0, 0.123, 0.3, 0.5):
        for d in (-0.5, -0.42, -0.1, 0.0, 0.05, 0.3, 0.42, 0.6):
            assert hp.encode_motion_command(v, d, legacy_cal) == legacy_encode(v, d)


def test_speed_cap_is_half_metre_per_second():
    payload = hp.encode_motion_command(2.0, 0.0, CAL)
    raw = struct.unpack(">h", payload[:2])[0]
    assert raw == CAL.max_speed_raw == int(0.5 * 1000 / 1.804)
    payload = hp.encode_motion_command(-2.0, 0.0, CAL)
    assert struct.unpack(">h", payload[:2])[0] == -CAL.max_speed_raw


def test_directional_speed_limits_preserve_the_faster_direction():
    for forward, reverse in ((.8, .2), (.2, .8)):
        cal = hp.Calibration(max_speed_mps=forward, max_reverse_speed_mps=reverse)
        for command, expected in ((3., forward), (-3., -reverse)):
            speed, _ = hp.decode_motion_state(hp.encode_motion_command(command, 0., cal), cal)
            assert math.isclose(speed, expected, abs_tol=.002)


def test_non_finite_command_is_a_stop():
    payload = hp.encode_motion_command(float("nan"), float("inf"), CAL)
    assert payload == bytes(8)


def test_decode_round_trip():
    payload = hp.encode_motion_command(-0.3, 0.2, CAL)
    speed, steer = hp.decode_motion_state(payload, CAL)
    assert math.isclose(speed, -0.3, abs_tol=0.002)
    assert math.isclose(steer, 0.2, abs_tol=0.001)


def test_system_state_mode_byte():
    assert hp.decode_system_state(bytes([0, hp.MODE_CAN, 0, 0, 0, 0, 0, 0])) == hp.MODE_CAN


def test_heading_rate_uses_calibration_wheelbase():
    # 1.46 m radius turn from the steering calibration drive.
    steer = math.atan(0.65 / 1.46)
    assert math.isclose(hp.heading_rate(0.5, steer, CAL), 0.5 / 1.46, rel_tol=1e-9)


def test_shared_wheelbase_preserves_measured_curvature():
    for raw in (-640, -300, 0, 300, 640):
        reference_curvature = math.tan(raw * 0.657 / 1000) / 0.65
        steer = CAL.steering_from_raw(raw)
        assert math.isclose(math.tan(steer) / 0.65, reference_curvature, abs_tol=1e-12)
        payload = hp.encode_motion_command(0.2, steer, CAL)
        assert abs(struct.unpack(">h", payload[6:])[0] - raw) <= 1
