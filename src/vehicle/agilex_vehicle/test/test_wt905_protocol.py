import math

from agilex_vehicle import wt905_protocol as wt


def test_parser_decodes_and_resyncs():
    accel = wt.make_packet(wt.TYPE_ACCEL, (0, 0, 2048, 0))  # +1 g on z
    gyro = wt.make_packet(wt.TYPE_GYRO, (0, 0, 1638, 0))  # ~100 deg/s on z
    angle = wt.make_packet(wt.TYPE_ANGLE, (0, 0, 16384, 0))  # yaw 90 deg
    corrupt = bytearray(gyro)
    corrupt[5] ^= 0xFF
    stream = b"\x00\x55\x12" + accel + bytes(corrupt) + gyro + angle
    parser = wt.PacketParser()
    packets = parser.feed(stream[:7]) + parser.feed(stream[7:])
    assert packets == [accel, gyro, angle]

    sample = wt.ImuSample()
    for packet in packets:
        wt.apply_packet(packet, sample)
    assert math.isclose(sample.accel[2], wt.GRAVITY, rel_tol=1e-6)
    assert math.isclose(sample.gyro[2], math.radians(1638 / 32768 * 2000), rel_tol=1e-9)
    assert math.isclose(sample.euler[2], math.pi / 2, rel_tol=1e-9)


def test_euler_to_quaternion_yaw():
    x, y, z, w = wt.euler_to_quaternion(0.0, 0.0, math.pi / 2)
    assert math.isclose(z, math.sqrt(0.5)) and math.isclose(w, math.sqrt(0.5))
    assert abs(x) < 1e-12 and abs(y) < 1e-12
