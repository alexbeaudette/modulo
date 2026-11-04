"""Airy projection uses DIFOP corrections in hundredths of a degree."""

from math import cos, radians, sin

import numpy as np
import pytest

from airy_lidar.airy_decoder import AiryDecoder, BLOCK_COUNT, BLOCK_SIZE, MSOP_HEADER_SIZE, PACKET_SIZE


def test_horizontal_difop_calibration_has_the_sdk_angle_units():
    decoder = AiryDecoder()
    decoder.vert_angles = np.zeros(96, dtype=np.float32)
    decoder.horiz_angles = np.zeros(96, dtype=np.float32)
    decoder.horiz_angles[0] = 30.  # degrees from the parsed DIFOP packet
    packet = bytearray(PACKET_SIZE)
    packet[:4] = b"\x55\xaa\x05\x5a"
    packet[32] = 1  # 48 channels
    for index in range(BLOCK_COUNT):
        offset = MSOP_HEADER_SIZE + index * BLOCK_SIZE
        packet[offset:offset+2] = b"\xff\xee"
        packet[offset+2:offset+4] = (index * 40).to_bytes(2, "big")
        packet[offset+4:offset+6] = (400).to_bytes(2, "big")  # 2.00 m
    first = list(decoder.decode_msop(bytes(packet)))[0][1][0]
    lens = np.hypot(.0108, .00375)
    assert first["x"] == pytest.approx(2 * cos(radians(30)) + lens, abs=1e-6)
    assert first["y"] == pytest.approx(-2 * sin(radians(30)), abs=1e-6)


def test_legacy_cloud_reprojection_recovers_corrected_packet_coordinates(tmp_path):
    import json
    from airy_reprojection import AiryLegacyReprojection

    vertical = np.linspace(-.53, 88.04, 96)
    horizontal = np.linspace(-8.7, 69.04, 96)
    calibration = tmp_path / "airy_angles.json"
    calibration.write_text(json.dumps(dict(vertical_angle_deg=vertical.tolist(),
                                           horizontal_angle_deg=horizontal.tolist(),
                                           legacy_horizontal_scale=.01, corrected_horizontal_scale=1.)))
    lens = np.hypot(.0108, .00375)
    source, expected = [], []
    for channel, azimuth, distance in ((0, 10., 2.), (32, 90., 4.), (95, 240., 6.)):
        vert = radians(vertical[channel])
        raw = radians(azimuth)
        def project(correction):
            angle = raw + radians(correction)
            return (distance * cos(vert) * cos(angle) + lens * cos(raw),
                    -distance * cos(vert) * sin(angle) - lens * sin(raw),
                    distance * sin(vert) + .06056)
        source.append(project(horizontal[channel] * .01))
        expected.append(project(horizontal[channel]))
    np.testing.assert_allclose(AiryLegacyReprojection(calibration)(source), expected, atol=2e-6)
