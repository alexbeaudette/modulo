"""Lab sender and app protocol: empty, stale and invalid are different states."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/gui/agilex_app"))
from agilex_app.human_presence import Presence, decode_response, endpoint_url  # noqa: E402

spec = importlib.util.spec_from_file_location("lab_human_presence", ROOT / "scripts/lab_human_presence.py")
sender = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sender)


def batch(stamp=10., people=((1., 2.),), frame="ground_aligned_3"):
    objects = [NS(object=NS(semantic=NS(type=6), state=NS(pose_covariance=NS(
        pose=NS(position=NS(x=x, y=y)))))) for x, y in people]
    return NS(header=NS(frame_id=frame, stamp=NS(to_sec=lambda: stamp)), feature_objects=objects)


def decode(state, now=100.1, started=200.):
    return decode_response(json.dumps(state.snapshot("nonce", now)).encode(), "nonce", started)


def test_person_empty_silence_and_recovery():
    state = sender.DetectionState("ground_aligned_3")
    assert decode(state).display(200.1)[0] == "Data unavailable"
    assert state.observe(batch(), 10.05, 100.)
    assert decode(state).display(200.1)[0] == "Person detected"
    assert state.observe(batch(10.1, ()), 10.15, 100.1)
    assert decode(state, 100.2).display(200.1)[0] == "No person detected"
    # The HTTP server can still answer while detections have stopped.
    assert decode(state, 100.8).display(200.1)[0] == "Data unavailable"
    assert state.observe(batch(11.), 11.05, 101.)
    assert decode(state, 101.1).display(200.1)[0] == "Person detected"


@pytest.mark.parametrize('tracked', [False, True])
@pytest.mark.parametrize('object_type', [0, 1, 2, 3, 4, 5, 7, 255])
def test_nonperson_semantic_types_are_ignored(tracked, object_type):
    state = sender.DetectionState('ground_aligned_3')
    message = batch(people=((0., 0.),))
    message.feature_objects[0].object.semantic.type = object_type
    if tracked:
        message.objects = [item.object for item in message.feature_objects]
        del message.feature_objects
    assert state.observe(message, 10.05, 100.)
    result = state.snapshot('nonce', 100.1)
    assert result['human_present'] is False
    assert result['pedestrian_count'] == 0 and result['pedestrians'] == []


@pytest.mark.parametrize('tracked', [False, True])
def test_mixed_objects_forward_only_person_then_clear_when_only_other_types_remain(tracked):
    state = sender.DetectionState('ground_aligned_3')

    def mixed(stamp):
        message = batch(stamp, ((1., 2.), (3., 4.), (5., 6.)))
        for item, label in zip(message.feature_objects, (0, 6, 1)):
            item.object.semantic.type = label
        if tracked:
            message.objects = [item.object for item in message.feature_objects]
            del message.feature_objects
        return message

    message = mixed(10.)
    assert state.observe(message, 10.05, 100.)
    result = state.snapshot('nonce', 100.1)
    assert result['human_present'] is True
    assert result['pedestrian_count'] == 1 and result['pedestrians'] == [dict(x=3., y=4.)]
    message = mixed(10.1)
    objects = message.objects if tracked else [item.object for item in message.feature_objects]
    objects[1].semantic.type = 0
    assert state.observe(message, 10.15, 100.1)
    result = state.snapshot('nonce', 100.2)
    assert result['human_present'] is False and result['pedestrians'] == []


def test_scope_is_explicit_and_roi_uses_the_configured_frame():
    state = sender.DetectionState("ground_aligned_3", (0., 0., 2., 3.))
    state.observe(batch(people=((10., 2.),)), 10.05, 100.)
    assert decode(state).scope == "roi"
    assert decode(state).human_present is False
    state.observe(batch(10.1, ((2., 3.),)), 10.15, 100.1)
    assert decode(state, 100.2).human_present is True
    assert not state.observe(batch(10.2, frame="mec_1"), 10.25, 100.2)
    assert decode(state, 100.2).human_present is None


@pytest.mark.parametrize("stamp,ros_now", [(10., 12.), (12., 10.), (0., 0.), (float("nan"), 10.)])
def test_source_header_health(stamp, ros_now):
    state = sender.DetectionState("ground_aligned_3")
    assert not state.observe(batch(stamp), ros_now, 100.)
    assert decode(state).human_present is None


def test_duplicate_headers_cannot_refresh_health():
    state = sender.DetectionState("ground_aligned_3")
    state.observe(batch(), 10.05, 100.)
    assert not state.observe(batch(), 10.1, 100.1)
    assert decode(state).human_present is None
    assert state.sequence == 1


def test_nonfinite_person_and_malformed_message_invalidate_previous_result():
    state = sender.DetectionState("ground_aligned_3")
    state.observe(batch(), 10.05, 100.)
    assert not state.observe(batch(10.1, ((float("nan"), 2.),)), 10.15, 100.1)
    assert decode(state).human_present is None
    assert not state.observe(NS(), 10.2, 100.2)


def test_expiration_counts_network_delay_and_local_silence():
    state = sender.DetectionState("ground_aligned_3")
    state.observe(batch(), 10.05, 100.)
    status = decode(state)
    assert status.display(200.1)[0] == "Person detected"
    assert status.display(200.36)[0] == "Data unavailable"
    assert decode(state).display(201.)[0] == "Data unavailable"


@pytest.mark.parametrize("field,value", [
    ("schema", "wrong"), ("request_id", "old"), ("source", "node1"),
    ("human_present", "false"), ("source_age_s", -1), ("source_age_s", None),
    ("batch_age_s", float("nan")), ("batch_age_s", True),
    ("sequence", True), ("scope", "unknown"), ("session_id", ""),
])
def test_malformed_and_cached_responses_are_rejected(field, value):
    state = sender.DetectionState("ground_aligned_3")
    state.observe(batch(), 10.05, 100.)
    payload = state.snapshot("nonce", 100.1)
    payload[field] = value
    with pytest.raises(ValueError):
        decode_response(json.dumps(payload).encode(), "nonce", 200.)


@pytest.mark.parametrize("address", ["", "http://", "file:///etc/passwd", "https://host", "http://user:pass@host",
                                    "http://host/wrong", "http://host?x=1", "http://host:99999", "http://host:0"])
def test_invalid_endpoints(address):
    with pytest.raises(ValueError):
        endpoint_url(address)


def test_endpoint_and_disconnected_status():
    assert endpoint_url("192.168.50.84") == "http://192.168.50.84:8765/human-presence"
    assert endpoint_url("http://host:8080/") == "http://host:8080/human-presence"
    assert Presence().display()[0] == "Data unavailable"


def test_positions_keep_source_frame_roi_and_expire_with_status():
    state = sender.DetectionState("ground_aligned_3", (0., 0., 3., 3.))
    state.observe(batch(people=((1., 2.), (2., 3.), (10., 2.))), 10.05, 100.)
    status = decode(state)
    assert status.frame_id == "ground_aligned_3"
    assert status.positions(200.1) == ((1., 2.), (2., 3.))
    assert status.positions(200.36) is None
    assert state.snapshot("nonce", 101.)["pedestrians"] is None
    state.observe(batch(10.1, ()), 10.15, 100.1)
    assert decode(state, 100.2).positions(200.1) == ()


@pytest.mark.parametrize("field,value", [
    ("pedestrians", None), ("pedestrians", [{"x": True, "y": 1}]),
    ("pedestrians", [{"x": 1, "y": float("inf")}]),
    ("pedestrians", [{}]), ("pedestrians", [1]),
    ("pedestrian_count", 2), ("pedestrian_count", True),
    ("human_present", False), ("frame_id", ""), ("frame_id", []),
])
def test_malformed_spatial_payload_is_rejected(field, value):
    state = sender.DetectionState("ground_aligned_3")
    state.observe(batch(), 10.05, 100.)
    payload = state.snapshot("nonce", 100.1)
    payload[field] = value
    with pytest.raises(ValueError):
        decode_response(json.dumps(payload).encode(), "nonce", 200.)


def test_old_boolean_helper_remains_compatible_without_inventing_positions():
    state = sender.DetectionState("ground_aligned_3")
    state.observe(batch(), 10.05, 100.)
    payload = state.snapshot("nonce", 100.1)
    del payload["pedestrians"]
    status = decode_response(json.dumps(payload).encode(), "nonce", 200.)
    assert status.display(200.1)[0] == "Person detected"
    assert status.positions(200.1) is None


def test_real_http_round_trip_and_detection_dropout():
    import threading
    import time
    from agilex_app.human_presence import fetch_status

    state = sender.DetectionState("ground_aligned_3")
    state.observe(batch(), 10.01, time.monotonic())
    server = sender.ThreadingHTTPServer(("127.0.0.1", 0), sender.make_handler(state))
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.02), daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}/human-presence"
    try:
        from http.client import HTTPConnection
        connection = HTTPConnection('127.0.0.1', server.server_port, timeout=1.)
        try:
            for nonce in ('first', 'second'):
                connection.request('GET', '/human-presence?request_id='+nonce)
                response = connection.getresponse()
                assert response.version == 11 and not response.will_close
                assert json.loads(response.read())['request_id'] == nonce
                if nonce == 'first':
                    socket = connection.sock
                else:
                    assert connection.sock is socket
        finally:
            connection.close()
        status = fetch_status(endpoint)
        assert status.display()[0] == "Person detected"
        assert status.positions() == ((1., 2.),)
        state.invalidate()
        assert fetch_status(endpoint).display()[0] == "Data unavailable"
        state.observe(batch(10.1, ()), 10.11, time.monotonic())
        assert fetch_status(endpoint).display()[0] == "No person detected"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.)
