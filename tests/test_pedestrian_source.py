"""HTTP runtime observation health without Qt, ROS or motion."""
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from agilex_bringup.pedestrian_source import (
    HttpPedestrianSource, PedestrianDecoder, endpoint_url, estimate_person_bounds,
)


@pytest.fixture
def alignment(tmp_path):
    path = tmp_path / "alignment.json"
    path.write_text(json.dumps(dict(schema="agilex.pedestrian_alignment.v1", target_frame="map",
                                   map_name="generated/current", source_frame="ground_aligned_3",
                                   x=10., y=20., yaw=math.pi/2, rmse_m=.1, max_error_m=.2)))
    return path


def payload(**updates):
    data = dict(schema="agilex.human_presence.v1", request_id="nonce", source="node3",
                session_id="a", sequence=1, scope="full_scene", frame_id="ground_aligned_3",
                human_present=True, pedestrians=[dict(x=1., y=2.)], pedestrian_count=1,
                batch_age_s=.05, source_age_s=.1, source_stamp_s=10.,
                acquisition_age_s=None, coverage_verified=False)
    data.update(updates)
    return json.dumps(data).encode()


def decode(decoder, **updates):
    return decoder.decode(payload(**updates), "nonce", 100., 100.1)


def test_map_transform_and_unknown_clearance(alignment):
    d = PedestrianDecoder(alignment, "generated/current")
    result = decode(d)
    assert result.available and result.fresh
    assert result.xy[0] == pytest.approx((8., 21.))
    assert result.map_id == "generated/current" and result.alignment_sha256
    assert not result.qualified_clear and result.acquisition_age_s is None
    empty = decode(d, sequence=2, source_stamp_s=10.1, human_present=False,
                   pedestrians=[], pedestrian_count=0)
    assert empty.available and empty.xy == () and not empty.qualified_clear


@pytest.mark.parametrize("change", [dict(request_id="cached"), dict(frame_id="map"),
    dict(source="node1"), dict(human_present=None), dict(source_age_s=None),
    dict(batch_age_s=-1), dict(sequence=True), dict(source_stamp_s=0),
    dict(pedestrians=[dict(x=True, y=2)]), dict(pedestrian_count=0),
    dict(pedestrians=[dict(x=float("nan"), y=2)]), dict(scope="unknown")])
def test_malformed_response_invalidates_previous(alignment, change):
    d = PedestrianDecoder(alignment, "generated/current")
    assert decode(d).available
    assert not decode(d, **change).available


def test_age_includes_request_duration_and_duplicate_does_not_refresh(alignment):
    d = PedestrianDecoder(alignment, "generated/current")
    first = decode(d)
    assert first.expires_at == pytest.approx(100.4)
    repeated = d.decode(payload(), "nonce", 100.2, 100.3)
    assert repeated.expires_at == first.expires_at
    assert not repeated.at(100.4).available
    assert not d.decode(payload(), "nonce", 100.5, 100.6).available
    d.reset()
    assert not d.decode(payload(), "nonce", 100., 100.5).available


@pytest.mark.parametrize("change", [dict(session_id="new", sequence=2, source_stamp_s=11),
    dict(sequence=0), dict(pedestrians=[dict(x=3., y=4.)]),
    dict(sequence=2, source_stamp_s=9.)])
def test_restart_or_reorder_quarantines_until_explicit_reset(alignment, change):
    d = PedestrianDecoder(alignment, "generated/current")
    assert decode(d).available
    assert not decode(d, **change).available
    assert not decode(d, sequence=3, source_stamp_s=12).available
    d.reset()
    assert decode(d, session_id="new", sequence=3, source_stamp_s=12).available


def test_wrong_map_and_changed_calibration(alignment):
    with pytest.raises(ValueError, match="selected map"):
        PedestrianDecoder(alignment, "old_map")
    d = PedestrianDecoder(alignment, "generated/current")
    assert decode(d).available
    alignment.write_text(alignment.read_text() + " ")
    assert decode(d).reason == "alignment_changed"


def test_invalid_json_size_and_time(alignment):
    d = PedestrianDecoder(alignment, "generated/current")
    for raw, start, now in [(b"not-json", 1, 1.1), (b" "*16385, 1, 1.1),
                             (payload(), 1, .5), (payload(), True, 1.1)]:
        assert not d.decode(raw, "nonce", start, now).available


def test_endpoint_and_idle_worker_read_is_nonblocking(alignment):
    assert endpoint_url("lab") == "http://lab:8765/human-presence"
    for bad in ("", "https://lab", "http://lab/other", "http://user:pass@lab"):
        with pytest.raises(ValueError):
            endpoint_url(bad)
    source = HttpPedestrianSource("lab", alignment, "generated/current")
    assert not source.snapshot(100).available
    source.close()
    assert source.snapshot(100).reason == "source_closed"


def extent(points, **overrides):
    settings = dict(fallback_radius_m=.3, association_radius_m=1., padding_m=.1,
                    minimum_points=2, min_z_m=.2, max_z_m=2.)
    settings.update(overrides)
    return estimate_person_bounds((1., 2.), points, **settings)


def test_extent_retains_fallback_for_sparse_or_no_association():
    fallback = extent([])
    assert extent([(1.8, 2., 1.)]) == fallback
    assert extent([(10., 2., 1.), (1.8, 2., 0.), (1.8, 2., 3.),
                   (float("nan"), 2., 1.)]) == fallback


def test_extent_can_only_grow_even_for_nearby_wall():
    box = extent([(1.8, 2.1, 1.), (.3, 2., 1.)])
    assert box.xmin == pytest.approx(.2) and box.xmax == pytest.approx(1.9)
    assert box.ymin == pytest.approx(1.7) and box.ymax == pytest.approx(2.3)
    assert extent([(1., 2., 1.), (1.1, 2., 1.)]) == extent([])


@pytest.mark.parametrize("settings", [dict(fallback_radius_m=0), dict(association_radius_m=-1),
    dict(minimum_points=True), dict(min_z_m=3), dict(padding_m=float("nan"))])
def test_extent_rejects_invalid_settings(settings):
    with pytest.raises(ValueError):
        extent([], **settings)


def test_real_http_worker_maps_response_and_disconnect_cannot_restore_old_data(alignment):
    peers = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_GET(self):
            peers.append(self.client_address)
            nonce = parse_qs(urlsplit(self.path).query)["request_id"][0]
            body = payload(request_id=nonce, batch_age_s=0., source_age_s=0.)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
    thread.start()
    source = HttpPedestrianSource(f"127.0.0.1:{server.server_port}", alignment,
                                 "generated/current", poll_interval_s=.01, request_timeout_s=.1)
    try:
        source.start()
        deadline = time.monotonic()+2.
        while not source.snapshot().available and time.monotonic() < deadline:
            time.sleep(.005)
        assert source.snapshot().xy[0] == pytest.approx((8., 21.))
        while len(peers) < 3 and time.monotonic() < deadline:
            time.sleep(.005)
        assert len(peers) >= 3 and len(set(peers)) == 1
        source.close()
        time.sleep(.03)
        assert not source.snapshot().available
        assert source.snapshot().reason == "source_closed"
    finally:
        source.close()
        server.shutdown()
        server.server_close()
        thread.join(1.)


def run_worker(monkeypatch, alignment, outcomes, times):
    """Drive transport failures deterministically without sockets or sleeps."""
    import agilex_bringup.pedestrian_source as module

    clock = [times[0]]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    source = HttpPedestrianSource("lab", alignment, "generated/current")
    snapshots, diagnostics, connections = [], [], []

    class Connection:
        def __init__(self, host, port, timeout):
            connections.append(self)
            self.closed = 0

        def request(self, method, path, headers):
            self.nonce = parse_qs(urlsplit(path).query)["request_id"][0]

        def getresponse(self):
            value = outcomes[len(snapshots)]
            if isinstance(value, Exception):
                raise value
            return SimpleNamespace(status=200, read=lambda size: value(self.nonce))

        def close(self):
            self.closed += 1

    def tick(_):
        snapshots.append(source.snapshot(clock[0]))
        diagnostics.append(source.diagnostics(clock[0]))
        if len(snapshots) == len(outcomes):
            source._stop.set()
        else:
            clock[0] = times[len(snapshots)]

    monkeypatch.setattr(module, "HTTPConnection", Connection)
    monkeypatch.setattr(source._stop, "wait", tick)
    source._run()
    return snapshots, diagnostics, connections


def test_transport_retry_retains_only_unexpired_batch_and_recovers(monkeypatch, alignment):
    valid = lambda nonce: payload(request_id=nonce, batch_age_s=0., source_age_s=0.)
    snapshots, diagnostics, connections = run_worker(monkeypatch, alignment,
        [valid, TimeoutError("lost response"), valid, TimeoutError("offline"), valid],
        [100., 100.1, 100.2, 100.51, 100.6])
    assert [s.available for s in snapshots] == [True, True, True, False, False]
    assert all(s.expires_at == 100.5 for s in snapshots)
    assert diagnostics[1]['consecutive_transport_failures'] == 1
    assert diagnostics[2]['consecutive_transport_failures'] == 0
    assert diagnostics[2]['source_age_s'] == pytest.approx(.2)
    assert diagnostics[3]['valid_for_s'] == 0.
    assert len(connections) == 1  # one reusable connection manager, with reconnects
    assert connections[0].closed == 3  # two failed sockets and final shutdown


def test_invalid_payload_revokes_fresh_batch_during_retry(monkeypatch, alignment):
    valid = lambda nonce: payload(request_id=nonce, batch_age_s=0., source_age_s=0.)
    snapshots, _, _ = run_worker(monkeypatch, alignment,
        [valid, lambda nonce: payload(request_id="wrong"), valid], [100., 100.1, 100.2])
    assert [s.available for s in snapshots] == [True, False, False]


def test_new_batch_after_transport_failure_gets_its_own_bounded_lifetime(monkeypatch, alignment):
    first = lambda nonce: payload(request_id=nonce, batch_age_s=0., source_age_s=0.)
    new = lambda nonce: payload(request_id=nonce, sequence=2, source_stamp_s=10.6,
                                batch_age_s=.05, source_age_s=.1)
    snapshots, diagnostics, _ = run_worker(monkeypatch, alignment,
        [first, TimeoutError("offline"), new], [100., 100.51, 100.6])
    assert [s.available for s in snapshots] == [True, False, True]
    assert snapshots[-1].expires_at == pytest.approx(101.)
    assert diagnostics[-1]['source_age_s'] == pytest.approx(.1)
    assert diagnostics[-1]['transport_error'] is None
