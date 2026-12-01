"""Qt/ROS-independent reader for the existing node 3 HTTP observation feed.

Fresh XY detections are useful occupancy evidence, but this protocol supplies
neither acquisition health nor verified visibility. Empty snapshots are current
observations, not certified clearance. The runtime requires explicit operator clearance and fresh continuing-route
checks with a clear dwell before resuming after a stop.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import ProxyHandler, Request, build_opener
import uuid

from .obstacle_layer import Bounds

MAX_BYTES = 16384


def estimate_person_bounds(map_xy, cloud_map_xyz, *, fallback_radius_m,
                           association_radius_m, padding_m, minimum_points,
                           min_z_m, max_z_m):
    """Enlarge a configured person enclosure with associated onboard points.

    The caller must establish cloud freshness and transform at its acquisition
    stamp. No segmentation identity is inferred: nearby walls can conservatively
    enlarge the box. Sparse/no matches never shrink the fallback or prove clear.
    """
    if len(map_xy) != 2:
        raise ValueError("Expected map XY")
    x, y = (_number(v, "person coordinate", minimum=-math.inf) for v in map_xy)
    radius = _number(fallback_radius_m, "fallback radius")
    association = _number(association_radius_m, "association radius")
    padding = _number(padding_m, "extent padding")
    low = _number(min_z_m, "minimum height", minimum=-math.inf)
    high = _number(max_z_m, "maximum height", minimum=-math.inf)
    if not radius or not association or low > high or type(minimum_points) is not int or minimum_points < 1:
        raise ValueError("Invalid extent estimation settings")
    fallback = Bounds(x-radius, y-radius, x+radius, y+radius)
    matched = []
    for point in cloud_map_xyz:
        if len(point) < 3:
            continue
        px, py, pz = point[:3]
        if not all(math.isfinite(v) for v in (px, py, pz)):
            continue
        if low <= pz <= high and math.hypot(px-x, py-y) <= association:
            matched.append((float(px), float(py)))
    if len(matched) < minimum_points:
        return fallback
    return Bounds(min(fallback.xmin, min(p[0] for p in matched)-padding),
                  min(fallback.ymin, min(p[1] for p in matched)-padding),
                  max(fallback.xmax, max(p[0] for p in matched)+padding),
                  max(fallback.ymax, max(p[1] for p in matched)+padding))


def _number(value, name, *, minimum=0):
    if type(value) not in (float, int) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"Invalid {name}")
    return float(value)


def endpoint_url(address):
    """Accept only the existing unauthenticated, read-only HTTP endpoint."""
    url = urlsplit(address.strip() if "://" in address else "http://" + address.strip())
    if (url.scheme != "http" or not url.hostname or url.username or url.password
            or url.query or url.fragment or url.path not in ("", "/", "/human-presence")):
        raise ValueError("Expected http://LAB_IP:8765/human-presence")
    port = url.port if url.port is not None else 8765
    if not 1 <= port <= 65535:
        raise ValueError("Invalid port")
    host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
    return urlunsplit(("http", f"{host}:{port}", "/human-presence", "", ""))


@dataclass(frozen=True)
class PedestrianSnapshot:
    available: bool = False
    xy: tuple = ()
    reason: str = "source_not_connected"
    session_id: str = ""
    sequence: int = -1
    source_stamp_s: float | None = None
    expires_at: float = -math.inf
    alignment_sha256: str = ""
    source_frame: str = ""
    map_id: str = ""
    qualified_clear: bool = False
    acquisition_age_s: None = None

    @property
    def fresh(self):
        return self.available

    def at(self, now):
        _number(now, "snapshot time")
        if self.available and now >= self.expires_at:
            return replace(self, available=False, xy=(), reason="source_stale")
        return self


class PedestrianDecoder:
    """Validate complete responses and retain source continuity on one clock.

    Repeated polls of the identical batch retain the original expiry. A source
    restart or reversed/modified sequence quarantines the decoder until reset;
    reset is an explicit operator/runtime action and does not establish clear.
    """

    def __init__(self, alignment_path, map_id, max_age_s=.5):
        self.max_age_s = _number(max_age_s, "maximum age")
        if self.max_age_s == 0:
            raise ValueError("Maximum age must be positive")
        self.alignment_path = Path(alignment_path)
        raw = self.alignment_path.read_bytes()
        data = json.loads(raw)
        if (not isinstance(data, dict) or data.get("schema") != "agilex.pedestrian_alignment.v1"
                or data.get("target_frame") != "map" or not isinstance(map_id, str) or not map_id
                or data.get("map_name") != map_id):
            raise ValueError("Alignment does not match the selected map")
        if not isinstance(data.get("source_frame"), str) or not data["source_frame"]:
            raise ValueError("Alignment requires source frame")
        for name in ("x", "y", "yaw", "rmse_m", "max_error_m"):
            _number(data.get(name), f"alignment {name}", minimum=-math.inf if name in ("x", "y", "yaw") else 0)
        if data["max_error_m"] < data["rmse_m"]:
            raise ValueError("Invalid alignment residuals")
        self.alignment_sha256 = hashlib.sha256(raw).hexdigest()
        self.map_id, self.source_frame = map_id, data["source_frame"]
        self.x, self.y, self.yaw = data["x"], data["y"], data["yaw"]
        self.reset()

    def reset(self):
        self.session_id = None
        self.sequence = -1
        self.source_stamp = -math.inf
        self._batch = None
        self._quarantine = ""
        self.latest = PedestrianSnapshot(alignment_sha256=self.alignment_sha256,
                                         map_id=self.map_id, source_frame=self.source_frame)

    def invalidate(self, reason):
        self.latest = replace(self.latest, available=False, xy=(), reason=reason)
        return self.latest

    def decode(self, raw, request_id, started_at, now):
        """Return unavailable on any malformed/stale response; never guess data."""
        try:
            return self._decode(raw, request_id, started_at, now)
        except (ValueError, TypeError, KeyError, OverflowError, OSError) as error:
            return self.invalidate(str(error))

    def _decode(self, raw, request_id, started_at, now):
        _number(started_at, "request start")
        _number(now, "response time")
        if now < started_at or len(raw) > MAX_BYTES:
            raise ValueError("Invalid response timing or size")
        if hashlib.sha256(self.alignment_path.read_bytes()).hexdigest() != self.alignment_sha256:
            self._quarantine = "alignment_changed"
        if self._quarantine:
            raise ValueError(self._quarantine)
        data = json.loads(raw)
        if (not isinstance(data, dict) or data.get("schema") != "agilex.human_presence.v1"
                or not request_id or data.get("request_id") != request_id
                or data.get("source") != "node3" or data.get("scope") not in ("full_scene", "roi")):
            raise ValueError("Invalid source schema or request nonce")
        session, sequence = data.get("session_id"), data.get("sequence")
        if not isinstance(session, str) or not session or type(sequence) is not int or sequence < 0:
            raise ValueError("Invalid source session or sequence")
        if self.session_id is not None and session != self.session_id:
            self._quarantine = "source_restarted_operator_reset_required"
            raise ValueError(self._quarantine)
        if sequence < self.sequence:
            self._quarantine = "source_sequence_reversed"
            raise ValueError(self._quarantine)
        if data.get("frame_id") != self.source_frame:
            raise ValueError("Source frame does not match alignment")
        if type(data.get("human_present")) is not bool:
            raise ValueError("Source has no fresh detection batch")
        ages = [_number(data.get(name), name) for name in ("batch_age_s", "source_age_s")]
        stamp = _number(data.get("source_stamp_s"), "source timestamp")
        if stamp == 0:
            raise ValueError("Source timestamp must be positive")
        points = data.get("pedestrians")
        if (not isinstance(points, list) or type(data.get("pedestrian_count")) is not int
                or len(points) != data["pedestrian_count"] or bool(points) != data["human_present"]):
            raise ValueError("Invalid pedestrian positions or count")
        positions = []
        for p in points:
            if not isinstance(p, dict):
                raise ValueError("Invalid pedestrian position")
            positions.append(tuple(_number(p.get(axis), axis, minimum=-math.inf) for axis in ("x", "y")))
        batch = (stamp, tuple(positions))
        if sequence == self.sequence:
            if batch != self._batch:
                self._quarantine = "source_batch_modified_without_new_sequence"
                raise ValueError(self._quarantine)
            return self.latest.at(now)
        if stamp <= self.source_stamp:
            self._quarantine = "source_timestamp_reversed"
            raise ValueError(self._quarantine)
        expiry = started_at + self.max_age_s - max(ages)
        if expiry <= now:
            raise ValueError("source_stale")
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        xy = tuple((self.x+c*x-s*y, self.y+s*x+c*y) for x, y in positions)
        if not all(math.isfinite(v) for p in xy for v in p):
            raise ValueError("Nonfinite map coordinates")
        self.session_id, self.sequence, self.source_stamp, self._batch = session, sequence, stamp, batch
        self.latest = PedestrianSnapshot(True, xy, "fresh_xy", session,
                                         sequence, stamp, expiry, self.alignment_sha256,
                                         self.source_frame, self.map_id)
        return self.latest


class HttpPedestrianSource:
    """Poll on a daemon thread; snapshot reads never perform network IO."""

    def __init__(self, url, alignment_path, map_id, max_age_s=.5, poll_interval_s=.05,
                 request_timeout_s=.8):
        self.url = endpoint_url(url)
        self.decoder = PedestrianDecoder(alignment_path, map_id, max_age_s)
        self.poll_interval_s = _number(poll_interval_s, "poll interval")
        self.request_timeout_s = _number(request_timeout_s, "request timeout")
        if not self.poll_interval_s or not self.request_timeout_s:
            raise ValueError("Poll interval and request timeout must be positive")
        self._lock, self._stop, self._thread = threading.Lock(), threading.Event(), None

    def start(self):
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._run, daemon=True, name="pedestrian-http")
        self._thread.start()
        return self

    def reset(self):
        with self._lock:
            self.decoder.reset()

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            return self.decoder.latest.at(now)

    def _run(self):
        opener = build_opener(ProxyHandler({}))
        while not self._stop.is_set():
            nonce, started = uuid.uuid4().hex, time.monotonic()
            try:
                req = Request(self.url + "?" + urlencode({"request_id": nonce}),
                              headers={"Cache-Control": "no-cache", "Accept": "application/json"})
                with opener.open(req, timeout=self.request_timeout_s) as response:
                    raw = response.read(MAX_BYTES+1)
                with self._lock:
                    if not self._stop.is_set():
                        self.decoder.decode(raw, nonce, started, time.monotonic())
            except Exception as error:
                with self._lock:
                    self.decoder.invalidate(f"source_connection_error:{error}")
            self._stop.wait(self.poll_interval_s)

    def close(self):
        self._stop.set()
        with self._lock:
            self.decoder.invalidate("source_closed")
