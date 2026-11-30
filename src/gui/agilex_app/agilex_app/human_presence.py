"""Read-only lab pedestrian status over HTTP; no ROS or motion dependencies.

The server reports ages measured on its own clock. A request nonce prevents a
cached response from appearing live; the entire request duration counts toward
the display timeout. None of these checks establish detection coverage.
"""
from dataclasses import dataclass
import json
import math
import threading
import time
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import ProxyHandler, Request, build_opener
import uuid

SCHEMA = "agilex.human_presence.v1"
MAX_AGE_S = 0.5  # display timeout, not a qualified vehicle stopping parameter
MAX_BYTES = 16384


def endpoint_url(address):
    address = address.strip()
    url = urlsplit(address if "://" in address else "http://" + address)
    if (url.scheme != "http" or not url.hostname or url.username or url.password
            or url.query or url.fragment or url.path not in ("", "/", "/human-presence")):
        raise ValueError("Enter http://LAB_IP:8765/human-presence")
    port = url.port if url.port is not None else 8765
    if not 1 <= port <= 65535:
        raise ValueError("Invalid port")
    host = "[" + url.hostname + "]" if ":" in url.hostname else url.hostname
    return urlunsplit(("http", f"{host}:{port}", "/human-presence", "", ""))


@dataclass(frozen=True)
class Presence:
    human_present: object = None
    expires_at: float = -math.inf
    scope: str = ""
    detail: str = "Not connected"
    frame_id: str = ""
    pedestrians: object = None  # None for the original Boolean-only publisher; otherwise tuple of (x, y)

    def positions(self, now=None):
        now = time.monotonic() if now is None else now
        return self.pedestrians if self.human_present is not None and now < self.expires_at else None

    def display(self, now=None):
        now = time.monotonic() if now is None else now
        if self.human_present is None or now >= self.expires_at:
            detail = self.detail if self.human_present is None else "Detection data is stale"
            return "Data unavailable", "warn", detail
        label = "Person detected" if self.human_present else "No person detected"
        return label, "bad" if self.human_present else "good", self.detail


def decode_response(raw, request_id, started_at):
    if len(raw) > MAX_BYTES:
        raise ValueError("Response too large")
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA or data.get("request_id") != request_id:
        raise ValueError("Invalid status schema or request ID")
    if data.get("source") != "node3" or data.get("scope") not in ("full_scene", "roi"):
        raise ValueError("Expected node 3 scene or crossing status")
    if not isinstance(data.get("session_id"), str) or not data["session_id"]:
        raise ValueError("Missing publisher session")
    if type(data.get("sequence")) is not int or data["sequence"] < 0:
        raise ValueError("Invalid observation sequence")
    present = data.get("human_present")
    if present is None:
        return Presence(detail="Publisher has no valid fresh detection batch")
    if type(present) is not bool:
        raise ValueError("human_present must be Boolean or null")
    ages = [data.get(name) for name in ("batch_age_s", "source_age_s")]
    if any(type(age) not in (int, float) or not math.isfinite(age) or age < 0 for age in ages):
        raise ValueError("Missing or invalid detection age")
    scope = data["scope"]
    detail = "Node 3 · " + ("configured crossing" if scope == "roi" else "whole detection scene")
    frame_id = data.get("frame_id", "")
    pedestrians = None
    if "pedestrians" in data:
        raw_people = data["pedestrians"]
        if (not isinstance(frame_id, str) or not frame_id or not isinstance(raw_people, list)
                or type(data.get("pedestrian_count")) is not int
                or len(raw_people) != data["pedestrian_count"] or bool(raw_people) != present):
            raise ValueError("Invalid pedestrian positions or count")
        positions = []
        for person in raw_people:
            if not isinstance(person, dict) or any(
                    type(person.get(axis)) not in (int, float) or not math.isfinite(person[axis])
                    for axis in ("x", "y")):
                raise ValueError("Invalid pedestrian coordinates")
            positions.append((float(person["x"]), float(person["y"])))
        pedestrians = tuple(positions)
    # Count network delay conservatively without comparing computer clocks.
    return Presence(present, started_at + MAX_AGE_S - max(ages), scope, detail, frame_id, pedestrians)


def fetch_status(endpoint):
    nonce = uuid.uuid4().hex
    started = time.monotonic()
    request = Request(endpoint + "?" + urlencode({"request_id": nonce}),
                      headers={"Cache-Control": "no-cache", "Accept": "application/json"})
    # Lab traffic goes directly to the configured host, independent of shell proxies.
    with build_opener(ProxyHandler({})).open(request, timeout=0.8) as response:
        raw = response.read(MAX_BYTES + 1)
    return decode_response(raw, nonce, started)


class PresenceClient:
    """Poll in a daemon thread; switching hosts cannot restore an old result."""

    def __init__(self):
        self._channel = None

    @property
    def connected(self):
        return self._channel is not None

    def connect(self, address):
        endpoint = endpoint_url(address)
        self.close()
        channel = {"stop": threading.Event(), "latest": Presence(detail="Connecting…")}
        self._channel = channel
        threading.Thread(target=self._run, args=(channel, endpoint), daemon=True).start()
        return endpoint

    @staticmethod
    def _run(channel, endpoint):
        while not channel["stop"].is_set():
            try:
                latest = fetch_status(endpoint)
            except Exception as error:
                latest = Presence(detail=f"Lab connection: {error}")
            channel["latest"] = latest
            channel["stop"].wait(0.2)

    def status(self):
        return self._channel["latest"] if self._channel is not None else Presence()

    def close(self):
        if self._channel is not None:
            self._channel["stop"].set()
            self._channel = None
