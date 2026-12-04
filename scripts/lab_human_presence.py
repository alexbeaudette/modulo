#!/usr/bin/env python3
"""Run ONLY on the ROS 1 lab host: node 3 detections -> read-only JSON HTTP.

Uses the message definitions already installed in that workspace. The AgileX
client only needs Python's standard library and does not import those messages.
No publishers, actuators, MQTT changes, or fusion/tracker modifications.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid

SCHEMA = "agilex.human_presence.v1"


class DetectionState:
    def __init__(self, frame_id, roi=None, timeout_s=0.5):
        self.frame_id, self.roi, self.timeout_s = frame_id, roi, timeout_s
        self.session_id = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.sequence = 0
        self.latest = None
        self.last_stamp = -math.inf

    def invalidate(self):
        with self.lock:
            self.latest = None

    def observe(self, msg, ros_now_s, received_at=None):
        received_at = time.monotonic() if received_at is None else received_at
        try:
            if msg.header.frame_id != self.frame_id:
                raise ValueError("Unexpected frame")
            stamp = msg.header.stamp.to_sec()
            age = ros_now_s - stamp
            if not math.isfinite(stamp) or stamp <= 0 or not math.isfinite(age) or not 0 <= age <= self.timeout_s:
                raise ValueError("Stale/future header; check source clocks")
            # Raw node detections wrap each object in a feature object. Tracks
            # can also be inspected, but direct node 3 input is the default.
            objects = ([item.object for item in msg.feature_objects]
                       if hasattr(msg, "feature_objects") else msg.objects)
            pedestrians = []
            for obj in objects:
                if obj.semantic.type != 6:
                    continue
                pos = obj.state.pose_covariance.pose.position
                if not math.isfinite(pos.x) or not math.isfinite(pos.y):
                    raise ValueError("Nonfinite pedestrian position")
                if self.roi is None or (self.roi[0] <= pos.x <= self.roi[2]
                                        and self.roi[1] <= pos.y <= self.roi[3]):
                    pedestrians.append(dict(x=float(pos.x), y=float(pos.y)))
            with self.lock:
                if stamp <= self.last_stamp:
                    raise ValueError("Duplicate/reversed detection timestamp")
                self.last_stamp = stamp
                self.sequence += 1
                self.latest = (received_at, age, stamp, pedestrians)
            return True
        except (AttributeError, TypeError, ValueError, OverflowError):
            self.invalidate()
            return False

    def snapshot(self, request_id, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            latest, sequence = self.latest, self.sequence
        batch_age = max(0., now-latest[0]) if latest is not None else None
        source_age = latest[1]+batch_age if latest is not None else None
        fresh = latest is not None and max(batch_age, source_age) <= self.timeout_s
        return dict(schema=SCHEMA, request_id=request_id, source="node3",
                    session_id=self.session_id, sequence=sequence,
                    frame_id=self.frame_id, scope="roi" if self.roi is not None else "full_scene",
                    roi=list(self.roi) if self.roi is not None else None,
                    human_present=bool(latest[3]) if fresh else None,
                    pedestrian_count=len(latest[3]) if fresh else None,
                    pedestrians=latest[3] if fresh else None,
                    batch_age_s=batch_age, source_age_s=source_age,
                    source_stamp_s=latest[2] if latest is not None else None,
                    acquisition_age_s=None, coverage_verified=False)


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        # The robot polls at 20 Hz. Reuse its TCP connection instead of doing
        # a new handshake for each request over the lab wireless network.
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_GET(self):
            url = urlsplit(self.path)
            ids = parse_qs(url.query).get("request_id", [])
            if url.path != "/human-presence":
                self.send_error(404)
                return
            if len(ids) != 1 or not 1 <= len(ids[0]) <= 128:
                self.send_error(400, "request_id is required")
                return
            body = json.dumps(state.snapshot(ids[0]), allow_nan=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1", help="Explicit lab IP enables Jetson access")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--frame", default="ground_aligned_3")
    parser.add_argument("--roi", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                        help="Pedestrian centre bounds in --frame, metres; omit for the whole scene")
    args = parser.parse_args()
    if args.roi is not None and (not all(math.isfinite(v) for v in args.roi)
                                or args.roi[0] >= args.roi[2] or args.roi[1] >= args.roi[3]):
        parser.error("ROI needs finite positive width and height")

    # ROS 1 is available only on the lab machine; do not source ROS 2 here.
    import rospy
    from roslib.message import get_message_class

    rospy.init_node("agilex_node3_human_presence", anonymous=True, disable_signals=True)
    if rospy.get_param("/use_sim_time", False):
        parser.error("Live status requires /use_sim_time=false")
    state = DetectionState(args.frame, args.roi)

    def callback(raw):
        try:
            message_class = get_message_class(raw._connection_header["type"])
            msg = message_class()
            msg.deserialize(raw._buff)
            if not state.observe(msg, rospy.Time.now().to_sec()):
                rospy.logwarn_throttle(5., "Node 3 batch rejected; check frame, headers and source clocks")
        except Exception as error:
            state.invalidate()
            rospy.logwarn_throttle(5., "Cannot decode node 3 batch: %s", str(error))

    topic = "/node3/lidar_euclidean/objects"
    subscriber = rospy.Subscriber(topic, rospy.AnyMsg, callback, queue_size=1)
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(state))
    server.daemon_threads = True
    print(f"Node 3 status: http://{args.bind}:{args.port}/human-presence", flush=True)
    print(f"Input: {topic}; frame: {args.frame}; ROI: {args.roi or 'whole detection scene'}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        subscriber.unregister()
        rospy.signal_shutdown("Status server stopped")


if __name__ == "__main__":
    main()
