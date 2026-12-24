"""Extract all Chapter 7 bags into mirrored, versioned gzip JSON caches."""
import argparse
import gzip
import json
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from .reader import READER_VERSION, iter_messages, manifest

SCHEMA_VERSION = 2
EXTRACTOR_VERSION = "2.1"
TOPICS = frozenset("""
/agilex/session/status
/planner/status
/control/thesis/configuration
/control/thesis/diagnostic_data
/planning/mission_planning/goal
/planning/planner/trailer_path
/planning/planner/trajectory
/control/command/control_cmd
/vehicle/status/steering_status
/vehicle/status/velocity_status
/vehicle/trailer_state
/localization/kinematic_state
/vehicle/status/control_mode
/safety/collision_stop/lidar
/safety/collision_stop/map
/safety/collision_override/command
/initialpose
/safety/pedestrian/configuration
/safety/pedestrian/observations
/safety/pedestrian/decision
/safety/pedestrian/planner_status
""".split())


def load_telemetry(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _row(topic, log, publish, message):
    payload = message
    data = message.get("data")
    if isinstance(data, str) and data.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(data)
        except ValueError as exc:
            raise ValueError(f"{topic} at {log}: invalid JSON payload") from exc
        payload = parsed if len(message) == 1 else dict(message, data=parsed)
    header = message.get("header")
    if header is None and isinstance(payload, dict):
        header = payload.get("header")
    header = header if isinstance(header, dict) else {}
    stamp = header.get("stamp", message.get("stamp"))
    ns = None
    if isinstance(stamp, dict) and "sec" in stamp and "nanosec" in stamp:
        ns = stamp["sec"] * 1_000_000_000 + stamp["nanosec"]
    return [log, publish, ns, header.get("frame_id"), payload]


def _group(bag, topics, channels):
    words = set(re.findall(r"[a-z0-9]+", bag.as_posix().lower()))
    session = " ".join(json.dumps(row[-1]).lower()
                       for row in channels.get("/agilex/session/status", []))
    if (words & {"pedestrian", "pedestrians", *("e%d" % i for i in range(1, 7))}
            or any(t.startswith("/safety/pedestrian/") for t in topics)
            or "pedestrian" in session):
        return "pedestrian"
    if ("mapping" in words or "mapping" in session
            or any(t.startswith(("/mapping/", "/slam_toolbox/")) for t in topics)
            or (not channels.get("/agilex/session/status")
                and ("map" in words or not channels.get("/planning/mission_planning/goal")))):
        if not channels.get("/agilex/session/status") and ("map" in words or "mapping" in words):
            return "mapping"
        if "mapping" in words or "mapping" in session or any(
                t.startswith(("/mapping/", "/slam_toolbox/")) for t in topics):
            return "mapping"
    if "pp" in words or "pure_pursuit" in session:
        return "PP"
    if "all_tests" in bag.as_posix().lower():
        return "All_tests"
    return "additional"


def extract_bag(bag_dir, output_path, force=False, relative=None):
    """Return True after atomic replacement, False for a matching cache."""
    bag, target = Path(bag_dir), Path(output_path)
    info = manifest(bag)
    identity = dict(info, schema_version=SCHEMA_VERSION, reader_version=READER_VERSION,
                    extractor_version=EXTRACTOR_VERSION)
    if not force and target.is_file():
        try:
            old = load_telemetry(target)
            if (isinstance(old, dict) and isinstance(old.get("channels"), dict)
                    and all(old.get(k) == v for k, v in identity.items())):
                return False
            del old
        except (OSError, EOFError, ValueError, zlib.error):
            pass
    channels = {}
    warnings = set()
    for topic, log, publish, _, message in iter_messages(
            bag, TOPICS, expected=info, warnings=warnings):
        channels.setdefault(topic, []).append(_row(topic, log, publish, message))
    for rows in channels.values():
        rows.sort(key=lambda r: r[0])
    relative = Path(relative) if relative is not None else bag
    topics = set(info["expected_topic_counts"]) | channels.keys()
    group = _group(relative, topics, channels)
    uid = "__".join(relative.parts)
    result = dict(identity, uid=uid, bag=relative.as_posix(), group=group, group_hint=group,
                  files=info["mcap_sha256"], counts=info["expected_topic_counts"],
                  warnings=sorted(warnings), channels=channels)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as stream:
            json.dump(result, stream, separators=(",", ":"), ensure_ascii=False)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def _run(job):
    bag, target, force, relative = job
    return relative, extract_bag(bag, target, force, relative)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bags-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    jobs = []
    for metadata in sorted(args.bags_root.rglob("metadata.yaml")):
        bag = metadata.parent
        relative = bag.relative_to(args.bags_root)
        if relative == Path("."):
            relative = Path(bag.resolve().name)
        target = args.output_dir / relative.parent / (relative.name + ".json.gz")
        jobs.append((bag, target, args.force, relative))
    if not jobs:
        parser.error("no metadata.yaml found under bags root")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(_run, jobs) if args.workers > 1 else map(_run, jobs)
        for relative, changed in results:
            print("extracted" if changed else "cached", relative)


if __name__ == "__main__":
    main()
