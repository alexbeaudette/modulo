"""Streaming ROS 2 MCAP reader for uncompressed little-endian CDR."""

import ast
import hashlib
import re
import struct
import zlib
from collections import Counter
from pathlib import Path

READER_VERSION = "2.0"
MAGIC = b"\x89MCAP0\r\n"


def _scalar(value):
    value = value.strip()
    if value.startswith(("'", '"')):
        try:
            return ast.literal_eval(value)
        except SyntaxError as exc:
            raise ValueError("invalid quoted manifest value") from exc
    return value.split(" #", 1)[0].strip()


def _section(lines, key):
    for i, line in enumerate(lines):
        match = re.fullmatch(r"( *)(\w+):\s*(.*)", line)
        if match and match[2] == key:
            indent = len(match[1])
            block = []
            for child in lines[i + 1:]:
                if not child.strip() or child.lstrip().startswith("#"):
                    continue
                depth = len(child) - len(child.lstrip())
                if depth < indent or (depth == indent and not child.lstrip().startswith("-")):
                    break
                block.append(child)
            return match[3], block
    return "", []


def manifest(bag_dir):
    """Read the rosbag2-generated YAML subset and fingerprint parts in order."""
    root = Path(bag_dir).resolve()
    raw = (root / "metadata.yaml").read_bytes()
    _, info = _section(raw.decode("utf-8-sig").splitlines(), "rosbag2_bagfile_information")
    inline, rows = _section(info, "relative_file_paths")
    if inline.startswith("[") and inline.endswith("]"):
        names = [_scalar(v) for v in inline[1:-1].split(",") if v.strip()]
    elif not inline and all(row.strip().startswith("- ") for row in rows):
        names = [_scalar(row.strip()[2:]) for row in rows]
    else:
        raise ValueError(f"{root}: invalid relative_file_paths")
    if not names:
        raise ValueError(f"{root}: empty or missing relative_file_paths")
    _, topics = _section(info, "topics_with_message_count")
    counts = {}
    for item in re.split(r"(?m)^ *- +(?=topic_metadata:|message_count:)", "\n".join(topics)):
        name = re.search(r"(?m)^ *name: *(.+)$", item)
        count = re.search(r"(?m)^ *message_count: *(\d+)", item)
        if name and count:
            counts[_scalar(name[1])] = int(count[1])
    _, start_block = _section(info, "starting_time")
    start_m = re.search(r"(?m)^ *nanoseconds_since_epoch: *(\d+)", "\n".join(start_block))
    start_ns = int(start_m[1]) if start_m else 0
    _, dur_block = _section(info, "duration")
    dur_m = re.search(r"(?m)^ *nanoseconds: *(\d+)", "\n".join(dur_block))
    duration_s = int(dur_m[1]) / 1e9 if dur_m else 0.0
    hashes = {}
    seen = set()
    for name in names:
        path = (root / name).resolve()
        if Path(name).anchor or not path.is_relative_to(root) or path in seen:
            raise ValueError(f"{root}: unsafe or duplicate part {name}")
        if not path.is_file():
            raise ValueError(f"{root}: missing MCAP part {name}")
        seen.add(path)
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(metadata_sha256=hashlib.sha256(raw).hexdigest(), mcap_sha256=hashes,
                expected_topic_counts=counts, start_ns=start_ns, duration_s=duration_s)


class _Cursor:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def remaining(self):
        return len(self.data) - self.pos

    def take(self, n):
        if n > self.remaining():
            raise ValueError(f"truncated data at offset {self.pos}, need {n} bytes")
        self.pos += n
        return self.data[self.pos - n:self.pos]

    def number(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self):
        return bytes(self.take(self.number("I"))).decode()

    def finish(self):
        if self.remaining():
            raise ValueError(f"unexpected {self.remaining()} trailing bytes")


_FORMATS = dict(bool="?", byte="B", char="B", int8="b", uint8="B", int16="h",
                uint16="H", int32="i", uint32="I", int64="q", uint64="Q",
                float32="f", float64="d")
_FIELD = re.compile(r"([\w/]+)(?:<=(\d+))?(?:\[(<=)?(\d*)\])?")


def _type_name(name):
    return name.replace("/msg/", "/")


def _schema(name, source):
    definitions = {}
    sections = re.split(r"(?m)^=+\s*$", source)
    for index, section in enumerate(sections):
        lines = [line.split("#", 1)[0].strip() for line in section.splitlines()]
        lines = [line for line in lines if line]
        if index:
            if not lines or not lines[0].startswith("MSG:"):
                raise ValueError("missing nested MSG declaration")
            name = lines.pop(0)[4:].strip()
        name = _type_name(name)
        fields = definitions[name] = []
        for line in lines:
            field = re.fullmatch(r"(\S+)\s+(\w+)(.*)", line)
            if not field:
                raise ValueError(f"invalid ros2msg field {line}")
            if field[3].lstrip().startswith("="):
                continue
            spec = _FIELD.fullmatch(field[1])
            if not spec or (spec[3] and not spec[4]):
                raise ValueError(f"unsupported ros2msg type {field[1]}")
            kind, limit, bounded, size = spec.groups()
            kind = _type_name(kind)
            if kind == "Header":
                kind = "std_msgs/Header"
            elif "/" not in kind and kind not in _FORMATS and kind != "string":
                kind = name.split("/")[0] + "/" + kind
            fields.append((field[2], kind, int(limit) if limit else None,
                           bounded, size))
    return definitions


class _CDR(_Cursor):
    def scalar(self, fmt):
        self.take(-self.pos % struct.calcsize("<" + fmt))
        return self.number(fmt)

    def read(self, kind, limit=None, depth=0):
        if kind == "bool":
            value = self.number("B")
            if value > 1:
                raise ValueError("invalid CDR boolean")
            return bool(value)
        if kind in _FORMATS:
            return self.scalar(_FORMATS[kind])
        if kind == "string":
            n = self.scalar("I")
            if not n or (limit is not None and n - 1 > limit):
                raise ValueError("invalid CDR string length")
            value = self.take(n)
            if value[-1]:
                raise ValueError("unterminated CDR string")
            return bytes(value[:-1]).decode()
        if depth > 100 or kind not in self.definitions:
            raise ValueError(f"recursive or unknown CDR type {kind}")
        result = {}
        if not self.definitions[kind]:
            self.take(1)  # ROS empty structure placeholder
        for key, child, bound, bounded, size in self.definitions[kind]:
            if size is None:
                result[key] = self.read(child, bound, depth + 1)
            else:
                n = int(size) if size and not bounded else self.scalar("I")
                if n > self.remaining() or (bounded and n > int(size)):
                    raise ValueError(f"invalid CDR array length for {key}")
                if n and child in _FORMATS and child != "bool":
                    fmt = _FORMATS[child]
                    width = struct.calcsize("<" + fmt)
                    self.take(-self.pos % width)
                    result[key] = list(struct.unpack(f"<{n}{fmt}", self.take(n * width)))
                else:
                    result[key] = [self.read(child, bound, depth + 1) for _ in range(n)]
        return result


def decode_cdr(data, name, definitions):
    if len(data) < 4 or data[:2] != b"\x00\x01":
        raise ValueError("expected little-endian CDR encapsulation")
    cursor = _CDR(data[4:])
    cursor.definitions = definitions
    result = cursor.read(_type_name(name))
    if cursor.remaining() > 3 or any(cursor.take(cursor.remaining())):
        raise ValueError("invalid trailing CDR padding")
    return result


def _records(path, expected_hash, warnings):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        end = path.stat().st_size - len(MAGIC)

        def read(n):
            data = stream.read(n)
            if len(data) != n:
                raise ValueError("truncated MCAP")
            digest.update(data)
            return data

        if read(8) != MAGIC:
            raise ValueError("invalid MCAP start magic")
        while stream.tell() < end:
            code, length = struct.unpack("<BQ", read(9))
            if length > end - stream.tell():
                raise ValueError("truncated MCAP record")
            record = _Cursor(read(length))
            if code != 6:
                yield code, record
                continue
            record.take(16)
            size, crc = record.number("Q"), record.number("I")
            compression = record.string()
            if compression:
                raise ValueError(f"unsupported compressed chunk {compression}")
            chunk = record.take(record.number("Q"))
            record.finish()
            if len(chunk) != size:
                raise ValueError("chunk size mismatch")
            if crc and zlib.crc32(chunk) != crc:
                raise ValueError("chunk CRC32 mismatch")
            if not crc:
                warnings.add(f"{path.name}: chunk CRC32 omitted")
            nested = _Cursor(chunk)
            while nested.remaining():
                op = nested.number("B")
                if op == 6:
                    raise ValueError("nested MCAP chunk")
                yield op, _Cursor(nested.take(nested.number("Q")))
        if read(8) != MAGIC or stream.read(1):
            raise ValueError("invalid MCAP end magic")
        if digest.hexdigest() != expected_hash:
            raise ValueError("MCAP SHA-256 mismatch")


def _messages(path, digest, topics, warnings):
    schemas, channels, compiled = {}, {}, {}
    try:
        for code, r in _records(path, digest, warnings):
            if code == 3:
                sid, name, encoding = r.number("H"), r.string(), r.string()
                if encoding != "ros2msg":
                    raise ValueError(f"{name}: unsupported schema encoding {encoding!r}")
                schemas[sid] = name, r.string()
                r.finish()
                compiled.pop(sid, None)
            elif code == 4:
                cid, sid = r.number("H"), r.number("H")
                topic, encoding = r.string(), r.string()
                if encoding != "cdr":
                    raise ValueError(f"{topic}: unsupported message_encoding {encoding!r}")
                if sid not in schemas:
                    raise ValueError(f"{topic}: unknown schema {sid}")
                r.take(r.number("I"))
                r.finish()
                channels[cid] = topic, sid
            elif code == 5:
                cid, seq = r.number("H"), r.number("I")
                log, publish = r.number("Q"), r.number("Q")
                if cid not in channels:
                    raise ValueError(f"unknown channel {cid}")
                topic, sid = channels[cid]
                if topics is not None and topic not in topics:
                    continue
                name, source = schemas[sid]
                try:
                    if sid not in compiled:
                        compiled[sid] = _schema(name, source)
                    payload = decode_cdr(r.take(r.remaining()), name, compiled[sid])
                except ValueError as exc:
                    raise ValueError(f"{topic} at {log}: {exc}") from exc
                yield topic, log, publish, seq, payload
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def iter_messages(bag_dir, topics=None, *, expected=None, warnings=None):
    """Yield topic, log ns, publish ns, sequence and decoded message in file order."""
    path = Path(bag_dir)
    if warnings is None:
        warnings = set()
    if path.is_file():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        yield from _messages(path, digest, topics, warnings)
        return
    info = manifest(path) if expected is None else expected
    root = path.resolve()
    for name, digest in info["mcap_sha256"].items():
        part = (root / name).resolve()
        if not part.is_relative_to(root) or not part.is_file():
            raise ValueError(f"{root}: missing or unsafe MCAP part {name}")
        yield from _messages(part, digest, topics, warnings)
    if hashlib.sha256((path / "metadata.yaml").read_bytes()).hexdigest() != info["metadata_sha256"]:
        raise ValueError(f"{path}: metadata SHA-256 mismatch")


def inspect_bag_integrity(bag_dir):
    info = manifest(bag_dir)
    warnings = set()
    counts = Counter(row[0] for row in iter_messages(bag_dir, expected=info, warnings=warnings))
    expected = info["expected_topic_counts"]
    for topic in counts.keys() | expected.keys():
        if counts[topic] != expected.get(topic):
            warnings.add(f"{topic}: expected {expected.get(topic)}, found {counts[topic]}")
    return dict(info, actual_topic_counts=dict(counts), encodings_valid=True,
                warnings=sorted(warnings))
