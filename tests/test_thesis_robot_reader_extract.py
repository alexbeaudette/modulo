"""Synthetic MCAP fixtures, independent of ROS and MCAP libraries."""
import hashlib
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from tools.thesis_robot_results import extract, reader

TOPIC = "/safety/pedestrian/observations"
MAGIC = b"\x89MCAP0\r\n"


def pack(fmt, *args):
    return struct.pack("<" + fmt, *args)


def string(text):
    data = text.encode()
    return pack("I", len(data)) + data


def record(op, body):
    return pack("BQ", op, len(body)) + body


def mcap(seq=1, encoding="cdr", compression="", crc_error=False, padding=b"\0",
         schema_encoding="ros2msg"):
    source = """std_msgs/Header header
int16[2] fixed_values
float32[<=2] scores
uint8[] flags
====
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
====
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""
    schema = record(3, pack("H", 1) + string("demo/msg/Batch") +
                    string(schema_encoding) + string(source))
    channel = record(4, pack("HH", 1, 1) + string(TOPIC) + string(encoding) + pack("I", 0))
    cdr = (b"\0\1\0\0" + pack("iI", 8, 9) + string("map\0") +
           pack("hhIfI3B", -1, 2, 1, 1.5, 3, 1, 2, 3) + padding)
    data = schema + channel + record(5, pack("HIQQ", 1, seq, 11, 10) + cdr)
    chunk = record(6, pack("QQQI", 11, 11, len(data), zlib.crc32(data) ^ crc_error)
                   + string(compression) + pack("Q", len(data)) + data)
    return (MAGIC + record(1, string("ros2") + string("test")) + chunk +
            record(15, pack("I", 0)) + record(2, pack("QQI", 0, 0, 0)) + MAGIC)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bag = self.root / "bags" / "other"
        self.bag.mkdir(parents=True)
        self.meta = self.bag / "metadata.yaml"
        self.meta.write_text(f"""rosbag2_bagfile_information:
  relative_file_paths:
    - z.mcap
    - a.mcap
  topics_with_message_count:
    - topic_metadata:
        name: {TOPIC}
      message_count: 2
""")
        self.part = self.bag / "z.mcap"
        self.part.write_bytes(mcap(2))
        (self.bag / "a.mcap").write_bytes(mcap())

    def test_order_and_hashes(self):
        rows = list(reader.iter_messages(self.bag))
        self.assertEqual([row[3] for row in rows], [2, 1])
        self.assertEqual(rows[0][:3], (TOPIC, 11, 10))
        self.assertEqual(rows[0][-1], dict(header=dict(stamp=dict(sec=8, nanosec=9),
                                                       frame_id="map"),
                                         fixed_values=[-1, 2], scores=[1.5], flags=[1, 2, 3]))
        info = reader.inspect_bag_integrity(self.bag)
        self.assertEqual(info["expected_topic_counts"], {TOPIC: 2})
        self.assertEqual(info["warnings"], [])
        self.assertTrue(info["encodings_valid"])
        self.assertEqual(info["mcap_sha256"]["z.mcap"], hashlib.sha256(mcap(2)).hexdigest())
        self.part.write_bytes(mcap(3))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            list(reader.iter_messages(self.bag, expected=info))

    def test_invalid_parts(self):
        self.part.unlink()
        with self.assertRaisesRegex(ValueError, "missing MCAP"):
            list(reader.iter_messages(self.bag))
        for data, reason in [(mcap(encoding="json"), "message_encoding"),
                             (mcap(schema_encoding="idl"), "schema encoding"),
                             (mcap(compression="lz4"), "compressed"),
                             (mcap(crc_error=True), "CRC32"),
                             (mcap(padding=b"\0" * 4), "padding"),
                             (mcap()[:-20], "truncated"),
                             (mcap()[:-1] + b"x", "end magic"),
                             (b"x" + mcap()[1:], "start magic")]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.part.write_bytes(data)
                list(reader.iter_messages(self.bag))

    def test_cache(self):
        output = self.root / "out"
        cache = output / "other.json.gz"
        extract.main(["--bags-root", str(self.bag.parent), "--output-dir", str(output)])
        result = extract.load_telemetry(cache)
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["group"], "pedestrian")
        rows = result["channels"][TOPIC]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][:4], [11, 10, 8000000009, "map"])
        self.assertFalse(extract.extract_bag(self.bag, cache))
        self.meta.write_text(self.meta.read_text() + "\n")
        self.assertTrue(extract.extract_bag(self.bag, cache))
        self.part.write_bytes(mcap(5))
        self.assertTrue(extract.extract_bag(self.bag, cache))
        for key in ("SCHEMA_VERSION", "READER_VERSION", "EXTRACTOR_VERSION"):
            with patch.object(extract, key, 3):
                self.assertTrue(extract.extract_bag(self.bag, cache))
                self.assertFalse(extract.extract_bag(self.bag, cache))
            self.assertTrue(extract.extract_bag(self.bag, cache))
        previous = cache.read_bytes()
        self.part.write_bytes(mcap(crc_error=True))
        with self.assertRaises(ValueError):
            extract.extract_bag(self.bag, cache)
        self.assertEqual(cache.read_bytes(), previous)

    def test_empty_batch(self):
        row = extract._row(TOPIC, 1, 2, {"data": '{"qualified_clear":true,"map_xy":[]}'})
        self.assertEqual(row, [1, 2, None, None, {"qualified_clear": True, "map_xy": []}])
