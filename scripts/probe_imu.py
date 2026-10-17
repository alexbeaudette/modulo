#!/usr/bin/env python3
"""Listen for WT905 packets at common baud rates; send no sensor commands."""

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/vehicle/agilex_vehicle"))
from agilex_vehicle.wt905_protocol import PacketParser, TYPE_ANGLE, TYPE_GYRO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=os.environ.get(
        "IMU_PORT", "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"))
    parser.add_argument("--seconds", type=float, default=3.0, help="seconds per baud rate")
    parser.add_argument("--bauds", nargs="+", type=int,
                        default=[115200, 9600, 57600, 38400, 19200, 4800, 230400])
    args = parser.parse_args()
    if not 0 < args.seconds <= 30 or any(baud <= 0 for baud in args.bauds):
        parser.error("use positive baud rates and 0 < --seconds <= 30")

    import serial

    print(f"Listening on {args.port}; stop all IMU drivers first. No sensor commands sent.", flush=True)
    found = False
    for baud in args.bauds:
        packets = PacketParser()
        counts = Counter()
        byte_count = 0
        prefix = bytearray()
        try:
            with serial.Serial(args.port, baud, timeout=0.1, exclusive=True) as device:
                deadline = time.monotonic() + args.seconds
                while time.monotonic() < deadline:
                    data = device.read(256)
                    byte_count += len(data)
                    prefix.extend(data[:max(0, 24 - len(prefix))])
                    counts.update(packet[1] for packet in packets.feed(data))
        except (serial.SerialException, OSError, ValueError) as error:
            print(f"ERROR at {baud}: {error}", file=sys.stderr)
            return 1
        types = ", ".join(f"0x{kind:02x}={count}" for kind, count in sorted(counts.items())) or "none"
        print(f"{baud}: {byte_count} bytes, {sum(counts.values())} valid packets; types: {types}", flush=True)
        if byte_count and not counts:
            print(f"  First bytes: {prefix.hex(' ')}", flush=True)
        if counts:
            found = True
            if counts[TYPE_GYRO] and counts[TYPE_ANGLE]:
                print(f"  Gyro and angle packets detected at {baud}; these are required by the current driver.", flush=True)
            else:
                print("  Valid packets found, but the current driver needs both gyro (0x52) and angle (0x53).", flush=True)
    if not found:
        print("No valid packets at the tested rates. Check the selected USB device, wiring, power and sensor output mode.")
    return 0 if found else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
