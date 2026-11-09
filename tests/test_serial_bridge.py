"""ROS -> selector -> real serial transport -> simulated ESP32, without hardware.

Run explicitly with RUN_ROS_INTEGRATION=1 on a host allowing local DDS sockets.
"""
import json
import os
from pathlib import Path
import select
import sys
import threading
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/vehicle/vehicle_serial"))


@pytest.mark.skipif(os.environ.get("RUN_ROS_INTEGRATION") != "1", reason="Requires local DDS sockets")
@pytest.mark.parametrize("reported_ok", [True, False])
def test_joystick_to_serial_stop_heartbeat_rearm_and_shutdown(reported_ok, monkeypatch):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import Joy
    from std_msgs.msg import Bool, String
    from vehicle_serial.vehicle_joy_node import VehicleJoyNode
    from vehicle_serial.vehicle_serial_node import VehicleSerialNode
    import vehicle_serial.vehicle_serial_node as bridge_module

    master, slave = os.openpty()
    commands = []
    running = threading.Event()
    running.set()
    flags = [reported_ok]
    reply_mode = ["normal"]
    replay_sequence = [None]

    def firmware():
        pending = b""
        while running.is_set():
            if not select.select([master], [], [], .05)[0]:
                continue
            try:
                pending += os.read(master, 4096)
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    command = json.loads(line)
                    commands.append(command)
                    if reply_mode[0] == "silent":
                        continue
                    sequence = replay_sequence[0] if reply_mode[0] == "replay" else command["sequence"]
                    reply = dict(sequence=sequence, LEFT_Feedback=0., RIGHT_Feedback=0.,
                                 motor_ok=flags[0], position_ok=flags[0], up=command["up"], down=command["down"])
                    if reply_mode[0] == "invalid":
                        reply["LEFT_Feedback"] = "not a position"
                    os.write(master, (json.dumps(reply) + "\n").encode())
            except (OSError, ValueError, KeyError):
                pass

    thread = threading.Thread(target=firmware, daemon=True)
    thread.start()
    resets = []

    def reset(device):
        assert not commands  # The bridge must not send before startup reset.
        resets.append(device.port)

    monkeypatch.setattr(bridge_module, "hard_reset", reset)
    rclpy.init(args=["--ros-args", "-p", f"port:={os.ttyname(slave)}", "-p", "max_rpm:=60.0"])
    bridge = VehicleSerialNode()
    selector = VehicleJoyNode()
    operator = Node("simulated_vehicle_operator")
    executor = SingleThreadedExecutor()
    for node in (bridge, selector, operator):
        executor.add_node(node)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    manual = operator.create_publisher(Bool, "/vehicle/manual_inhibit", latched)
    auto = operator.create_publisher(Bool, "/vehicle/auto_inhibit", latched)
    joy = operator.create_publisher(Joy, "/joy", 1)
    diagnostics = []
    operator.create_subscription(String, "/vehicle/status/base_diagnostic", lambda msg: diagnostics.append(msg.data), 1)
    written = []
    operator.create_subscription(String, "/vehicle/status/command_sent", lambda msg: written.append(json.loads(msg.data)), 10)
    hold = [False]
    joy_live = [True]
    heartbeat = [True]
    inhibited = [False]
    axes = [0., -1., 0., 0.]

    def pump(seconds):
        deadline = time.monotonic() + seconds
        sent = -float("inf")
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now - sent >= .04:
                if heartbeat[0]:
                    manual.publish(Bool(data=inhibited[0]))
                    auto.publish(Bool(data=True))
                if joy_live[0]:
                    joy.publish(Joy(axes=axes, buttons=[0, 0, 0, 0, int(hold[0]), 0]))
                sent = now
            executor.spin_once(timeout_sec=.01)

    try:
        pump(2.0)
        assert resets == [os.ttyname(slave)]
        assert commands and all(c["LEFT"] == c["RIGHT"] == 0 for c in commands)
        hold[0] = True
        pump(.6)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 60.
        assert written and written[-1]["LEFT"] == written[-1]["RIGHT"] == 60.
        assert any(value in commands and value["LEFT"] == value["RIGHT"] == 60. for value in written)
        assert f"motor_ok={str(reported_ok).lower()}" in diagnostics[-1]
        assert f"position_ok={str(reported_ok).lower()}" in diagnostics[-1]

        # Left stick horizontal reaches the wire for spins and moving turns.
        for throttle, turn, left, right in ((0., 1., 60., -60.), (0., -1., -60., 60.),
                                           (-1., 1., 60., 0.), (-1., -1., 0., 60.)):
            axes[:] = [turn, throttle, 0., 0.]
            pump(.3)
            assert (commands[-1]["LEFT"], commands[-1]["RIGHT"]) == (left, right)
            assert (written[-1]["LEFT"], written[-1]["RIGHT"]) == (left, right)
        axes[:] = [0., -1., 0., 0.]
        pump(.3)

        heartbeat[0] = False
        pump(.65)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        assert written[-1]["LEFT"] == written[-1]["RIGHT"] == 0.
        heartbeat[0] = True
        pump(.4)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        hold[0] = False
        pump(.2)
        hold[0] = True
        pump(.4)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 60.

        # Firmware flags have the same diagnostic role as in the working
        # manual stack. Neither false at startup nor later changes deadlock it.
        flags[0] = not reported_ok
        pump(.4)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 60.
        assert f"motor_ok={str(flags[0]).lower()}" in diagnostics[-1]

        # Only fresh, typed, progressing replies count as a live base link.
        for mode in ("silent", "invalid", "replay"):
            replay_sequence[0] = commands[-1]["sequence"]
            reply_mode[0] = mode
            pump(.75)
            assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
            assert "feedback timed out" in diagnostics[-1]
            reply_mode[0] = "normal"
            pump(.3)
            assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
            hold[0] = False
            pump(.2)
            hold[0] = True
            pump(.4)
            assert commands[-1]["LEFT"] == 60.

        joy_live[0] = False
        pump(.4)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        joy_live[0] = True
        pump(.4)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        hold[0] = False
        pump(.2)
        hold[0] = True
        pump(.4)
        assert commands[-1]["LEFT"] == 60.

        selector.command_timer.cancel()
        pump(.6)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        selector.command_timer.reset()
        pump(.3)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        hold[0] = False
        pump(.2)
        hold[0] = True
        pump(.4)
        assert commands[-1]["LEFT"] == 60.

        inhibited[0] = True
        pump(.3)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        bridge.shutdown()
        time.sleep(.1)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == commands[-1]["up"] == commands[-1]["down"] == 0
        assert resets == [os.ttyname(slave)]  # Timeouts must not repeatedly reset the board.
    finally:
        bridge.shutdown()
        executor.shutdown()
        for node in (bridge, selector, operator):
            node.destroy_node()
        rclpy.shutdown()
        running.clear()
        thread.join(timeout=1.)
        os.close(master)
        os.close(slave)


def test_incomplete_serial_write_is_not_reported_as_sent():
    pytest.importorskip("rclpy")
    from vehicle_serial.control import Command
    from vehicle_serial.vehicle_serial_node import VehicleSerialNode

    written, errors = [], []
    device = SimpleNamespace(is_open=True, write=lambda payload: 0)
    device.close = lambda: setattr(device, "is_open", False)
    bridge = SimpleNamespace(
        _serial_lock=threading.Lock(), _lock=threading.Lock(), _serial=device,
        _sequence=0, _sent=[], _feedback_valid=True,
        sent_pub=SimpleNamespace(publish=written.append),
        get_logger=lambda: SimpleNamespace(error=lambda message, **kwargs: errors.append(message)))

    VehicleSerialNode._send_wire(bridge, Command(60., 60.))
    assert not written and not device.is_open and not bridge._feedback_valid
    assert any("Incomplete serial write" in message for message in errors)
