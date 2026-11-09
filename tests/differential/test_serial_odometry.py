"""Physical RPM -> selector -> USB protocol -> alternating encoder odometry."""
import json
import os
import select
import threading
import time

import pytest


@pytest.mark.skipif(os.environ.get("RUN_ROS_INTEGRATION") != "1", reason="Requires local DDS sockets")
def test_autonomous_wheel_mapping_measured_odometry_and_permission_loss():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import Joy
    from std_msgs.msg import Bool
    from agilex_msgs.msg import WheelRpm
    from differential_drive.kinematics import Geometry
    from differential_drive.state_node import StateNode
    from vehicle_serial.vehicle_joy_node import VehicleJoyNode
    from vehicle_serial.vehicle_serial_node import VehicleSerialNode

    master, slave = os.openpty()
    commands, positions, cached = [], [0., 0.], [0., 0.]
    live = threading.Event()
    live.set()
    flags = [True]

    def firmware():
        pending, previous, previous_rpm = b"", time.monotonic(), (0., 0.)
        geometry = Geometry()
        while live.is_set():
            if not select.select([master], [], [], .05)[0]:
                continue
            try:
                pending += os.read(master, 4096)
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    command = json.loads(line)
                    now = time.monotonic()
                    dt, previous = now - previous, now
                    factor = 2 * 3.141592653589793 * geometry.wheel_radius / 60
                    for i in (0, 1):
                        positions[i] += previous_rpm[i] * factor * dt
                    previous_rpm = command["RIGHT"], command["LEFT"]
                    commands.append(command)
                    # Alternate cached raw positions just as the documented ESP32 does.
                    if len(commands) % 2:
                        cached[0] = positions[1] * 100
                    else:
                        cached[1] = -positions[0] * 100
                    reply = dict(sequence=command["sequence"], LEFT_Feedback=cached[0], RIGHT_Feedback=cached[1],
                                 motor_ok=flags[0], position_ok=flags[0])
                    os.write(master, (json.dumps(reply) + "\n").encode())
            except (OSError, ValueError, KeyError):
                continue

    thread = threading.Thread(target=firmware, daemon=True)
    thread.start()
    rclpy.init(args=["--ros-args", "-p", f"port:={os.ttyname(slave)}",
                     "-p", "reset_on_start:=false"])
    executor, nodes = SingleThreadedExecutor(), []
    bridge = None
    try:
        bridge, selector, state, operator = VehicleSerialNode(), VehicleJoyNode(), StateNode(), Node("differential_serial_test")
        nodes = [bridge, selector, state, operator]
        for node in nodes:
            executor.add_node(node)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        manual = operator.create_publisher(Bool, "/vehicle/manual_inhibit", qos)
        auto = operator.create_publisher(Bool, "/vehicle/auto_inhibit", qos)
        joy = operator.create_publisher(Joy, "/joy", 1)
        rpm = operator.create_publisher(WheelRpm, "/vehicle/rpm_command", 1)
        held, heartbeat = [False], [True]

        def pump(seconds):
            end, sent = time.monotonic() + seconds, -float("inf")
            while time.monotonic() < end:
                now = time.monotonic()
                if now - sent >= .04:
                    if heartbeat[0]:
                        manual.publish(Bool(data=True))
                        auto.publish(Bool(data=False))
                    joy.publish(Joy(axes=[0., 0.], buttons=[0, 0, 0, 0, 0, int(held[0])]))
                    rpm.publish(WheelRpm(left_rpm=10., right_rpm=30.))
                    sent = now
                executor.spin_once(timeout_sec=.01)

        pump(1.)
        assert state.model.ready
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        held[0] = True
        pump(.8)
        assert (commands[-1]["LEFT"], commands[-1]["RIGHT"]) == (30., 10.)
        assert state.model.pose[0] > .05 and state.model.pose[2] > .05
        heartbeat[0] = False
        pump(.6)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        heartbeat[0] = True
        pump(.3)
        assert commands[-1]["LEFT"] == commands[-1]["RIGHT"] == 0.
        flags[0] = False
        pump(.3)
        assert not state.model.ready
    finally:
        if bridge is not None:
            bridge.shutdown()
        for node in nodes:
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        rclpy.shutdown()
        live.clear()
        thread.join(timeout=1.)
        os.close(master)
        os.close(slave)
