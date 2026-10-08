from types import SimpleNamespace

from four_state_mpc_controller.node import FourStateMpcControllerNode


class _Stamp:
    pass


class _ClockNow:
    def to_msg(self):
        return _Stamp()


class _Clock:
    def now(self):
        return _ClockNow()


class _Node:
    def get_clock(self):
        return _Clock()


class _Publisher:
    def __init__(self):
        self.message = None

    def publish(self, message):
        self.message = message


def _control_message():
    return SimpleNamespace(
        stamp=None,
        control_time=None,
        lateral=SimpleNamespace(stamp=None, control_time=None, steering_tire_angle=None),
        longitudinal=SimpleNamespace(
            stamp=None,
            control_time=None,
            velocity=None,
            acceleration=None,
            jerk=None,
            is_defined_acceleration=None,
            is_defined_jerk=None,
        ),
    )


def test_publish_control_uses_both_joint_mpc_decisions():
    adapter = FourStateMpcControllerNode.__new__(FourStateMpcControllerNode)
    adapter._node = _Node()
    adapter._control_msg_type = _control_message
    adapter._control_pub = _Publisher()

    adapter._publish_control(steering_rad=0.21, velocity_mps=-0.73)

    message = adapter._control_pub.message
    assert message.lateral.steering_tire_angle == 0.21
    assert message.longitudinal.velocity == -0.73
    assert message.longitudinal.is_defined_acceleration is False
    assert message.longitudinal.is_defined_jerk is False
