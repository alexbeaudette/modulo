"""Planning-simulator only: turn the MPC's speed command into accel + gear.

The four-state MPC commands a signed truck speed (``longitudinal.velocity``;
``acceleration`` is 0 and no gear is sent), which is what ``canbridge`` drives
the Hunter with. autoware_simple_planning_simulator's trailer model
(DELAY_STEER_ACC_GEARED_TRAILER) is instead driven by
``longitudinal.acceleration`` and ``/control/command/gear_cmd``, and holds the
vehicle still in PARK/NONE or against the gear. Without this node the simulated
robot never moves under the MPC.

  in   /control/four_state_mpc/control_cmd   MPC command (sim remaps it here)
       /localization/kinematic_state         simulated speed
  out  /control/command/control_cmd          same steering; acceleration from a
                                             P law on the speed error
       /control/command/gear_cmd             DRIVE / REVERSE from the command sign

The gear only changes near standstill and for a clear command, and a command
against the current gear is held at zero speed until the vehicle has stopped,
as a real gearbox would. The simulator negates acceleration in REVERSE, so the
signed speed law is sent with that convention.
"""

from __future__ import annotations


def acceleration_command(target_mps: float, measured_mps: float, gain: float, limit: float) -> float:
    """Signed d(speed)/dt toward the target, saturated to +-limit."""
    return max(-limit, min(limit, gain * (target_mps - measured_mps)))


class SimCommandAdapter:
    def __init__(self):
        import rclpy
        from autoware_control_msgs.msg import Control
        from autoware_vehicle_msgs.msg import GearCommand
        from nav_msgs.msg import Odometry
        from rclpy.node import Node

        self._rclpy = rclpy
        self._gear_type = GearCommand
        self._node = Node("four_state_mpc_sim_command_adapter")
        declare = self._node.declare_parameter
        declare("input_control_cmd_topic", "/control/four_state_mpc/control_cmd")
        declare("output_control_cmd_topic", "/control/command/control_cmd")
        declare("gear_cmd_topic", "/control/command/gear_cmd")
        declare("odometry_topic", "/localization/kinematic_state")
        declare("speed_gain", 2.0)            # [1/s]
        declare("max_acceleration_mps2", 0.5)  # MPC max_V1_rate_mps2
        declare("gear_change_speed_mps", 0.02)
        declare("gear_change_command_mps", 0.03)
        value = lambda name: self._node.get_parameter(name).value  # noqa: E731
        self._gain = float(value("speed_gain"))
        self._limit = float(value("max_acceleration_mps2"))
        self._still = float(value("gear_change_speed_mps"))
        self._clear = float(value("gear_change_command_mps"))
        self._speed = 0.0
        self._gear = GearCommand.DRIVE
        self._control_pub = self._node.create_publisher(Control, str(value("output_control_cmd_topic")), 1)
        self._gear_pub = self._node.create_publisher(GearCommand, str(value("gear_cmd_topic")), 1)
        self._node.create_subscription(Odometry, str(value("odometry_topic")), self._on_odometry, 1)
        self._node.create_subscription(Control, str(value("input_control_cmd_topic")), self._on_command, 1)
        self._node.create_timer(0.1, self._publish_gear)

    def _on_odometry(self, msg) -> None:
        self._speed = float(msg.twist.twist.linear.x)

    def _publish_gear(self) -> None:
        msg = self._gear_type()
        msg.stamp = self._node.get_clock().now().to_msg()
        msg.command = self._gear
        self._gear_pub.publish(msg)

    def _on_command(self, msg) -> None:
        gear = self._gear_type
        target = float(msg.longitudinal.velocity)
        if abs(self._speed) < self._still and abs(target) > self._clear:
            self._gear = gear.DRIVE if target > 0.0 else gear.REVERSE
        reverse = self._gear == gear.REVERSE
        if (target < 0.0) != reverse:
            target = 0.0   # against the engaged gear: stop first
        acceleration = acceleration_command(target, self._speed, self._gain, self._limit)
        msg.longitudinal.acceleration = -acceleration if reverse else acceleration
        msg.longitudinal.is_defined_acceleration = True
        self._control_pub.publish(msg)
        self._publish_gear()

    def spin(self) -> None:
        self._rclpy.spin(self._node)


def main() -> None:
    import rclpy

    rclpy.init()
    adapter = SimCommandAdapter()
    try:
        adapter.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
