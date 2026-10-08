"""Planner skeleton: ROS plumbing done, planning left to implement.

This is the slot for the planner in this stack. Everything around the planner
is already wired:

  inputs  (subscribed, cached, available as ``self.odometry`` / ``self.trailer_state``
           / ``self.goal``)
    /localization/kinematic_state   nav_msgs/Odometry          truck rear-axle pose+twist
    /vehicle/trailer_state          autoware_vehicle_msgs/TrailerState   hitch angle+rate
    /planning/mission_planning/goal geometry_msgs/PoseStamped  operator goal (RViz/Foxglove)

  outputs (published as a matched pair by ``reference_publisher.publish_pair``)
    /planning/planner/trajectory    autoware_planning_msgs/Trajectory  truck reference
    /planning/planner/trailer_path  nav_msgs/Path                      trailer reference

To add your planner, implement :meth:`plan`. Return a list of
``ReferencePoint`` (truck pose, trailer rear-axle pose, signed velocity) or
``None`` when there is nothing to track. Everything else — QoS, stamp pairing,
contract validation, publish rate — is handled.

Returning ``None`` is the safe default and what this skeleton does out of the
box: the controller then reports ``missing reference`` and publishes its
configured safe-stop command, so a half-finished planner cannot drive the
robot.

Note on the trailer pose: the hardware only reports the hitch angle
(``TrailerState`` carries ``hitch_angle``/``hitch_rate``, no trailer pose), so
there is no measured trailer pose to plan from. Derive the trailer reference
geometrically from the truck reference using the same geometry the controller
uses, which is vendored in
``autoware_four_state_mpc_controller/Four_State_MPC/configs/vehicle.yaml``
(``L1=0.70``, ``L1c=0.20``, ``L2=2.75`` m). :func:`trailer_pose_behind_truck`
below does that for the steady-state (hitch-aligned) case, which is the right
starting point for a geometric planner; a planner that reasons about
articulation transients should compute its own trailer poses.
"""

from __future__ import annotations

from math import cos, sin

import rclpy
from rclpy.node import Node

from .reference_publisher import ReferencePoint, publish_pair, reference_qos

# Truck-trailer geometry, mirroring Four_State_MPC/configs/vehicle.yaml. Kept
# here as defaults only; override via ROS params if the trailer is swapped.
DEFAULT_L1 = 0.70   # truck wheelbase [m]
DEFAULT_L1C = 0.20  # truck rear axle -> hitch, positive rearward [m]
DEFAULT_L2 = 2.75   # hitch -> trailer rear axle [m]


def trailer_pose_behind_truck(
    truck_x: float,
    truck_y: float,
    truck_yaw: float,
    hitch_angle: float = 0.0,
    l1c: float = DEFAULT_L1C,
    l2: float = DEFAULT_L2,
) -> tuple[float, float, float]:
    """Trailer rear-axle pose from a truck rear-axle pose and a hitch angle.

    Sign convention follows ``autoware_vehicle_msgs/TrailerState``:
    ``hitch_angle = yaw_truck - yaw_trailer``, positive when the trailer swings
    to the left of the truck heading. With ``hitch_angle=0`` this is the
    steady-state straight-line configuration.

    The hitch sits ``l1c`` *behind* the truck rear axle, and the trailer rear
    axle a further ``l2`` behind the hitch along the trailer's own heading.
    """
    trailer_yaw = truck_yaw - hitch_angle
    hitch_x = truck_x - l1c * cos(truck_yaw)
    hitch_y = truck_y - l1c * sin(truck_yaw)
    return (
        hitch_x - l2 * cos(trailer_yaw),
        hitch_y - l2 * sin(trailer_yaw),
        trailer_yaw,
    )


class PlannerNode(Node):
    """Publishes the truck/trailer reference pair the four-state MPC tracks."""

    def __init__(self) -> None:
        super().__init__("planner")

        self.declare_parameter("trajectory_topic", "/planning/planner/trajectory")
        self.declare_parameter("trailer_path_topic", "/planning/planner/trailer_path")
        self.declare_parameter("odometry_topic", "/localization/kinematic_state")
        self.declare_parameter("trailer_state_topic", "/vehicle/trailer_state")
        self.declare_parameter("goal_topic", "/planning/mission_planning/goal")
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("plan_rate_hz", 10.0)
        self.declare_parameter("l1", DEFAULT_L1)
        self.declare_parameter("l1c", DEFAULT_L1C)
        self.declare_parameter("l2", DEFAULT_L2)

        self.frame_id = str(self.get_parameter("frame_id").value)
        self.l1 = float(self.get_parameter("l1").value)
        self.l1c = float(self.get_parameter("l1c").value)
        self.l2 = float(self.get_parameter("l2").value)

        # Latest inputs. None until the first message arrives.
        self.odometry = None
        self.trailer_state = None
        self.goal = None

        self._setup_interfaces()

        period_s = 1.0 / max(float(self.get_parameter("plan_rate_hz").value), 1.0e-3)
        self.create_timer(period_s, self._on_timer)
        self._last_reject_log_s = None
        self._last_published: list[ReferencePoint] | None = None

        self.get_logger().info(
            f"planner up: publishing {self.get_parameter('trajectory_topic').value} + "
            f"{self.get_parameter('trailer_path_topic').value} at "
            f"{self.get_parameter('plan_rate_hz').value} Hz in frame '{self.frame_id}'"
        )

    def _setup_interfaces(self) -> None:
        from autoware_planning_msgs.msg import Trajectory
        from autoware_vehicle_msgs.msg import TrailerState
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Odometry, Path

        qos = reference_qos()
        self._trajectory_pub = self.create_publisher(
            Trajectory, str(self.get_parameter("trajectory_topic").value), qos
        )
        self._trailer_path_pub = self.create_publisher(
            Path, str(self.get_parameter("trailer_path_topic").value), qos
        )

        self.create_subscription(
            Odometry,
            str(self.get_parameter("odometry_topic").value),
            self._on_odometry,
            1,
        )
        self.create_subscription(
            TrailerState,
            str(self.get_parameter("trailer_state_topic").value),
            self._on_trailer_state,
            1,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("goal_topic").value),
            self._on_goal,
            1,
        )

    # ---------------------------------------------------------------- inputs

    def _on_odometry(self, msg) -> None:
        self.odometry = msg

    def _on_trailer_state(self, msg) -> None:
        self.trailer_state = msg

    def _on_goal(self, msg) -> None:
        self.goal = msg
        self.get_logger().info(
            f"goal received: ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f}) "
            f"in '{msg.header.frame_id}'"
        )

    # -------------------------------------------------------------- planning

    def plan(self) -> list[ReferencePoint] | None:
        """Produce the reference the controller should track. IMPLEMENT THIS.

        Available state:
            ``self.odometry``       nav_msgs/Odometry, or None
            ``self.trailer_state``  TrailerState (hitch_angle, hitch_rate), or None
            ``self.goal``           geometry_msgs/PoseStamped, or None
            ``self.l1``/``self.l1c``/``self.l2``  truck-trailer geometry [m]

        Returns:
            A list of at least 2 :class:`ReferencePoint`, resampled by arc
            length (consecutive *trailer* points must not coincide), with
            signed ``velocity_mps`` — negative for reverse. Or ``None`` for
            "no plan", which makes the controller safe-stop.

        The plan is published in ``self.frame_id`` ('map'), so poses must be in
        the map frame, not base_link.
        """
        return None

    # ----------------------------------------------------------------- cycle

    def _on_timer(self) -> None:
        points = self.plan()
        if not points:
            return

        # Publish only when the plan actually changes. Both reference topics are
        # latched (TRANSIENT_LOCAL) and the controller never expires a committed
        # reference, so republishing an identical plan buys nothing — and it
        # costs something: the controller's two subscriptions do not update
        # atomically, so a steady republish stream leaves it holding the new
        # trajectory beside the previous trailer path often enough to log
        # "Ignoring inconsistent reference pair" every couple of seconds
        # forever, which buries the same warning when it means a real fault.
        #
        # A genuinely replanning planner will still trip that warning
        # occasionally; it is benign there (the controller keeps tracking the
        # last consistent pair until the partner message lands).
        if points == self._last_published:
            return

        try:
            publish_pair(
                self,
                self._trajectory_pub,
                self._trailer_path_pub,
                points,
                frame_id=self.frame_id,
            )
            self._last_published = list(points)
        except ValueError as exc:
            # Throttled: a planner emitting an invalid plan usually emits one
            # every cycle, and at the plan rate that scrolls the launch log.
            now_s = self.get_clock().now().nanoseconds * 1.0e-9
            if self._last_reject_log_s is None or now_s - self._last_reject_log_s >= 2.0:
                self._last_reject_log_s = now_s
                self.get_logger().error(f"plan rejected, not published: {exc}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
