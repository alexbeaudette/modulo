"""Straight-line reference publisher — a chain smoke test, not a planner.

Purpose: prove the planner -> truck-trailer MPC -> canbridge -> CAN chain moves
the robot, before the real planner exists. It emits one fixed straight-line
reference along the truck's heading at the moment it latches, then republishes
that same plan unchanged. It never replans and never reacts to anything, so it
must only be used with a clear run of floor ahead (or behind) the robot and a
hand on the e-stop.

The line is built in *trailer* coordinates and the truck reference is derived
from it, not the other way round. The controller tracks the trailer rear axle
(``trajectory_tracking_point: trailer_rear_axle``) and projects the measured
trailer pose onto the trailer path, so a line that starts at the truck's
position would start roughly L1c+L2 = 2.95 m ahead of the trailer and the
projection would sit pinned at the first point. Starting the line
``start_margin_m`` behind the trailer's current pose, along the travel
direction, gives the projection somewhere real to land.

Reverse (``velocity_mps`` negative) is a signed-velocity plan, not a reordered
path: the points are still ordered along the direction of travel, so for
reverse they run backwards from the start margin. The controller reads
``sign(velocity)`` to label the segment and canbridge converts a negative
commanded speed into a negative CAN speed word, so no gear command is needed.
"""

from __future__ import annotations

from math import cos, sin

import rclpy

from .planner_node import PlannerNode, trailer_pose_behind_truck
from .reference_publisher import ReferencePoint


class StraightLinePlanner(PlannerNode):
    """Latches one straight-line reference from the pose at latch time."""

    def __init__(self) -> None:
        super().__init__()
        self.declare_parameter("length_m", 5.0)
        self.declare_parameter("velocity_mps", 0.3)
        self.declare_parameter("resolution_m", 0.1)
        self.declare_parameter("start_margin_m", 1.0)

        self.length_m = float(self.get_parameter("length_m").value)
        self.velocity_mps = float(self.get_parameter("velocity_mps").value)
        self.resolution_m = float(self.get_parameter("resolution_m").value)
        self.start_margin_m = float(self.get_parameter("start_margin_m").value)

        self._latched: list[ReferencePoint] | None = None

        self.get_logger().warning(
            f"straight_line_planner: {self.length_m:.1f} m at "
            f"{self.velocity_mps:+.2f} m/s, NO obstacle checking and no replanning. "
            "Chain smoke test only — keep a hand on the e-stop."
        )

    def plan(self) -> list[ReferencePoint] | None:
        if self._latched is not None:
            return self._latched
        if self.odometry is None:
            return None

        truck_x = self.odometry.pose.pose.position.x
        truck_y = self.odometry.pose.pose.position.y
        truck_yaw = _yaw_from_quaternion(self.odometry.pose.pose.orientation)
        hitch_angle = (
            float(self.trailer_state.hitch_angle) if self.trailer_state is not None else 0.0
        )

        trailer_x, trailer_y, _ = trailer_pose_behind_truck(
            truck_x, truck_y, truck_yaw, hitch_angle, self.l1c, self.l2
        )

        # The reference is hitch-aligned: trailer yaw == truck yaw == line heading.
        yaw = truck_yaw
        direction = 1.0 if self.velocity_mps >= 0.0 else -1.0
        offset = self.l1c + self.l2

        count = max(int(round(self.length_m / self.resolution_m)) + 1, 2)
        points: list[ReferencePoint] = []
        for idx in range(count):
            station = (idx * self.resolution_m - self.start_margin_m) * direction
            tx = trailer_x + station * cos(yaw)
            ty = trailer_y + station * sin(yaw)
            points.append(
                ReferencePoint(
                    truck_x=tx + offset * cos(yaw),
                    truck_y=ty + offset * sin(yaw),
                    truck_yaw=yaw,
                    trailer_x=tx,
                    trailer_y=ty,
                    trailer_yaw=yaw,
                    velocity_mps=self.velocity_mps,
                )
            )

        self._latched = points
        self.get_logger().info(
            f"latched {count} points from trailer ({trailer_x:.2f}, {trailer_y:.2f}) "
            f"heading {yaw:.3f} rad"
        )
        return self._latched


def _yaw_from_quaternion(q) -> float:
    from math import atan2

    return atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StraightLinePlanner()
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
