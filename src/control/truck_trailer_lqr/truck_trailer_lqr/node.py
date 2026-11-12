"""Thin ROS adapter sharing truck_lqr reference execution and transport guards."""

import numpy as np
import rclpy
from truck_lqr.node import BaseLqrNode, yaw_from_quaternion

from .core import TrailerLQR, wrap
from .reference import matching_pair, paired_rows


class TruckTrailerLqrNode(BaseLqrNode):
    def __init__(self, name="truck_trailer_lqr", extra_defaults=None, **kwargs):
        self._pending_trajectory = self._pending_trailer_path = None
        self.trailer_path = self.trailer_state = None
        self._trailer_state_s = None
        super().__init__(
            name,
            self._backend,
            extra_defaults={
                "reference_trailer_path_topic": "/planning/planner/trailer_path",
                "trailer_state_topic": "/vehicle/trailer_state",
                "hitch_offset_m": 0.28,
                "trailer_length_m": 2.75,
                "max_articulation_rad": 1.3962634015954636,
                "q_diagonal": [1.0, 1.4, 0.18, 2.2],
                "r_diagonal": [1.0, 4.0],
                **(extra_defaults or {}),
            },
            **kwargs,
        )
        if self.reference_format != "agilex":
            raise ValueError(
                "truck_trailer_lqr requires the paired AgileX planner reference"
            )

    def _backend(self, node):
        return TrailerLQR(
            node.limits(),
            hitch_offset=float(node.p("hitch_offset_m")),
            trailer_length=float(node.p("trailer_length_m")),
            max_articulation_rad=float(node.p("max_articulation_rad")),
            q=node.p("q_diagonal"),
            r=node.p("r_diagonal"),
        )

    def create_extra_interfaces(self):
        from agilex_msgs.msg import TrailerState
        from nav_msgs.msg import Path
        from rclpy.qos import DurabilityPolicy, QoSProfile

        self.create_subscription(
            Path,
            str(self.p("reference_trailer_path_topic")),
            self._on_trailer_path,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.create_subscription(
            TrailerState, str(self.p("trailer_state_topic")), self._on_trailer_state, 1
        )

    def _on_trajectory(self, msg):
        self._pending_trajectory = msg
        self._commit_pair()

    def _on_trailer_path(self, msg):
        self._pending_trailer_path = msg
        self._commit_pair()

    def _commit_pair(self):
        truck, trailer = self._pending_trajectory, self._pending_trailer_path
        if truck is None or trailer is None or not matching_pair(truck, trailer):
            return  # Keep the previous complete pair across asynchronous updates.
        try:
            rows = paired_rows(
                truck, trailer, self.follower.backend, yaw_from_quaternion
            )
            self.follower.set_path(rows)
            self.trajectory, self.trailer_path = truck, trailer
            self._reference_error = None
        except (ValueError, TypeError) as error:
            self.follower.path, self.follower.segments = None, []
            self.follower.reset()
            self._reference_error = str(error)

    def reference_array(self):
        return paired_rows(
            self.trajectory,
            self.trailer_path,
            self.follower.backend,
            yaw_from_quaternion,
        )

    def _on_trailer_state(self, msg):
        self.trailer_state, self._trailer_state_s = msg, self._now_s()

    def extra_missing_input(self, now):
        if (
            self._trailer_state_s is None
            or not 0 <= now - self._trailer_state_s <= self.input_timeout_s
        ):
            return "missing or stale hitch feedback"
        gamma = float(self.trailer_state.hitch_angle)
        if (
            not np.isfinite(gamma)
            or abs(gamma) > self.follower.backend.max_articulation_rad
        ):
            return "invalid hitch feedback or articulation exceeds the physical limit"
        return None

    def current_state(self):
        x, y, psi1 = self.current_pose()
        return np.array(
            [
                x,
                y,
                psi1,
                wrap(psi1 - float(self.trailer_state.hitch_angle)),
                self.odometry.twist.twist.linear.x,
            ]
        )


def main(args=None):
    rclpy.init(args=args)
    node = TruckTrailerLqrNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish(None)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
