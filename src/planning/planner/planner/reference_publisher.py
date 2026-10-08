"""Publish a truck/trailer reference pair for autoware_four_state_mpc_controller.

The controller does not accept a truck trajectory and a trailer path
independently. It commits them only as an *exact* pair
(`node.py::_try_commit_reference_pair`), requiring all three of:

  * identical ``header.frame_id``
  * identical ``header.stamp`` (compared field-by-field, not as a tolerance)
  * identical point count (``len(Trajectory.points) == len(Path.poses)``)

A mismatch is not an error the controller recovers from by interpolating: it
logs ``Ignoring inconsistent reference pair`` and keeps tracking the previous
pair, so a planner with a subtly wrong contract looks like a planner that is
being ignored. `publish_pair` below builds both messages from one plan and one
stamp so the pair cannot drift, and validates the numeric preconditions that
the controller turns into exceptions further downstream.

Two non-obvious preconditions, both of which come from the *trailer* points
(``trajectory_tracking_point: trailer_rear_axle``):

  * At least 2 points, with **strictly increasing** cumulative station
    (``path_conversion.cumulative_station`` raises otherwise). Two coincident
    consecutive trailer poses are enough to trip this — which happens easily
    if a plan is resampled at a fixed time step while the vehicle is stopped.
  * ``longitudinal_velocity_mps`` is **signed**: negative means reverse. The
    controller derives its forward/reverse segment labels from
    ``sign(velocity)`` (``path_conversion.direction_profile``), not from a gear
    command, so a plan published with ``abs()``-ed speeds will be tracked as if
    every reverse manoeuvre were a forward one.

QoS: the controller subscribes with ``DurabilityPolicy.TRANSIENT_LOCAL``. A
VOLATILE publisher is *QoS-incompatible* with it and will silently never
connect — no warning on either side, the controller simply reports
``missing reference``. Use `reference_qos()` for both publishers.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, sin

from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

MIN_STATION_STEP_M = 1.0e-6


@dataclass(frozen=True)
class ReferencePoint:
    """One synchronized truck/trailer reference sample.

    Attributes:
        truck_x, truck_y, truck_yaw: truck rear-axle pose in ``frame_id``.
        trailer_x, trailer_y, trailer_yaw: trailer rear-axle pose in ``frame_id``.
            This is what the MPC tracks; the truck pose carries the yaw the
            controller needs for hitch reconstruction and the velocity profile.
        velocity_mps: SIGNED longitudinal speed. Negative = reverse.
    """

    truck_x: float
    truck_y: float
    truck_yaw: float
    trailer_x: float
    trailer_y: float
    trailer_yaw: float
    velocity_mps: float


def reference_qos(depth: int = 1) -> QoSProfile:
    """QoS matching the controller's reference subscriptions."""
    return QoSProfile(
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )


def yaw_to_quaternion(yaw: float):
    """Planar yaw -> geometry_msgs/Quaternion."""
    from geometry_msgs.msg import Quaternion

    return Quaternion(x=0.0, y=0.0, z=sin(0.5 * yaw), w=cos(0.5 * yaw))


def validate_plan(points: list[ReferencePoint]) -> None:
    """Raise ValueError if the plan would be rejected downstream of the pair check.

    These are the checks that otherwise surface as exceptions inside
    ``path_conversion``/``build_path_reference`` on the controller side, where
    the traceback does not name the planner.
    """
    if len(points) < 2:
        raise ValueError(
            f"At least 2 reference points are required, got {len(points)}."
        )

    for idx in range(1, len(points)):
        ds = hypot(
            points[idx].trailer_x - points[idx - 1].trailer_x,
            points[idx].trailer_y - points[idx - 1].trailer_y,
        )
        if ds <= MIN_STATION_STEP_M:
            raise ValueError(
                f"Trailer points {idx - 1} and {idx} are coincident (ds={ds:.3e} m). "
                "The controller requires strictly increasing station along the "
                "trailer path; resample by arc length, not by time."
            )

    if all(point.velocity_mps == 0.0 for point in points):
        raise ValueError(
            "Every reference velocity is zero, so the controller cannot infer a "
            "forward/reverse direction for any segment. Publish signed speeds."
        )


def build_pair(points: list[ReferencePoint], frame_id: str, stamp):
    """Build the (Trajectory, Path) pair from one plan and one stamp."""
    from autoware_planning_msgs.msg import Trajectory, TrajectoryPoint
    from geometry_msgs.msg import Pose, PoseStamped
    from nav_msgs.msg import Path
    from std_msgs.msg import Header

    header = Header(stamp=stamp, frame_id=frame_id)

    trajectory = Trajectory(header=header)
    trailer_path = Path(header=header)

    for point in points:
        truck_point = TrajectoryPoint()
        truck_point.pose = Pose(
            position=_point(point.truck_x, point.truck_y),
            orientation=yaw_to_quaternion(point.truck_yaw),
        )
        # Signed: the controller's direction/segment labelling reads sign() here.
        truck_point.longitudinal_velocity_mps = float(point.velocity_mps)
        trajectory.points.append(truck_point)

        trailer_pose = PoseStamped(header=header)
        trailer_pose.pose = Pose(
            position=_point(point.trailer_x, point.trailer_y),
            orientation=yaw_to_quaternion(point.trailer_yaw),
        )
        trailer_path.poses.append(trailer_pose)

    return trajectory, trailer_path


def publish_pair(
    node,
    trajectory_publisher,
    trailer_path_publisher,
    points: list[ReferencePoint],
    frame_id: str = "map",
    stamp=None,
) -> None:
    """Validate a plan and publish it as a stamp-matched pair.

    Both messages are stamped from a single ``stamp`` value, so the pair can
    never be half-updated by a clock read between the two publishes.
    """
    validate_plan(points)
    if stamp is None:
        stamp = node.get_clock().now().to_msg()
    trajectory, trailer_path = build_pair(points, frame_id, stamp)
    trajectory_publisher.publish(trajectory)
    trailer_path_publisher.publish(trailer_path)


def _point(x: float, y: float):
    from geometry_msgs.msg import Point

    return Point(x=float(x), y=float(y), z=0.0)
