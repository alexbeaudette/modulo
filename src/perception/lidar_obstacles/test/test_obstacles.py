"""Floor, truck and trailer removal (ROS-independent)."""

from math import cos, radians, sin

import numpy as np

from lidar_obstacles.obstacles import ObstacleFilter, RigGeometry, obstacle_points

RIG, CONFIG = RigGeometry(), ObstacleFilter()


def _trailer_edge(hitch_deg, height=0.5):
    """Points along the trailer's left and right sides at this hitch angle (base_link)."""
    heading = -radians(hitch_deg)
    along = np.linspace(-RIG.trailer_wheelbase - RIG.trailer_rear_overhang, RIG.trailer_front_overhang, 40)
    points = []
    for side in (-1.0, 1.0):
        across = side * 0.5 * RIG.trailer_width
        points += [(-RIG.hitch_offset + a * cos(heading) - across * sin(heading),
                    a * sin(heading) + across * cos(heading), height) for a in along]
    return np.array(points)


def test_floor_truck_and_far_points_are_removed():
    points = np.array([
        [2.0, 0.0, 0.02],     # floor
        [0.5, 0.2, 0.6],      # truck body
        [9.0, 0.0, 0.5],      # beyond the window
        [2.0, 0.0, 2.5],      # above the rig
        [1.5, 0.0, 0.5],      # 0.55 m ahead of the truck front: an obstacle
    ])
    kept = obstacle_points(points, RIG, CONFIG, hitch_angle=None)
    assert kept.tolist() == [[1.5, 0.0, 0.5]]


def test_trailer_is_removed_within_the_hitch_tolerance():
    measured = radians(20.0)
    for actual in (20.0, 15.0, 25.5):              # estimate lagging or leading by up to the tolerance
        assert len(obstacle_points(_trailer_edge(actual), RIG, CONFIG, measured)) == 0
    assert len(obstacle_points(_trailer_edge(40.0), RIG, CONFIG, measured)) > 0   # not the trailer any more


def test_a_wall_beside_the_trailer_stays():
    wall = np.array([[-1.5, y, 0.5] for y in (0.75, 0.8)])      # 0.44 m beside the straight trailer
    assert len(obstacle_points(wall, RIG, CONFIG, hitch_angle=0.0)) == 2
