"""The same green reference / blue footprint convention as the Hunter planner."""
from math import hypot

from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray


def path_markers(path, geometry):
    array = MarkerArray()
    clear = Marker()
    clear.header = path.header
    clear.action = Marker.DELETEALL
    array.markers.append(clear)
    if not path.poses:
        return array

    def marker(namespace, kind, width, color):
        msg = Marker()
        msg.header, msg.ns, msg.id = path.header, namespace, len(array.markers)
        msg.type, msg.action = kind, Marker.ADD
        msg.pose.orientation.w, msg.scale.x = 1., width
        msg.color.r, msg.color.g, msg.color.b, msg.color.a = color
        array.markers.append(msg)
        return msg

    def footprint(msg, pose):
        position, q = pose.position, pose.orientation
        c, s = 1 - 2 * q.z * q.z, 2 * q.w * q.z
        front, rear = geometry.length - geometry.rear_overhang, -geometry.rear_overhang
        half_width = max(geometry.width, geometry.track_width + geometry.wheel_width) / 2
        corners = [(front, half_width), (front, -half_width), (rear, -half_width), (rear, half_width)]
        points = [Point(x=position.x + c * x - s * y, y=position.y + s * x + c * y, z=.05)
                  for x, y in corners]
        for index in range(4):
            msg.points.extend((points[index], points[(index + 1) % 4]))

    line = marker("reference", Marker.LINE_STRIP, .04, (.1, .75, .2, 1.))
    line.points = [Point(x=pose.pose.position.x, y=pose.pose.position.y, z=.05) for pose in path.poses]
    boxes = marker("footprints", Marker.LINE_LIST, .01, (0., .6, .9, .5))
    distance, previous = .5, path.poses[0].pose.position
    for stamped in path.poses:
        current = stamped.pose.position
        distance += hypot(current.x - previous.x, current.y - previous.y)
        if distance >= .5:
            footprint(boxes, stamped.pose)
            distance = 0.
        previous = current
    goal = marker("goal", Marker.LINE_LIST, .04, (1., .8, 0., 1.))
    footprint(goal, path.poses[-1].pose)
    return array
