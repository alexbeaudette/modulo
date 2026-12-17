"""Top-down map: lanelet areas and lines, the map cloud, paths, planner markers,
LiDAR, the vehicle model and its goal preview.

The mouse wheel zooms, dragging pans, and the pose and goal tools work like
this: press at the position, drag towards the heading, release to send.
"""
import csv
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from . import theme
from .human_presence import Presence
from .model import VehicleModel
from .parking_spots import ParkingBay, load_spots, spots_path
from .qt import QtCore, QtGui, QtWidgets, Signal, event_position

LAYERS = ("Map", "LiDAR", "Vehicle", "Goal", "Paths", "Prediction", "Debug", "People")
RASTER = 0.05            # [m] map cloud cell
FRAME_WIDTH = 14.0       # [m] across the view when framing the vehicle
SCAN_WIDTH = 30.0        # [m] across the live scan while recording
DEBUG_TOPICS = ("/planner/markers", "/planning/hybrid_astar/markers")


def load_recording_start(directory):
    """Return the recorded base pose, never infer it from a grid's origin."""
    directory = Path(directory)
    try:
        metadata = yaml.safe_load((directory / "map_metadata.yaml").read_text()) or {}
        pose = metadata["recording_start"]
        if pose["frame"] == "map":
            values = tuple(float(pose[key]) for key in ("x", "y", "yaw"))
            if all(math.isfinite(value) for value in values):
                return values
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        pass
    # Existing generated maps already save the first registered base pose.
    try:
        with (directory / "trajectory.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        values = (float(row["x"]), float(row["y"]),
                  math.atan2(float(row["T10"]), float(row["T00"])))
        if all(math.isfinite(value) for value in values):
            return values
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        pass
    return None



def lanelet_ways(path, bays=None, obstacle_labels=None):
    """Read local map geometry and optionally collect bays and named obstacle outlines."""
    root = ET.parse(path).getroot()
    nodes = {}
    for node in root.findall("node"):
        tags = {tag.get("k"): tag.get("v") for tag in node.findall("tag")}
        if "local_x" in tags and "local_y" in tags:
            nodes[node.get("id")] = (float(tags["local_x"]), float(tags["local_y"]))
    ways = []
    for way in root.findall("way"):
        tags = {tag.get("k"): tag.get("v") for tag in way.findall("tag")}
        points = [nodes[nd.get("ref")] for nd in way.findall("nd") if nd.get("ref") in nodes]
        # The app can offer opposite headings without giving V5 an entry
        # direction. An explicit entry direction still takes precedence.
        yaw_key = "entry_yaw_rad" if "entry_yaw_rad" in tags else "facing_yaw_rad"
        if (bays is not None and tags.get("type") == "parking_space" and tags.get("name")
                and yaw_key in tags and len(points) == 5 and points[0] == points[-1]):
            bays[tags["name"]] = ParkingBay(tuple(points[:-1]), float(tags[yaw_key]),
                                            heading_only=yaw_key == "facing_yaw_rad")
            continue
        if len(points) >= 2:
            kind = "obstacle" if tags.get("type") == "obstacle" else "area" if tags.get("area") == "yes" else "line"
            if kind == "area" and tags.get("test_area") == "yes":
                kind = "test_area"
            outline = np.array(points)
            ways.append((outline, kind))
            if kind == "obstacle" and obstacle_labels is not None and tags.get("name", "").strip():
                # Round obstacles can specify a physical diameter inside the
                # mapped exclusion polygon. This tag is for display only.
                try:
                    diameter = float(tags.get("physical_diameter_m", 0))
                except (TypeError, ValueError):
                    diameter = 0
                if not 0 < diameter <= min(np.ptp(outline, axis=0)):
                    diameter = None
                obstacle_labels.append((outline, tags["name"].strip(), diameter))
    return ways


def raster(points, resolution=RASTER):
    """The map cloud seen from above as an RGBA image and its world rectangle (x, y, w, h).

    Brightness follows the highest point in each cell, so walls stand out from the floor."""
    xy, z = points[:, :2], points[:, 2]
    low = xy.min(axis=0) - resolution
    size = np.ceil((xy.max(axis=0) + resolution - low) / resolution).astype(int) + 1
    columns, rows = ((xy - low) / resolution).astype(int).T
    top = np.full((size[1], size[0]), -np.inf, dtype=np.float32)
    np.maximum.at(top, (rows, columns), z)
    seen = np.isfinite(top)
    span = max(float(np.ptp(z)), 1e-3)
    level = np.where(seen, np.clip((top - z.min()) / span, 0.0, 1.0), 0.0)
    image = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    for channel, (dim, bright) in enumerate(zip(theme.rgb(theme.BORDER), theme.rgb(theme.REAL))):
        image[..., channel] = (dim + (bright - dim) * level).astype(np.uint8)
    image[..., 3] = np.where(seen, 150 + 105 * level, 0).astype(np.uint8)
    return image, (float(low[0]), float(low[1]), size[0] * resolution, size[1] * resolution)


def display_points(points, display_mask):
    """Crop only the displayed cloud; the ROS localization cloud is untouched."""
    if display_mask is None:
        return points
    mask, origin, resolution = display_mask
    cells = np.floor((points[:, :2] - origin) / resolution).astype(np.int64)
    valid = ((cells[:, 0] >= 0) & (cells[:, 0] < mask.shape[1])
             & (cells[:, 1] >= 0) & (cells[:, 1] < mask.shape[0]))
    indexes = np.flatnonzero(valid)
    return points[indexes[mask[cells[indexes, 1], cells[indexes, 0]]]]


def load_display_mask(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            mask, origin, resolution = data["mask"], data["origin"], float(data["resolution"])
        if (mask.ndim == 2 and mask.dtype == bool and origin.shape == (2,)
                and np.all(np.isfinite(origin)) and np.isfinite(resolution) and resolution > 0):
            return mask, origin, resolution
    except (OSError, ValueError, KeyError):
        pass  # Older maps have no presentation mask.
    return None


def qimage(rgba):
    height, width = rgba.shape[:2]
    return QtGui.QImage(np.ascontiguousarray(rgba).tobytes(), width, height, 4 * width,
                        QtGui.QImage.Format_RGBA8888).copy()


def polygon(points):
    return QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in points])


def pen(color, width=1.0, alpha=255, style=None):
    result = QtGui.QPen(theme.color(color, alpha) if isinstance(color, str) else color, width)
    result.setCosmetic(True)  # width in screen pixels at any zoom
    result.setCapStyle(QtCore.Qt.RoundCap)
    result.setJoinStyle(QtCore.Qt.RoundJoin)
    if style is not None:
        result.setStyle(style)
    return result


def rgba(color, alpha=1.0):
    return QtGui.QColor.fromRgbF(color[0], color[1], color[2], color[3] * alpha)


def pose_matrix(pose):
    q, p = pose.orientation, pose.position
    x, y, z, w = q.x, q.y, q.z, q.w
    if x == y == z == w == 0.0:
        w = 1.0
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), p.x],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), p.y],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), p.z],
                     [0.0, 0.0, 0.0, 1.0]])


class MapView(QtWidgets.QWidget):
    followChanged = Signal(bool)
    toolChanged = Signal(str)            # "pose", "goal" or "" when none
    poseChosen = Signal(str, float, float, float)

    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge = bridge
        self.center = np.array([0.0, 0.0])
        self.scale = 60.0                # [px/m]
        self.follow = False
        self.trailer = True
        self.show_vehicle = True
        self.show_goal = False
        self.hitch_calibration = False
        self.presence = Presence()
        self.pedestrian_alignment = None
        self.frame = "map"               # base_link while recording: the scan around the vehicle, no map yet
        self.layers = dict.fromkeys(LAYERS, True)
        self.tool = ""
        self._anchor = self._cursor = None
        self._pan = None
        self._mouse_position = None
        self._models = {}                # role -> (urdf, VehicleModel)
        self._map_version = -1
        self._map_image = self._map_rect = None
        self._lanelet_name = None
        self._lanelet_version = None
        self.spots = {}
        self.bays = {}
        self.spot_preview = None
        self._spots_path = None
        self._spots_version = None
        self._spots_check = 0.0
        self._display_mask = None
        self._recording_start = None
        self._ways = []
        self._obstacle_labels = []
        self._framed = False
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMinimumSize(400, 300)
        self.brand_card = QtWidgets.QFrame(self)
        self.brand_card.setObjectName("brandCard")
        self.brand_card.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        brand = QtWidgets.QHBoxLayout(self.brand_card)
        brand.setContentsMargins(12, 9, 12, 10)
        brand.setSpacing(8)
        logo = QtWidgets.QLabel()
        logo.setPixmap(QtGui.QPixmap(str(theme.ASSETS / "modulo-icon-128.png")).scaled(
            44, 44, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        logo.setAccessibleName("modulo logo")
        wordmark = QtWidgets.QLabel("modulo")
        wordmark.setObjectName("brandWordmark")
        brand.addWidget(logo)
        brand.addWidget(wordmark)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.brand_card.adjustSize()
        self.brand_card.move(self.width() - self.brand_card.width() - 16,
                             self.height() - self.brand_card.height() - 16)

    # ------------------------------------------------------------ public

    def set_layer(self, name, on):
        self.layers[name] = on
        self.update()

    def clear_map(self):
        self.bridge.clear_map()
        self.show_goal = False
        self._anchor = self._cursor = None
        self.set_tool("")

    def set_follow(self, on):
        if on != self.follow:
            self.follow = on
            self.followChanged.emit(on)
        self.update()

    def set_tool(self, tool):
        self.tool = tool or ""
        self._anchor = None
        self.setCursor(QtCore.Qt.CrossCursor if self.tool else QtCore.Qt.ArrowCursor)
        self.toolChanged.emit(self.tool)
        self.setFocus()
        self.update()

    def set_frame(self, frame):
        """Draw the map ("map"), or only the live LiDAR around the vehicle ("base_link")."""
        if frame == self.frame:
            return
        self.frame = frame
        self.set_follow(False)
        if frame == "base_link":
            self.center = np.array([-1.0, 0.0] if self.hitch_calibration else [0.4, 0.0])
            self.scale = max(self.width(), 400) / (5.0 if self.hitch_calibration else SCAN_WIDTH)
        self.update()

    def frame_vehicle(self):
        """Follow the vehicle with about FRAME_WIDTH metres across the view."""
        self.scale = max(self.width(), 400) / FRAME_WIDTH
        self.set_follow(True)

    def fit_map(self):
        rects = []
        if self._map_rect is not None:
            rects.append(self._map_rect)
        for points, _ in self._ways:
            low, high = points.min(axis=0), points.max(axis=0)
            rects.append((low[0], low[1], high[0] - low[0], high[1] - low[1]))
        if not rects:
            return
        x0 = min(r[0] for r in rects)
        y0 = min(r[1] for r in rects)
        x1 = max(r[0] + r[2] for r in rects)
        y1 = max(r[1] + r[3] for r in rects)
        self.set_follow(False)
        self.center = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
        self.scale = 0.92 * min(self.width() / max(x1 - x0, 1.0), self.height() / max(y1 - y0, 1.0))
        self.update()

    def refresh_spots(self):
        """Captures and their lanelet boxes can be saved at different times."""
        self._spots_check = time.monotonic() + 0.5
        path = self._spots_path.with_name("lanelet2_map.osm")
        try:
            stat = path.stat()
            version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if version != self._lanelet_version:
                bays, labels = {}, []
                ways = lanelet_ways(path, bays, labels)
                self._ways, self.bays, self._obstacle_labels = ways, bays, labels
                self._lanelet_version = version
                self.spot_preview = None
        except FileNotFoundError:
            # A legacy map can have captures alone. Never downgrade a loaded
            # bay to a single-heading goal during a map replacement.
            if self._lanelet_version is not None:
                return False
        except (OSError, ET.ParseError, KeyError, TypeError, ValueError):
            # Keep the last complete drawing but block dispatch until readable.
            return False
        try:
            version = self._spots_path.stat().st_mtime_ns
            if version != self._spots_version:
                self.spots = load_spots(self._spots_path, self._lanelet_name)["spots"]
                self._spots_version = version
        except (OSError, ValueError):
            self.spots = {}
            self._spots_version = None
        return True

    def refresh(self, map_name=None):
        """Pick up new map data and models, move with the vehicle, and repaint."""
        bridge = self.bridge
        if map_name and map_name != self._lanelet_name:
            self._lanelet_name = map_name
            self._framed = False  # fit the newly chosen map
            self._lanelet_version = None
            self._ways = []
            self._obstacle_labels = []
            self.bays = {}
            self.spots = {}
            self.spot_preview = None
            self._spots_path = spots_path(map_name)
            self._spots_version = None
            self._spots_check = 0.0
            self._display_mask = load_display_mask(self._spots_path.parent / "display_mask.npz")
            self._recording_start = load_recording_start(self._spots_path.parent)
            self._map_version = -1  # re-crop even when only the selected map changed
        if self._spots_path and time.monotonic() >= self._spots_check:
            self.refresh_spots()
        if bridge.map_version != self._map_version and bridge.map_cloud is not None:
            self._map_version = bridge.map_version
            points = display_points(bridge.map_cloud[1], self._display_mask)
            self._map_image = self._map_rect = None
            if len(points):
                image, self._map_rect = raster(points)
                self._map_image = qimage(image)
        for role, urdf in bridge.descriptions.items():
            if urdf and (role not in self._models or self._models[role][0] != urdf):
                try:
                    self._models[role] = (urdf, VehicleModel(urdf))
                except Exception:  # a malformed description must not stop the window
                    self._models.pop(role, None)
        if self.frame == "map" and not self._framed and (self._ways or self._map_image is not None) and self.width() > 200:
            if bridge.transform("map", "base_link") is None:
                self.fit_map()  # no vehicle yet: show the whole map
            self._framed = True
        if self.follow:
            base = bridge.transform(self.frame, "base_link")
            if base is not None:
                ahead = -1.2 if self.trailer else 0.4  # centre of the whole vehicle
                self.center = base[:2, 3] + ahead * base[:2, 0]
        self.update()

    # ------------------------------------------------------------ coordinates

    def world_transform(self):
        transform = QtGui.QTransform()
        transform.translate(self.width() / 2.0, self.height() / 2.0)
        transform.scale(self.scale, -self.scale)
        transform.translate(-self.center[0], -self.center[1])
        return transform

    def to_world(self, point):
        mapped = self.world_transform().inverted()[0].map(QtCore.QPointF(point))
        return np.array([mapped.x(), mapped.y()])

    def visible_rect(self):
        corners = np.array([self.to_world(QtCore.QPointF(x, y)) for x in (0, self.width()) for y in (0, self.height())])
        return corners.min(axis=0), corners.max(axis=0)

    # ------------------------------------------------------------ painting

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(), theme.color(theme.SURFACE))
        painter.setTransform(self.world_transform())
        low, high = self.visible_rect()
        self._grid(painter, low, high)
        if self.frame != "map":
            if self.layers["LiDAR"]:
                self._lidar(painter)
                self._obstacles(painter)
            if self.layers["Vehicle"] and self.show_vehicle:
                if not self._model(painter, "vehicle", "", alpha=1.0):
                    self._vehicle_marker(painter)
        else:
            self._map_layers(painter)
        if self.hitch_calibration:
            self._hitch_detection(painter)
        self._tool_arrow(painter)
        painter.resetTransform()
        self._people(painter)
        self._overlay(painter)
        painter.end()

    def pedestrian_points(self, now=None):
        """Only fresh positions with a registration for this map and exact input frame."""
        alignment = self.pedestrian_alignment
        points = self.presence.positions(now)
        if (self.frame != "map" or not self.layers["People"] or alignment is None
                or not alignment.matches(self._lanelet_name, self.presence.frame_id)
                or points is None or not points):
            return np.empty((0, 2))
        return alignment.apply(points)

    def _people(self, painter):
        circles = self.pedestrian_collision_circles()
        for circle in circles:
            x, y, radius = circle['x'], circle['y'], circle['radius_m']
            rect = self.world_transform().mapRect(QtCore.QRectF(x-radius, y-radius, 2*radius, 2*radius))
            painter.setPen(pen(theme.WARN, 2.0))
            painter.setBrush(theme.color(theme.WARN, 28))
            painter.drawEllipse(rect)
            painter.setPen(theme.color(theme.WARN))
            painter.drawText(rect.topLeft()+QtCore.QPointF(0, -5), f"Person · {radius:.2f} m radius")
        # Older supervisors can still report rectangular geometry.
        for box in self.pedestrian_collision_boxes():
            rect = self.world_transform().mapRect(QtCore.QRectF(
                box['xmin'], box['ymin'], box['xmax']-box['xmin'], box['ymax']-box['ymin']))
            painter.setPen(pen(theme.WARN, 2.0))
            painter.setBrush(theme.color(theme.WARN, 28))
            painter.drawRect(rect)
            painter.setPen(theme.color(theme.WARN))
            painter.drawText(rect.topLeft()+QtCore.QPointF(0, -5), "Person collision box")
        # Fixed pixel size keeps both the silhouette and its tag readable at any zoom.
        for x, y in self.pedestrian_points():
            position = self.world_transform().map(QtCore.QPointF(x, y))
            painter.save()
            painter.translate(position)
            painter.setPen(pen(theme.WARN, 2.5))
            painter.setBrush(theme.color(theme.WINDOW))
            if not circles:
                painter.drawEllipse(QtCore.QPointF(0, 0), 13, 13)
            painter.setBrush(theme.color(theme.WARN))
            painter.drawEllipse(QtCore.QPointF(0, -6), 3, 3)
            for ax, ay, bx, by in ((0, -2, 0, 4), (-5, 1, 5, 1), (0, 4, -4, 9), (0, 4, 4, 9)):
                painter.drawLine(QtCore.QPointF(ax, ay), QtCore.QPointF(bx, by))
            tag = QtCore.QRectF(17, -11, 58, 22)
            painter.setPen(pen(theme.WARN, 1))
            painter.setBrush(theme.color(theme.WINDOW))
            painter.drawRoundedRect(tag, 4, 4)
            painter.setPen(theme.color(theme.TEXT))
            painter.drawText(tag, QtCore.Qt.AlignCenter, "Person")
            painter.restore()

    def _pedestrian_collision_data(self):
        """Applied geometry, only for this map and vehicle selection."""
        latest = getattr(self.bridge, 'pedestrian_decision', None)
        data = latest.value if latest is not None and latest.fresh(.3) else None
        if (self.frame != 'map' or not self.layers['People'] or not data
                or data.get('map_id') != self._lanelet_name
                or data.get('trailer') != self.trailer):
            return {}
        return data

    def pedestrian_collision_circles(self):
        return tuple(self._pedestrian_collision_data().get('retained_circles', ()))

    def pedestrian_collision_boxes(self):
        data = self._pedestrian_collision_data()
        if data.get('retained_circles'):
            return ()
        return tuple(data.get('retained_boxes', ()))

    def _map_layers(self, painter):
        overlays = getattr(self.bridge, 'pose_overlays_visible', True)
        if self.layers["Map"]:
            self._lanelets(painter, areas=True)
            if self._map_image is not None:
                x, y, w, h = self._map_rect
                painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
                painter.drawImage(QtCore.QRectF(x, y, w, h), self._map_image)
            self._lanelets(painter, areas=False)
            if self._obstacle_labels:
                # Align nearby labels below the test area so they don't obscure its edge.
                bottom = max((painter.transform().map(QtCore.QPointF(0, points[:, 1].min())).y()
                              for points, kind in self._ways if kind == "test_area"), default=0)
                for outline, name, diameter in self._obstacle_labels:
                    self._obstacle_label(painter, outline, name, bottom, diameter)
            if self.trailer:
                for name, spot in self.spots.items():
                    if spot is not None:
                        self._parking_spot(painter, name, spot)
        if self.layers["Paths"] and overlays:
            self._path(painter, "trailer", theme.TRAILER, 3.0)
            self._path(painter, "planned", theme.REFERENCE, 3.0)
        if self.layers["Debug"] and overlays:
            self._markers(painter, DEBUG_TOPICS)
        if self.layers["LiDAR"]:
            self._lidar(painter)
            self._obstacles(painter)
        if self.layers["Goal"] and self.show_goal and overlays:
            self._model(painter, "goal", "goal/", alpha=0.35)
        if self.layers["Vehicle"] and self.show_vehicle:
            self._model(painter, "vehicle", "", alpha=1.0)
            self._markers(painter, ("/viz/vehicle",))
        if self.layers["Prediction"] and overlays:
            self._path(painter, "prediction", theme.PREDICTION, 4.0)

        if self.layers["Map"] and not (self.trailer and self.bays):
            self._start_marker(painter)

    def _obstacle_label(self, painter, outline, name, bottom, diameter):
        # Draw over the static cloud, below live overlays. Keep text upright at any zoom.
        painter.save()
        shape = painter.transform().map(polygon(outline))
        bounds = shape.boundingRect()
        painter.resetTransform()
        if diameter is not None:
            painter.setPen(pen(theme.WARN, 1.5, 190, QtCore.Qt.DashLine))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawPolygon(shape)
            radius = self.scale * diameter / 2
            painter.setPen(pen(theme.WARN, 2))
            painter.setBrush(theme.color(theme.WARN, 48))
            painter.drawEllipse(bounds.center(), radius, radius)
            name = f"{name} · Ø{diameter * 100:g} cm"
        else:
            painter.setPen(pen(theme.WARN, 2))
            painter.setBrush(theme.color(theme.WARN, 32))
            painter.drawPolygon(shape)
        if self.scale >= 18:
            anchor = QtCore.QPointF(bounds.center().x(), bounds.bottom())
            metrics = painter.fontMetrics()
            width = metrics.horizontalAdvance(name) + 16
            top = anchor.y() + 16
            if top < bottom + 12 < min(anchor.y() + 100, self.height() - metrics.height() - 8):
                top = bottom + 12
            label = QtCore.QRectF(anchor.x() - width / 2, top, width, metrics.height() + 6)
            painter.setPen(pen(theme.WARN, 1.5))
            painter.drawLine(anchor, QtCore.QPointF(anchor.x(), label.top()))
            painter.setBrush(theme.color(theme.WINDOW, 240))
            painter.drawRoundedRect(label, 4, 4)
            painter.drawText(label, QtCore.Qt.AlignCenter, name)
        painter.restore()

    def _parking_spot(self, painter, name, spot):
        bay = self.bays.get(name)
        painter.save()
        painter.setPen(pen(theme.BAD, 2))
        painter.setBrush(theme.color(theme.BAD, 22))
        if bay:
            painter.drawPolygon(polygon(bay.corners))
            label = painter.transform().map(QtCore.QPointF(*bay.center))
            if self.spot_preview and self.spot_preview[0] == name:
                painter.translate(*bay.center)
                painter.rotate(math.degrees(self.spot_preview[1]))
                painter.setPen(pen(theme.BAD, 3))
                painter.drawLine(QtCore.QPointF(1.05, 0), QtCore.QPointF(1.95, 0))
                painter.drawPolyline(polygon([(1.72, -.17), (1.95, 0), (1.72, .17)]))
        else:
            # Older captures store only the trailer dimensions. Include the
            # Hunter's nose and width, with the same 10 cm as the named bays.
            front = max(spot["front"], 2.82 + .28 + .65 + .30) + .10
            rear = spot["rear"] + .10
            width = max(spot["width"], .74) + .20
            painter.translate(spot["x"], spot["y"])
            painter.rotate(math.degrees(spot["yaw"]))
            painter.drawRect(QtCore.QRectF(-rear, -width / 2, rear + front, width))
            label = painter.transform().map(QtCore.QPointF((front - rear) / 2, 0))
        painter.resetTransform()
        rect = QtCore.QRectF(label.x()-38, label.y()-11, 76, 22)
        painter.drawText(rect, QtCore.Qt.AlignCenter, name)
        painter.restore()

    def _start_marker(self, painter):
        if self._recording_start is None:
            return
        x, y, yaw = self._recording_start
        point = self.world_transform().map(QtCore.QPointF(x, y))
        painter.save()
        painter.resetTransform()  # Keep the marker and label readable at any zoom.
        painter.translate(point)
        painter.rotate(-math.degrees(yaw))
        painter.setPen(pen(theme.LINK, 2.5))
        painter.drawLine(QtCore.QPointF(0, 0), QtCore.QPointF(30, 0))
        painter.drawPolyline(polygon([[23, -5], [30, 0], [23, 5]]))
        painter.setBrush(theme.color(theme.WINDOW))
        painter.drawEllipse(QtCore.QPointF(0, 0), 7, 7)
        painter.resetTransform()
        label = QtCore.QRectF(point.x() + 12, point.y() + (-38 if self._obstacle_labels else 12), 138, 26)
        painter.fillRect(label, theme.color(theme.WINDOW, 235))
        painter.setPen(theme.color(theme.LINK))
        painter.drawText(label, QtCore.Qt.AlignCenter, "Recording start")
        painter.restore()

    def _grid(self, painter, low, high):
        step = 1.0 if self.scale >= 18 else 5.0
        for major in (False, True):
            spacing = 5.0 * step if major else step
            painter.setPen(pen(theme.BORDER, 1.0, 150 if major else 65))
            for x in np.arange(math.floor(low[0] / spacing) * spacing, high[0] + spacing, spacing):
                painter.drawLine(QtCore.QPointF(x, low[1]), QtCore.QPointF(x, high[1]))
            for y in np.arange(math.floor(low[1] / spacing) * spacing, high[1] + spacing, spacing):
                painter.drawLine(QtCore.QPointF(low[0], y), QtCore.QPointF(high[0], y))

    def _lanelets(self, painter, areas):
        for points, kind in self._ways:
            if areas and kind in ("area", "test_area"):
                painter.setPen(pen(theme.BORDER, 1.5))
                painter.setBrush(theme.color(theme.SURFACE))
                painter.drawPolygon(polygon(points))
            elif areas and kind == "obstacle":
                # The dashed planning boundary must not have a solid line beneath it.
                if any(points is outline and diameter for outline, _, diameter in self._obstacle_labels):
                    continue
                painter.setPen(pen(theme.MUTED, 1.5))
                painter.setBrush(theme.color(theme.BORDER, 80))
                painter.drawPolygon(polygon(points))
            elif not areas and kind == "test_area":
                painter.setPen(pen(theme.TEXT, 2.25))
                painter.drawPolyline(polygon(points))
            elif not areas and kind == "line":
                painter.setPen(pen(theme.MUTED, 1.5))
                painter.drawPolyline(polygon(points))
        painter.setBrush(QtCore.Qt.NoBrush)

    def _path(self, painter, name, color, width):
        latest = self.bridge.paths[name]
        if latest.value is None or len(latest.value) < 2:
            return
        painter.setPen(pen(color, width, 235))
        painter.drawPolyline(polygon(latest.value))

    def _lidar(self, painter):
        if not self.bridge.lidar.fresh(1.0):
            return
        frame, points = self.bridge.lidar.value
        transform = self.bridge.transform(self.frame, frame)
        if transform is None or not len(points):
            return
        xy = points @ transform[:2, :3].T + transform[:2, 3]
        painter.setPen(pen(theme.REAL, 2.0, 140))
        painter.drawPoints(polygon(xy))

    def _obstacles(self, painter):
        """The LiDAR points the collision stop checks (no floor, truck or trailer)."""
        latest = getattr(self.bridge, "obstacles", None)
        if latest is None or not latest.fresh(1.0):
            return
        frame, points = latest.value
        transform = self.bridge.transform(self.frame, frame)
        if transform is None or not len(points):
            return
        xy = points @ transform[:2, :3].T + transform[:2, 3]
        painter.setPen(pen(theme.BAD, 4.0, 220))
        painter.drawPoints(polygon(xy))

    def _vehicle_marker(self, painter):
        """The truck's rear axle (base_link) and heading, where the live scan is centred."""
        painter.setPen(pen(theme.VEHICLE_FALLBACK, 2.0))
        painter.setBrush(theme.color(theme.VEHICLE_FALLBACK, 70))
        painter.drawPolygon(polygon([(1.0, 0.0), (-0.15, 0.37), (0.1, 0.0), (-0.15, -0.37)]))
        painter.setBrush(QtCore.Qt.NoBrush)

    def _hitch_detection(self, painter):
        latest = getattr(self.bridge, 'hitch_points', None)
        if latest is None or not latest.fresh(0.5):
            return
        frame, points = latest.value
        transform = self.bridge.transform(self.frame, frame)
        if transform is None:
            return
        xy = points @ transform[:2, :3].T + transform[:2, 3]
        painter.setPen(pen(theme.REAL, 4.0))
        painter.drawPoints(polygon(xy))
        status = getattr(self.bridge, 'hitch_calibration', None)
        if status is not None and status.fresh(0.5) and status.value.get('roi_bounds'):
            x0, x1, y0, y1, z0, z1 = status.value['roi_bounds']
            corners = np.array([[x0, y0, (z0 + z1) / 2], [x1, y0, (z0 + z1) / 2],
                                [x1, y1, (z0 + z1) / 2], [x0, y1, (z0 + z1) / 2]])
            outline = corners @ transform[:2, :3].T + transform[:2, 3]
            painter.setPen(pen(theme.LINK, 1.5, style=QtCore.Qt.DashLine))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawPolygon(polygon(outline))

    def _model(self, painter, role, prefix, alpha):
        entry = self._models.get(role)
        if entry is None:
            return False
        model = entry[1]
        transforms = {link: self.bridge.transform(self.frame, prefix + link) for link in model.links}
        outlines = model.outlines(transforms)
        for _, outline, color in outlines:
            fill = rgba(color, alpha)
            painter.setBrush(fill)
            painter.setPen(pen(fill.darker(160), 1.0))
            painter.drawPolygon(polygon(outline))
        # From above the body hides the wheels: show them through it, so steering is visible.
        for link, outline, color in outlines:
            if "wheel" in link:
                painter.setBrush(rgba(color, 0.55 * alpha))
                painter.setPen(pen(rgba(color, alpha), 1.0))
                painter.drawPolygon(polygon(outline))
        painter.setBrush(QtCore.Qt.NoBrush)
        return bool(outlines)

    def _markers(self, painter, topics):
        for (topic, _, _), marker in list(self.bridge.markers.items()):
            if topic not in topics:
                continue
            frame = marker.header.frame_id or "map"
            transform = np.eye(4) if frame == self.frame else self.bridge.transform(self.frame, frame)
            if transform is None:
                continue
            transform = transform @ pose_matrix(marker.pose)
            # Vehicle-state markers flag stale hitch feedback. Planner overlays are categorical.
            series = (theme.LINK, theme.SIM, theme.REAL, theme.MUTED)
            name = theme.BAD if topic == "/viz/vehicle" else series[marker.id % len(series)]
            color = theme.color(name, round(255 * (marker.color.a or 1.0)))
            points = np.array([(p.x, p.y, p.z, 1.0) for p in marker.points]).reshape(-1, 4)
            xy = (points @ transform.T)[:, :2] if len(points) else points[:, :2]
            width = max(marker.scale.x * self.scale, 1.5)
            if marker.type == marker.LINE_STRIP and len(xy) >= 2:
                painter.setPen(pen(color, width))
                painter.drawPolyline(polygon(xy))
            elif marker.type == marker.LINE_LIST:
                painter.setPen(pen(color, width))
                for start, end in zip(xy[0::2], xy[1::2]):
                    painter.drawLine(QtCore.QPointF(*start), QtCore.QPointF(*end))
            elif marker.type in (marker.POINTS, marker.SPHERE_LIST, marker.CUBE_LIST):
                painter.setPen(pen(color, max(width, 3.0)))
                painter.drawPoints(polygon(xy))
            elif marker.type in (marker.CUBE, marker.CYLINDER, marker.SPHERE):
                sx, sy = marker.scale.x / 2.0, marker.scale.y / 2.0
                corners = np.array([[-sx, -sy, 0, 1], [sx, -sy, 0, 1], [sx, sy, 0, 1], [-sx, sy, 0, 1]]) @ transform.T
                painter.setPen(pen(color, 1.0))
                painter.setBrush(color)
                if marker.type == marker.CUBE:
                    painter.drawPolygon(polygon(corners[:, :2]))
                else:
                    painter.drawEllipse(QtCore.QPointF(*transform[:2, 3]), sx, sy)
                painter.setBrush(QtCore.Qt.NoBrush)

    def _tool_arrow(self, painter):
        if not (self.tool and self._anchor is not None and self._cursor is not None):
            return
        heading = self._cursor - self._anchor
        if np.hypot(*heading) < 1e-6:
            heading = np.array([1.0, 0.0])
        direction = heading / np.hypot(*heading)
        length = max(np.hypot(*(self._cursor - self._anchor)), 1.0)
        tip = self._anchor + direction * length
        normal = np.array([-direction[1], direction[0]])
        color = theme.SIM if self.tool == "pose" else theme.LINK
        painter.setPen(pen(color, 3.0))
        painter.drawLine(QtCore.QPointF(*self._anchor), QtCore.QPointF(*tip))
        head = 0.25 * min(length, 2.0)
        painter.setBrush(theme.color(color))
        painter.drawPolygon(polygon([tip, tip - direction * head + normal * head * 0.5,
                                     tip - direction * head - normal * head * 0.5]))
        painter.drawEllipse(QtCore.QPointF(*self._anchor), 0.06, 0.06)
        painter.setBrush(QtCore.Qt.NoBrush)

    def _overlay(self, painter):
        """Scale bar, tool hint, and a hint when there is nothing to show yet."""
        nice = [0.5, 1, 2, 5, 10, 20, 50]
        metres = next((m for m in nice if m * self.scale >= 70), nice[-1])
        x, y = 16.0, self.height() - 18.0
        bar = metres * self.scale
        painter.setPen(pen(theme.MUTED, 2.0))
        painter.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x + bar, y))
        for end in (x, x + bar):
            painter.drawLine(QtCore.QPointF(end, y - 4), QtCore.QPointF(end, y + 4))
        painter.drawText(QtCore.QPointF(x + bar + 8, y + 4), f"{metres:g} m")
        if self._mouse_position is not None:
            mx, my = self.to_world(self._mouse_position)
            painter.drawText(QtCore.QRectF(0, self.brand_card.y() - 30, self.width() - 16, 24),
                             QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                             f"{self.frame}  x {mx:.2f} m   y {my:.2f} m")
        if self.tool:
            text = ("Initial pose" if self.tool == "pose" else "Goal") + \
                ": press at the position, drag towards the heading. Esc cancels."
            painter.setPen(theme.color(theme.TEXT))
            painter.drawText(QtCore.QRectF(0, 12, self.width(), 24), QtCore.Qt.AlignHCenter, text)
        hint = ""
        if self.hitch_calibration:
            painter.setPen(theme.color(theme.MUTED))
            painter.drawText(QtCore.QRectF(0, 12, self.width(), 24), QtCore.Qt.AlignHCenter,
                             "Hitch calibration: green points = trailer detection; dashed box = detection region.")
            selected = getattr(self.bridge, 'hitch_points', None)
            if selected is None or not selected.fresh(0.5):
                hint = "Waiting for trailer detection…"
        elif self.frame != "map":
            painter.setPen(theme.color(theme.MUTED))
            painter.drawText(QtCore.QRectF(0, 12, self.width(), 24), QtCore.Qt.AlignHCenter,
                             "Live LiDAR around the vehicle. The map is made from the recording afterwards.")
            if not self.bridge.lidar.fresh(1.0):
                hint = "Waiting for the LiDAR…"
        elif self._map_image is None and not self._ways:
            hint = "Choose a setup and press Start to load the map."
        if hint:
            painter.setPen(theme.color(theme.MUTED))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, hint)

    # ------------------------------------------------------------ mouse

    def wheelEvent(self, event):
        factor = 1.0015 ** event.angleDelta().y()
        position = event.position()
        before = self.to_world(position)
        self.scale = float(np.clip(self.scale * factor, 2.0, 2000.0))
        if not self.follow:  # keep the point under the cursor in place
            self.center += before - self.to_world(position)
        self.update()

    def mousePressEvent(self, event):
        position = event_position(event)
        if event.button() == QtCore.Qt.RightButton and self.tool:
            self.set_tool("")
        elif event.button() == QtCore.Qt.LeftButton and self.tool:
            self._anchor = self._cursor = self.to_world(position)
        elif event.button() in (QtCore.Qt.LeftButton, QtCore.Qt.MiddleButton):
            self._pan = position
            self.setCursor(QtCore.Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        position = event_position(event)
        self._mouse_position = position
        self.update()
        if self.tool and self._anchor is not None:
            self._cursor = self.to_world(position)
            self.update()
        elif self._pan is not None:
            delta = position - self._pan
            self._pan = position
            self.set_follow(False)
            self.center -= np.array([delta.x(), -delta.y()]) / self.scale
            self.update()

    def leaveEvent(self, event):
        self._mouse_position = None
        self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.tool and self._anchor is not None and event.button() == QtCore.Qt.LeftButton:
            heading = self.to_world(event_position(event)) - self._anchor
            yaw = math.atan2(heading[1], heading[0]) if np.hypot(*heading) > 1e-6 else 0.0
            self.poseChosen.emit(self.tool, float(self._anchor[0]), float(self._anchor[1]), yaw)
            self.set_tool("")
        elif self._pan is not None:
            self._pan = None
            self.setCursor(QtCore.Qt.CrossCursor if self.tool else QtCore.Qt.ArrowCursor)

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape and self.tool:
            self.set_tool("")
        else:
            super().keyPressEvent(event)
