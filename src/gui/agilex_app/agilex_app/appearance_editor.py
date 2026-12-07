"""Appearance presets, local mesh import, colours and a live visual preview."""
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from agilex_bringup.appearance import default_appearance, validate_appearance
from agilex_bringup.vehicle_profiles import axle_name, axle_positions, robot_description, stack_root
from .model import VehicleModel, hull2d, mesh_hull, origin_matrix
from .qt import QtCore, QtGui, QtWidgets, Signal
from . import theme


class AppearancePreview(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.visuals, self.error, self.identity = [], "", None
        self.setMinimumHeight(260)

    def set_profile(self, profile, trailer=False):
        identity = json.dumps((profile, trailer), sort_keys=True)
        if identity == self.identity:
            return
        self.identity, self.visuals, self.error = identity, [], ""
        try:
            urdf = robot_description(profile, static=True, trailer=trailer)
            root = ET.fromstring(urdf)
            transforms = {"base_link": np.eye(4)}
            pending = list(root.findall("joint"))
            while pending:
                available = [joint for joint in pending if joint.find("parent").get("link") in transforms]
                if not available:
                    raise ValueError("Appearance has disconnected links")
                for joint in available:
                    transforms[joint.find("child").get("link")] = transforms[joint.find("parent").get("link")] @ origin_matrix(joint.find("origin"))
                    pending.remove(joint)
            sensors = {sensor["name"] for sensor in profile["sensors"]}
            self.visuals = [(name, (transforms[name] @ points)[:3].T, color)
                            for name, points, color in VehicleModel(urdf).visuals if name not in sensors]
        except Exception as error:
            self.error = f"Cannot preview appearance: {error}"
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(), theme.color(theme.WINDOW))
        if self.error or not self.visuals:
            painter.setPen(theme.color(theme.MUTED))
            painter.drawText(self.rect().adjusted(12, 12, -12, -12), QtCore.Qt.TextWordWrap,
                             self.error or "Choose an appearance")
            return
        for index, (axes, title) in enumerate((((0, 1), "TOP"), ((0, 2), "SIDE"))):
            panel = QtCore.QRectF(10, index * self.height() / 2 + 8, self.width() - 20, self.height() / 2 - 16)
            painter.setPen(theme.color(theme.MUTED))
            painter.drawText(panel.adjusted(0, 0, 0, 0), QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop, title)
            all_points = np.vstack([points[:, axes] for _, points, _ in self.visuals])
            low, high = all_points.min(axis=0), all_points.max(axis=0)
            size = np.maximum(high - low, .05)
            scale = min((panel.width() - 16) / size[0], (panel.height() - 30) / size[1])
            centre = (low + high) / 2
            # Wheels are painted last so they remain visible beneath the body.
            visuals = sorted(self.visuals, key=lambda item: ("_wheel" in item[0], item[1][:, 2].max()))
            for name, points, color in visuals:
                outline = hull2d(points[:, axes])
                polygon = QtGui.QPolygonF([QtCore.QPointF(panel.center().x() + (x - centre[0]) * scale,
                    panel.center().y() + 8 - (y - centre[1]) * scale) for x, y in outline])
                fill = QtGui.QColor.fromRgbF(*color)
                painter.setBrush(fill)
                painter.setPen(QtGui.QPen(fill.lighter(135), 1.))
                painter.drawPolygon(polygon)


class AppearanceEditor(QtWidgets.QWidget):
    changed = Signal(object)

    def __init__(self):
        super().__init__()
        self.loading, self.current, self.profile = False, default_appearance(), None
        self.presets, self.custom = [], None
        form = QtWidgets.QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.preset = QtWidgets.QComboBox()
        self.preset.addItem("Primitive body and wheels", "")
        for path in sorted((stack_root() / "config/appearances").glob("*.json")):
            try:
                value = validate_appearance(json.loads(path.read_text()))
                self.presets.append(value)
                self.preset.addItem(value["name"], str(path))
            except (ValueError, OSError):
                continue
        self.preset.currentIndexChanged.connect(self._preset_changed)
        form.addRow("Appearance", self.preset)
        self.colors = {}
        for role, label in (("body", "Body colour"), ("wheels", "Wheel colour")):
            button = QtWidgets.QPushButton()
            button.clicked.connect(lambda _, role=role: self._choose_color(role))
            self.colors[role] = button
            form.addRow(label, button)
        row = QtWidgets.QHBoxLayout()
        for label, callback in (("Load…", self._load), ("Export…", self._export)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(callback)
            row.addWidget(button)
        form.addRow("Appearance file", row)
        for role, label in (("body", "Body mesh…"), ("wheels", "Wheel mesh…")):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda _, role=role: self._choose_mesh(role))
            form.addRow("Import COLLADA", button)
        self.preview = AppearancePreview()
        form.addRow(self.preview)
        note = QtWidgets.QLabel("Appearance changes the displayed model. Geometry and Limits still define motion and clearance. Imported meshes use X forward, Y left, Z up; wheel meshes use Z as the axle. Load an appearance JSON for calibrated mesh offsets.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        form.addRow(note)

    @staticmethod
    def _asset_identity(value):
        value = deepcopy(value)
        value.pop("name", None)
        for role in ("body", "wheels"):
            value.get(role, {}).pop("color", None)
        return value

    def set_value(self, value, profile):
        self.loading = True
        self.current = deepcopy(value if value is not None else default_appearance())
        self.profile = deepcopy(profile)
        index = 0
        if self.current.get("body", {}).get("mesh") or self.current.get("wheels", {}).get("meshes"):
            index = next((i + 1 for i, preset in enumerate(self.presets)
                          if self._asset_identity(preset) == self._asset_identity(self.current)), -1)
            if index < 0:
                index = self.preset.findData("__custom__")
                if index < 0:
                    self.preset.addItem("Custom appearance", "__custom__")
                    index = self.preset.count() - 1
                self.custom = deepcopy(self.current)
        self.preset.setCurrentIndex(index)
        self._redraw()
        self.loading = False

    def update_profile(self, profile):
        self.profile = deepcopy(profile)
        self._redraw()

    def _redraw(self):
        for role, button in self.colors.items():
            color = self.current.get(role, {}).get("color", default_appearance()[role]["color"])
            qcolor = QtGui.QColor.fromRgbF(*color)
            button.setText(qcolor.name())
            button.setStyleSheet(f"border-left: 18px solid {qcolor.name()};")
        if self.profile is not None:
            preview = deepcopy(self.profile)
            preview["appearance"] = self.current
            self.preview.set_profile(preview)

    def _emit(self):
        validate_appearance(self.current)
        self._redraw()
        self.changed.emit(deepcopy(self.current))

    def _preset_changed(self, index):
        if self.loading:
            return
        if self.preset.itemData(index) == "__custom__":
            self.current = deepcopy(self.custom)
        else:
            self.current = deepcopy(self.presets[index - 1]) if index > 0 else default_appearance()
        self._emit()

    def set_color(self, role, color):
        candidate = deepcopy(self.current)
        candidate.setdefault(role, {})["color"] = list(color)
        validate_appearance(candidate)
        self.current = candidate
        self._emit()

    def _choose_color(self, role):
        color = self.current.get(role, {}).get("color", default_appearance()[role]["color"])
        selected = QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*color), self,
                                                   "Choose colour", QtWidgets.QColorDialog.ShowAlphaChannel)
        if selected.isValid():
            self.set_color(role, selected.getRgbF())

    def _load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load appearance or vehicle profile", str(stack_root() / "config"), "JSON (*.json)")
        if path:
            try:
                data = json.loads(Path(path).read_text())
                if not isinstance(data, dict):
                    raise ValueError("Appearance file must contain a JSON object")
                value = validate_appearance(data.get("appearance", default_appearance()) if "kinematics" in data else data)
                self.set_value(value, self.profile)
                self._emit()
            except (ValueError, OSError) as error:
                QtWidgets.QMessageBox.warning(self, "Cannot load appearance", str(error))

    def _export(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export appearance", str(stack_root() / "config/appearances/appearance.json"), "JSON (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps(self.current, indent=2) + "\n")
            except OSError as error:
                QtWidgets.QMessageBox.warning(self, "Cannot export appearance", str(error))

    def _choose_mesh(self, role):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import mesh", "", "COLLADA mesh (*.dae)")
        if not path or self.profile is None:
            return
        try:
            points = mesh_hull(path)
            low, high = points.min(axis=0), points.max(axis=0)
            span, centre = high - low, (high + low) / 2
            if np.any(span < 1e-6):
                raise ValueError("Mesh needs three nonzero dimensions")
            geometry = self.profile["geometry"]
            candidate = deepcopy(self.current)
            candidate["name"] = "Custom appearance"
            color = candidate.get(role, {}).get("color", default_appearance()[role]["color"])
            if role == "body":
                scale = np.asarray([geometry["length"], geometry["width"], geometry["height"]]) / span
                target = np.asarray([geometry["length"] / 2 - geometry["rear_overhang"], 0., geometry["wheel_radius"] + geometry["height"] / 2])
                candidate[role] = {"mesh": Path(path).resolve().as_uri(), "scale": scale.tolist(),
                    "xyz": (target - centre * scale).tolist(), "rpy_deg": [0., 0., 0.],
                    "scale_with": ["length", "width", "height"], "color": color, "reference_geometry": deepcopy(geometry)}
            else:
                scale = np.asarray([2 * geometry["wheel_radius"], 2 * geometry["wheel_radius"], geometry["wheel_width"]]) / span
                centre *= scale
                count = len(axle_positions(self.profile))
                candidate[role] = {"meshes": {f"{axle_name(i, count)}_{side}": Path(path).resolve().as_uri()
                    for i in range(count) for side in ("left", "right")}, "scale": scale.tolist(),
                    "xyz": [-float(centre[0]), float(centre[2]), -float(centre[1])],
                    "rpy_deg": [90., 0., 0.], "color": color, "reference_geometry": deepcopy(geometry)}
            self.set_value(validate_appearance(candidate), self.profile)
            self._emit()
        except (ValueError, OSError, AttributeError, ET.ParseError, RuntimeError) as error:
            QtWidgets.QMessageBox.warning(self, "Cannot import mesh", str(error))
