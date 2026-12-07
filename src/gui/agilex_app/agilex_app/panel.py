"""The AgileX panel, as in RViz (src/gui/agilex_rviz): session, sensors, vehicle, pose and goal, view."""
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np

from . import theme
from .map_view import LAYERS
from .qt import QtCore, QtGui, QtWidgets
from agilex_bringup.vehicle_profiles import CONNECTIONS, KINEMATICS, available_profiles, load_profile
from agilex_bringup.vehicle_runtime import resolve_runtime

MOVING_SPEED = 0.02   # [m/s]
# agilex_msgs/SessionStatus states
IDLE, STARTING, OBSERVING, ENGAGED, STOPPING, CHECKING, RECORDING, MAPPING = range(8)
STATE_NAMES = ("Idle", "Starting…", "Observing", "Engaged", "Stopping…", "Checking…", "Recording", "Mapping…")
STATE_TONES = ("", "accent", "accent", "good", "warn", "accent", "bad", "accent")
SENSOR_TONES = ("", "accent", "good", "bad")   # SENSOR_UNKNOWN, _WAITING, _OK, _FAILED
SENSOR_TIPS = ("Not checked", "Waiting for data", "Sending data", "No data")
CONTROL_MODES = {1: ("Autonomous", "good"), 2: ("Steer only", "warn"), 3: ("Speed only", "warn"),
                 4: ("Manual", "warn"), 5: ("Disengaged", ""), 6: ("Not ready", "bad")}


def set_tone(widget, tone):
    if widget.property("tone") != tone:
        widget.setProperty("tone", tone)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def set_chip(label, text, tone):
    if label.text() != text:
        label.setText(text)
    set_tone(label, tone)


def bag_label(name):
    """mapping_20261017_184211 -> Oct 17  18:42:11; other recordings keep their folder name."""
    try:
        return time.strftime("%b %d  %H:%M:%S", time.strptime(name, "mapping_%Y%m%d_%H%M%S"))
    except ValueError:
        return name


class ToggleSwitch(QtWidgets.QAbstractButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)

    def sizeHint(self):
        return QtCore.QSize(40, 22)

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        track = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        radius = track.height() / 2.0
        fill = theme.color(theme.ACCENT if self.isChecked() else theme.INPUT)
        if not self.isEnabled():
            fill = fill.darker(170 if self.isChecked() else 110)
        painter.setPen(QtGui.QPen(fill if self.isChecked() else theme.color(theme.BORDER), 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(track, radius, radius)
        knob = track.height() - 6
        x = track.right() - 3 - knob if self.isChecked() else track.left() + 3
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor("white") if self.isEnabled() else theme.color(theme.MUTED))
        painter.drawEllipse(QtCore.QRectF(x, track.top() + 3, knob, knob))
        painter.end()


class Gauge(QtWidgets.QWidget):
    """Centred bar to the value, a target tick, amber/red past the warning and danger magnitudes."""

    def __init__(self, unit, limit, warn, danger, parent=None):
        super().__init__(parent)
        self.unit, self.limit, self.warn, self.danger = unit, limit, warn, danger
        self.value = self.target = None
        self.setMinimumHeight(30)

    def set(self, value, target):
        value = None if value is None else round(value, 1)
        target = None if target is None else round(target, 1)
        if (value, target) != (self.value, self.target):
            self.value, self.target = value, target
            self.update()

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        label_width = 62
        bar = QtCore.QRectF(0, self.height() / 2.0 - 4, self.width() - label_width - 8, 8)
        centre = bar.center().x()

        def x_of(v):
            return centre + max(-1.0, min(1.0, v / self.limit)) * bar.width() / 2.0
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(theme.color(theme.INPUT))
        painter.drawRoundedRect(bar, 4, 4)
        for start, end, colour in ((self.warn, self.danger, theme.WARN), (self.danger, self.limit, theme.BAD)):
            painter.setBrush(theme.color(colour, 45))
            for sign in (-1, 1):
                a, b = x_of(sign * start), x_of(sign * end)
                painter.drawRect(QtCore.QRectF(min(a, b), bar.top(), abs(b - a), bar.height()))
        if self.value is not None:
            magnitude = abs(self.value)
            colour = theme.BAD if magnitude >= self.danger else theme.WARN if magnitude >= self.warn else theme.GOOD
            x = x_of(self.value)
            painter.setBrush(theme.color(colour))
            painter.drawRoundedRect(QtCore.QRectF(min(centre, x), bar.top(), max(abs(x - centre), 2.0), bar.height()), 3, 3)
        painter.setBrush(theme.color(theme.MUTED))
        painter.drawRect(QtCore.QRectF(centre - 0.5, bar.top() - 3, 1, bar.height() + 6))
        if self.target is not None:
            painter.setBrush(QtGui.QColor("white"))
            painter.drawRoundedRect(QtCore.QRectF(x_of(self.target) - 1.5, bar.top() - 4, 3, bar.height() + 8), 1.5, 1.5)
        painter.setPen(theme.color(theme.TEXT if self.value is not None else theme.MUTED))
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        text = "—" if self.value is None else f"{self.value:+.1f}{self.unit}"
        painter.drawText(QtCore.QRectF(self.width() - label_width, 0, label_width, self.height()),
                         QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, text)
        painter.end()


class Panel(QtWidgets.QScrollArea):
    def __init__(self, bridge, view, parent=None):
        super().__init__(parent)
        self.bridge, self.view = bridge, view
        self.state, self.connected = 0, False
        self.shown = None              # setup fields shown last
        self.reply, self.reply_until = None, 0.0
        self.recording_since, self.was_recording = 0.0, False
        self.setObjectName("panelScroll")
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setMinimumWidth(330)
        self.setMaximumWidth(380)
        content = QtWidgets.QWidget()
        content.setObjectName("AgilexPanel")
        content.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.setWidget(content)
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        self._header(layout)
        self._session(layout)
        self._sensors(layout)
        self._vehicle(layout)
        self._goal(layout)
        self._view(layout)
        self._hitch_calibration(layout)
        note = QtWidgets.QLabel("Software stop only: the robot's e-stop stays independent.")
        note.setObjectName("note")
        self.hardware_note = note
        note.hide()
        layout.addWidget(note)
        layout.addStretch()
        view.followChanged.connect(self._sync_follow)
        view.toolChanged.connect(self._sync_tool)

    # ------------------------------------------------------------ layout

    @staticmethod
    def _card(parent, title, extra=None):
        """A card with its title, and `extra` at the right of the title."""
        frame = QtWidgets.QFrame()
        frame.setObjectName("card")
        body = QtWidgets.QVBoxLayout(frame)
        body.setContentsMargins(12, 9, 12, 10)
        body.setSpacing(7)
        heading = QtWidgets.QLabel(title)
        heading.setObjectName("cardTitle")
        if extra is None:
            body.addWidget(heading)
        else:
            row = QtWidgets.QHBoxLayout()
            row.addWidget(heading)
            row.addStretch()
            row.addWidget(extra)
            body.addLayout(row)
        parent.addWidget(frame)
        return body

    @staticmethod
    def _row(label, field):
        widget = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        name = QtWidgets.QLabel(label)
        name.setObjectName("muted")
        name.setMinimumWidth(70)
        row.addWidget(name)
        if isinstance(field, ToggleSwitch):
            row.addStretch()
            row.addWidget(field)
        else:
            row.addWidget(field, 1)
        return widget

    @staticmethod
    def _chip():
        chip = QtWidgets.QLabel()
        chip.setObjectName("chip")
        return chip

    @staticmethod
    def _segmented(*labels):
        frame = QtWidgets.QFrame()
        frame.setObjectName("segmented")
        row = QtWidgets.QHBoxLayout(frame)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(3)
        buttons = []
        for label in labels:
            button = QtWidgets.QPushButton(label)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            row.addWidget(button)
            buttons.append(button)
        return frame, buttons

    def _header(self, layout):
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(6)
        title = QtWidgets.QComboBox()
        title.setObjectName("vehicleTitle")
        self.vehicle_selector = title
        title.setMinimumContentsLength(7)
        title.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        title.setToolTip("Select a vehicle profile or open Vehicle Builder")
        self._vehicle_path = ""
        self._builders = []
        self._profile_refresh_at = 0.
        self._refresh_profiles()
        title.activated.connect(self._select_profile)
        self.record = QtWidgets.QPushButton("●  Rec")
        self.record.setObjectName("record")
        self.record.setCheckable(True)
        self.record.setToolTip("Record this run to rosbags/ (everything except raw LiDAR)")
        self.record.clicked.connect(self._record_run)
        self.logs = QtWidgets.QPushButton("Logs")
        self.logs.setObjectName("small")
        self.logs.setToolTip("Open this session's log folder")
        self.logs.clicked.connect(self._open_logs)
        self.terminals = QtWidgets.QPushButton("Terminals")
        self.terminals.setObjectName("small")
        self.has_terminator = shutil.which("terminator") is not None
        self.terminals.setToolTip("Follow each part's output live in Terminator panes; closing them stops nothing"
                                  if self.has_terminator else "Install Terminator: sudo apt install terminator")
        self.terminals.clicked.connect(self._open_terminals)
        layout.addWidget(title)
        for widget in (self.record, self.logs, None, self.terminals):
            header.addStretch() if widget is None else header.addWidget(widget)
        layout.addLayout(header)
        self.profile_hint = QtWidgets.QLabel()
        self.profile_hint.setWordWrap(True)
        self.profile_hint.setObjectName("muted")
        layout.addWidget(self.profile_hint)

    def _refresh_profiles(self):
        self.vehicle_selector.blockSignals(True)
        self.vehicle_selector.clear()
        self.vehicle_selector.addItem("Select a vehicle…", "")
        for label, path in available_profiles():
            self.vehicle_selector.addItem(label, path)
        if self.vehicle_selector.findData(self._vehicle_path) < 0:
            self.vehicle_selector.addItem(Path(self._vehicle_path).stem, self._vehicle_path)
        self.vehicle_selector.insertSeparator(self.vehicle_selector.count())
        self.vehicle_selector.addItem("Vehicle Builder…", "__builder__")
        self.vehicle_selector.setCurrentIndex(self.vehicle_selector.findData(self._vehicle_path))
        self.vehicle_selector.blockSignals(False)

    def _select_profile(self, index):
        path = self.vehicle_selector.itemData(index)
        if path == "__builder__":
            self.vehicle_selector.setCurrentIndex(self.vehicle_selector.findData(self._vehicle_path))
            from .vehicle_builder import VehicleBuilder
            try:
                builder = VehicleBuilder(self._vehicle_path, self.window())
            except (ValueError, OSError) as error:
                QtWidgets.QMessageBox.warning(self, "Cannot open vehicle", str(error))
                return
            builder.saved.connect(lambda *_: self._refresh_profiles())
            builder.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            self._builders.append(builder)
            builder.destroyed.connect(lambda *_: self._builders.remove(builder))
            builder.show()
            return
        if not self.connected or self.state != IDLE:
            self.vehicle_selector.setCurrentIndex(self.vehicle_selector.findData(self._vehicle_path))
            self.bridge.reply = (False, "Stop the session before selecting a vehicle profile.")
            return
        try:
            profile = load_profile(path) if path else None
        except (ValueError, OSError) as error:
            self.bridge.reply = (False, str(error))
            self._refresh_profiles()
            return
        # The manager's status confirms selection; do not assume CONFIGURE succeeded.
        fields = self._setup_fields()
        fields["vehicle_profile"] = path
        if path:
            fields.update(trailer=False, operation="", steer_delay_s=profile['limits']['steering_delay'],
                          max_speed_mps=profile['limits']['forward_speed'])
        else:
            fields["max_speed_mps"] = 0.
        self.bridge.send("CONFIGURE", **fields)

    def _session(self, layout):
        self.state_chip = self._chip()
        session = self._card(layout, "SESSION", self.state_chip)
        self.setup = QtWidgets.QWidget()
        setup = QtWidgets.QVBoxLayout(self.setup)
        setup.setContentsMargins(0, 0, 0, 0)
        setup.setSpacing(6)
        modes, (self.simulation, self.robot) = self._segmented("Simulation", "Robot")
        self.simulation.setChecked(True)
        setup.addWidget(modes)
        self.operation_box = QtWidgets.QComboBox()
        self.operation_box.activated.connect(lambda *_: self._send_setup())
        self.operation_row = self._row("Operation", self.operation_box)
        self.operation_row.hide()
        setup.addWidget(self.operation_row)
        self.trailer = ToggleSwitch()
        self.trailer.setChecked(True)
        self.trailer_row = self._row("Trailer", self.trailer)
        setup.addWidget(self.trailer_row)
        self.autonomy_rows = []
        self.map_box, self.planner_box, self.controller_box = (QtWidgets.QComboBox() for _ in range(3))
        for label, combo in (("Map", self.map_box), ("Planner", self.planner_box), ("Controller", self.controller_box)):
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.activated.connect(lambda *_: self._send_setup())
            row = self._row(label, combo)
            self.autonomy_rows.append(row)
            setup.addWidget(row)
        session.addWidget(self.setup)
        self.max_speed = QtWidgets.QDoubleSpinBox()
        self.max_speed.setRange(.05, 3.)
        self.max_speed.setDecimals(2)
        self.max_speed.setSingleStep(.1)
        self.max_speed.setSuffix(" m/s")
        self.max_speed.setValue(.5)
        self.max_speed.setKeyboardTracking(False)
        self.max_speed.setToolTip("Autonomous speed limit. Press Enter or leave this field to apply. "
                                  "While running, pauses motion and replans the saved goal at the new limit.")
        self.max_speed.editingFinished.connect(lambda: self.bridge.send(
            "SET_MAX_SPEED", max_speed_mps=self.max_speed.value()))
        self.max_speed_row = self._row("Max speed", self.max_speed)
        session.addWidget(self.max_speed_row)
        self.sim_delay = QtWidgets.QDoubleSpinBox()
        self.sim_delay.setRange(0.0, 5.0)
        self.sim_delay.setDecimals(2)
        self.sim_delay.setSingleStep(0.01)
        self.sim_delay.setSuffix(" s")
        self.sim_delay.setValue(0.09)
        self.sim_delay.setKeyboardTracking(False)
        self.sim_delay.setToolTip("Time before a steering command reaches the wheels. "
                                 "Applies when you press Enter or leave this field, including while running.")
        self.sim_delay.editingFinished.connect(lambda: self.bridge.send(
            "SET_SIM_STEERING_DELAY", steer_delay_s=self.sim_delay.value()))
        self.sim_delay_row = self._row("Steering delay", self.sim_delay)
        session.addWidget(self.sim_delay_row)
        for widget in (self.simulation, self.robot, self.trailer):
            widget.clicked.connect(lambda *_: self._send_setup())

        self.actions = QtWidgets.QWidget()
        actions = QtWidgets.QHBoxLayout(self.actions)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(8)
        self.primary = QtWidgets.QPushButton("Start")
        self.primary.setObjectName("primary")
        self.primary.setCursor(QtCore.Qt.PointingHandCursor)
        self.primary.clicked.connect(self._primary)
        self.stop = QtWidgets.QPushButton("Stop")
        self.stop.setObjectName("danger")
        self.stop.setMinimumHeight(38)
        self.stop.setToolTip("Stop every process this session started")
        self.stop.clicked.connect(lambda: self.bridge.send("STOP"))
        actions.addWidget(self.primary, 3)
        actions.addWidget(self.stop, 1)
        session.addWidget(self.actions)
        self.message = QtWidgets.QLabel()
        self.message.setObjectName("message")
        self.message.setTextFormat(QtCore.Qt.PlainText)
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse | QtCore.Qt.TextSelectableByKeyboard)
        self.message.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.message.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        session.addWidget(self.message)
        chips = QtWidgets.QHBoxLayout()
        chips.setSpacing(6)
        self.health = [self._chip() for _ in range(5)]
        for chip in self.health:
            chip.hide()
            chips.addWidget(chip)
        chips.addStretch()
        session.addLayout(chips)

    def _sensors(self, layout):
        sensors = self._card(layout, "SENSORS AND MAPPING")
        self.sensors_card = sensors.parentWidget()
        chips = QtWidgets.QHBoxLayout()
        chips.setSpacing(6)
        self.sensor_chip_layout = chips
        self.sensor_chips = [self._chip() for _ in range(3)]
        for chip in self.sensor_chips:
            chips.addWidget(chip)
        chips.addStretch()
        sensors.addLayout(chips)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(8)
        self.check_sensors = QtWidgets.QPushButton("Check sensors")
        self.check_sensors.setToolTip("Start each sensor's driver, wait for its data, then stop it, as "
                                      "./scripts/test_hardware.sh all does. CAN stays receive-only.")
        self.check_sensors.clicked.connect(lambda: self.bridge.send("CHECK_SENSORS"))
        self.record_sensors = QtWidgets.QPushButton("●  Record rosbag")
        self.record_sensors.setObjectName("recordSensors")
        self.record_sensors.setCheckable(True)
        self.record_sensors.setToolTip("Record LiDAR, IMU and measured wheel speed while driving manually.")
        self.record_sensors.clicked.connect(self._record_sensors)
        for button in (self.check_sensors, self.record_sensors):
            button.setCursor(QtCore.Qt.PointingHandCursor)
            buttons.addWidget(button, 1)
        sensors.addLayout(buttons)
        mapping = QtWidgets.QHBoxLayout()
        mapping.setSpacing(8)
        self.bag_box = QtWidgets.QComboBox()
        self.bag_box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.bag_box.setMinimumContentsLength(8)
        self.bag_box.setToolTip("A recording under rosbags/, newest first")
        self.make_map = QtWidgets.QPushButton("Make map")
        self.make_map.setCursor(QtCore.Qt.PointingHandCursor)
        self.make_map.setToolTip("Make maps/generated/<recording>/ from the recording (LiDAR + IMU + wheel speed), "
                                 "as ./scripts/map.sh create does, then select it under Map. With Trailer on, "
                                 "the trailer is filtered out of the scans.")
        self.make_map.clicked.connect(self._make_map)
        mapping.addWidget(self.bag_box, 1)
        mapping.addWidget(self.make_map)
        sensors.addLayout(mapping)
        self.save_slam = QtWidgets.QPushButton("Save SLAM map")
        self.save_slam.clicked.connect(self._save_slam)
        self.save_slam.setToolTip("Save the live 2D SLAM map before stopping the session.")
        sensors.addWidget(self.save_slam)
        self.sensors_card.hide()

    def _new_name(self, title, label, default=""):
        name, accepted = QtWidgets.QInputDialog.getText(
            self, title, label + "\nLetters, digits, underscores and hyphens.", text=default)
        return name.strip() if accepted else None

    def _hitch_calibration(self, layout):
        body = self._card(layout, "HITCH CALIBRATION")
        self.hitch_calibration_card = body.parentWidget()
        hint = QtWidgets.QLabel("Align the truck and trailer centre lines, then hold still for 3–5 seconds before setting zero.")
        hint.setWordWrap(True)
        body.addWidget(hint)
        self.hitch_start = QtWidgets.QPushButton("Start calibration recording")
        self.hitch_start.clicked.connect(self._start_hitch_calibration)
        body.addWidget(self.hitch_start)
        self.hitch_preview = QtWidgets.QCheckBox("Show trailer detection points")
        self.hitch_preview.setToolTip("Green points are used by the estimator; the green box is its detection region.")
        self.hitch_preview.toggled.connect(self._preview_hitch)
        body.addWidget(self.hitch_preview)
        self.hitch_readout = QtWidgets.QLabel("Waiting for estimator")
        self.hitch_readout.setWordWrap(True)
        body.addWidget(self.hitch_readout)
        self.hitch_zero = QtWidgets.QPushButton("Set straight / zero")
        self.hitch_zero.clicked.connect(lambda: self.bridge.calibrate_hitch())
        body.addWidget(self.hitch_zero)
        toggle = QtWidgets.QToolButton()
        toggle.setText("Detection region and direction ▸")
        toggle.setCheckable(True)
        body.addWidget(toggle)
        advanced = QtWidgets.QGroupBox("Region in LiDAR frame (metres)")
        advanced.hide()
        toggle.toggled.connect(advanced.setVisible)
        form = QtWidgets.QFormLayout(advanced)
        self.hitch_roi = {}
        for key, label, value in (("roi_x_min", "X minimum", -1.2), ("roi_x_max", "X maximum", -0.35),
                                  ("roi_y_half", "Y half-width", 0.65), ("roi_z_min", "Z minimum", -0.1),
                                  ("roi_z_max", "Z maximum", 0.7)):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0.05 if key == "roi_y_half" else -10., 10.)
            spin.setDecimals(2)
            spin.setSingleStep(0.05)
            spin.setValue(value)
            self.hitch_roi[key] = spin
            form.addRow(label, spin)
        self.hitch_apply = QtWidgets.QPushButton("Apply and save region")
        self.hitch_flip = QtWidgets.QCheckBox("Reverse raw angle sign")
        self.hitch_flip.setChecked(True)
        form.addRow(self.hitch_flip)
        self.hitch_apply.clicked.connect(lambda: self.bridge.calibrate_hitch(dict(
            {key: spin.value() for key, spin in self.hitch_roi.items()},
            hitch_angle_sign=-1.0 if self.hitch_flip.isChecked() else 1.0)))
        form.addRow(self.hitch_apply)
        body.addWidget(advanced)
        self.hitch_notice = QtWidgets.QLabel("Zero sets alignment only; verify measured angles on both sides.")
        self.hitch_notice.setWordWrap(True)
        body.addWidget(self.hitch_notice)
        self._hitch_settings_loaded = False
        self.hitch_calibration_card.hide()

    def _start_hitch_calibration(self):
        self.hitch_preview.setChecked(True)
        self._record_sensors()

    def _preview_hitch(self, on):
        self.view.hitch_calibration = on
        if on:
            self.view.center = np.array([-1.0, 0.0])
            self.view.scale = max(self.view.width(), 400) / 5.0
            self.view.set_follow(False)

    def _show_hitch_calibration(self, status):
        visible = self.connected and status.mode == "robot" and status.trailer
        self.hitch_calibration_card.setVisible(visible)
        self.view.hitch_calibration = visible and self.state in (OBSERVING, RECORDING) and self.hitch_preview.isChecked()
        self.hitch_start.setEnabled(visible and self.state == IDLE)
        self.hitch_preview.setEnabled(visible and self.state in (IDLE, OBSERVING, RECORDING))
        latest = getattr(self.bridge, "hitch_calibration", None)
        data = latest.value if latest is not None and latest.fresh(0.5) else None
        active = visible and self.state in (OBSERVING, RECORDING)
        self.hitch_zero.setEnabled(bool(active and data and data.get("ready")))
        self.hitch_apply.setEnabled(bool(active and data))
        if data:
            angle, raw, std = data.get("angle_deg"), data.get("raw_deg"), data.get("std_deg")
            angle_text = "—" if angle is None else f"{angle:+.1f}°"
            raw_text = "—" if raw is None else f"{raw:+.1f}°"
            jitter = "—" if std is None else f"{std:.1f}°"
            state = ("No trailer face — adjust detection region" if data.get('points', 0) < 10 else
                     "Waiting for stationary CAN feedback" if not data.get('stationary') else
                     "Steady — ready to zero" if data.get("ready") else "Hold still / collecting samples")
            self.hitch_readout.setText(f"Angle {angle_text} · raw {raw_text}\n"
                                      f"{data.get('points', 0)} points · variation {jitter}\n{state}")
            if not self._hitch_settings_loaded:
                for key, spin in self.hitch_roi.items():
                    spin.setValue(data[key])
                self.hitch_flip.setChecked(data['hitch_angle_sign'] < 0)
                self._hitch_settings_loaded = True
        else:
            self.hitch_readout.setText("Waiting for estimator" if active else "Start a calibration recording to see the trailer.")
            self._hitch_settings_loaded = False
        reply = getattr(self.bridge, "hitch_reply", None)
        if reply is not None:
            self.hitch_notice.setText(reply[1])
            set_tone(self.hitch_notice, "" if reply[0] else "bad")

    def _record_run(self):
        if self.was_recording:
            self.bridge.send("STOP_RECORDING")
            return
        name = self._new_name("Record run", "Rosbag name (blank uses a timestamp):")
        self.record.setChecked(False)  # status confirms whether recording starts
        if name is not None:
            self.bridge.send("RECORD", bag=name)

    def _record_sensors(self):
        if self.state == RECORDING:
            self.bridge.send("STOP")
            return
        name = self._new_name("Record sensors", "Rosbag name (blank uses a timestamp):")
        self.record_sensors.setChecked(False)
        if name is not None:
            self.bridge.send("RECORD_SENSORS", bag=name)

    def _save_slam(self):
        name = self._new_name("Save SLAM map", "New map name:")
        if name:
            self.bridge.send("SAVE_SLAM_MAP", map=name)

    def _make_map(self):
        bag = self.bag_box.currentData() or ""
        name = self._new_name("Make map", "Map name (blank uses the recording name):", bag)
        if name is not None:
            self.bridge.send("MAKE_MAP", bag=bag, map=name)

    def _vehicle(self, layout):
        vehicle = self._card(layout, "VEHICLE")
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(6)
        self.speed = QtWidgets.QLabel("—")
        self.speed.setObjectName("speed")
        unit = QtWidgets.QLabel("m/s")
        self.speed_unit = unit
        unit.setObjectName("unit")
        self.direction, self.mode = self._chip(), self._chip()
        top.addWidget(self.speed)
        top.addWidget(unit, 0, QtCore.Qt.AlignBottom)
        top.addStretch()
        top.addWidget(self.direction)
        top.addWidget(self.mode)
        vehicle.addLayout(top)
        self.steering = Gauge("°", 25.0, 20.0, 24.0)
        self.steering.setToolTip("Measured tire angle; the white tick is the command")
        self.steering_row = self._row("Steering", self.steering)
        vehicle.addWidget(self.steering_row)
        self.wheel_feedback = QtWidgets.QLabel("—")
        self.wheel_feedback_row = self._row("Positions", self.wheel_feedback)
        vehicle.addWidget(self.wheel_feedback_row)
        self.base_diagnostic = QtWidgets.QLabel("—")
        self.base_diagnostic.setWordWrap(True)
        self.base_diagnostic.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.base_diagnostic_row = self._row("Base status", self.base_diagnostic)
        vehicle.addWidget(self.base_diagnostic_row)
        self.hitch = Gauge("°", 80.0, 50.0, 68.75)
        self.hitch.setToolTip("Hitch angle: V5 plans within 68.75°; 80° is a jackknife")
        self.hitch_row = self._row("Hitch", self.hitch)
        vehicle.addWidget(self.hitch_row)
        self.planner_status = QtWidgets.QLabel("—")
        self.planner_status.setTextFormat(QtCore.Qt.PlainText)
        self.planner_status.setWordWrap(True)
        self.planner_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.planner_row = self._row("Planner", self.planner_status)
        vehicle.addWidget(self.planner_row)
        self.controller_status = QtWidgets.QLabel("—")
        self.controller_status.setTextFormat(QtCore.Qt.PlainText)
        self.controller_status.setWordWrap(True)
        self.controller_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.controller_row = self._row("Controller", self.controller_status)
        vehicle.addWidget(self.controller_row)
        self.command = QtWidgets.QLabel("—")
        vehicle.addWidget(self._row("Command", self.command))
        tips = {"map": "Stop when the truck or trailer would come within the collision margin of a mapped wall "
                       "in the next second. Send the goal again to continue.",
                "lidar": "Stop when the truck or trailer would come within the collision margin of anything the "
                         "LiDAR sees (red points on the map) in the next second. Robot only."}
        self.collision_sources = {}
        for source, label in (("map", "Map stop"), ("lidar", "LiDAR stop")):
            switch = ToggleSwitch()
            switch.setChecked(self.bridge.collision_stop[source])
            switch.setToolTip(tips[source])
            switch.clicked.connect(lambda on, source=source: self.bridge.set_collision_stop(source, on))
            row = self._row(label, switch)
            self.collision_sources[source] = row
            vehicle.addWidget(row)

    def _goal(self, layout):
        goal = self._card(layout, "POSE AND GOAL")
        self.goal_card = goal.parentWidget()
        tools = QtWidgets.QHBoxLayout()
        tools.setSpacing(8)
        self.pose_tool = QtWidgets.QPushButton("Set pose")
        self.pose_tool.setToolTip("Press on the map at the vehicle position, drag towards its heading")
        self.goal_tool = QtWidgets.QPushButton("Set goal")
        self.goal_tool.setToolTip("Press on the map at the goal, drag towards its heading")
        for button, tool in ((self.pose_tool, "pose"), (self.goal_tool, "goal")):
            button.setObjectName("tool")
            button.setCheckable(True)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda checked, tool=tool: self.view.set_tool(tool if checked else ""))
            tools.addWidget(button, 1)
        self.exact_toggle = QtWidgets.QToolButton()
        self.exact_toggle.setText("Exact ▸")
        self.exact_toggle.setToolTip("Type a pose instead of dragging on the map")
        self.exact_toggle.setCheckable(True)
        self.exact_toggle.setCursor(QtCore.Qt.PointingHandCursor)
        tools.addWidget(self.exact_toggle)
        goal.addLayout(tools)
        self.clear_map = QtWidgets.QPushButton("Clear map")
        self.clear_map.setToolTip("Clear the saved goal and past pose/path overlays. Keeps the map and live vehicle; does not cancel driving.")
        self.clear_map.clicked.connect(self.view.clear_map)
        goal.addWidget(self.clear_map)
        self.goal_hint = QtWidgets.QLabel()
        self.goal_hint.setObjectName("muted")
        self.goal_hint.setWordWrap(True)
        goal.addWidget(self.goal_hint)
        self.exact = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self.exact)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(8)
        self.fields = []
        for column, (name, limit, suffix) in enumerate((("x", 1000.0, " m"), ("y", 1000.0, " m"), ("yaw", 180.0, "°"))):
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(-limit, limit)
            box.setDecimals(2)
            box.setSuffix(suffix)
            box.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
            label = QtWidgets.QLabel(name)
            label.setObjectName("muted")
            grid.addWidget(label, 0, 2 * column)
            grid.addWidget(box, 0, 2 * column + 1)
            grid.setColumnStretch(2 * column + 1, 1)
            self.fields.append(box)
        self.initial_button = QtWidgets.QPushButton("Set pose")
        send_goal = QtWidgets.QPushButton("Send goal")
        self.send_goal = send_goal
        grid.addWidget(self.initial_button, 1, 0, 1, 3)
        grid.addWidget(send_goal, 1, 3, 1, 3)
        self.initial_button.clicked.connect(lambda: self._send_exact(False))
        send_goal.clicked.connect(lambda: self._send_exact(True))
        self.exact.hide()
        goal.addWidget(self.exact)

        def toggle(open_):
            self.exact.setVisible(open_)
            self.exact_toggle.setText("Exact ▾" if open_ else "Exact ▸")
        self.exact_toggle.toggled.connect(toggle)

    def _view(self, layout):
        view = self._card(layout, "VIEW")
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(8)
        fit = QtWidgets.QPushButton("Fit map")
        self.fit_button = fit
        fit.setToolTip("Show the whole map")
        fit.clicked.connect(lambda: self.view.frame_vehicle() if self.view.frame != "map" else self.view.fit_map())
        centre = QtWidgets.QPushButton("Center")
        centre.setToolTip("Follow the vehicle, about 14 m across")
        centre.clicked.connect(self.view.frame_vehicle)
        for button in (fit, centre):
            button.setCursor(QtCore.Qt.PointingHandCursor)
            buttons.addWidget(button, 1)
        view.addLayout(buttons)
        self.follow = ToggleSwitch()
        self.follow.setChecked(self.view.follow)
        self.follow.setToolTip("Keep the view on the vehicle")
        self.follow.clicked.connect(self.view.set_follow)
        view.addWidget(self._row("Follow vehicle", self.follow))
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        self.layer_buttons = {}
        for index, name in enumerate(LAYERS):
            button = QtWidgets.QPushButton(name)
            button.setObjectName("layer")
            button.setCheckable(True)
            button.setChecked(self.view.layers[name])
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda on, name=name: self.view.set_layer(name, on))
            self.layer_buttons[name] = button
            grid.addWidget(button, index // 4, index % 4)
        view.addLayout(grid)

    # ------------------------------------------------------------ actions

    def _primary(self):
        command = {0: "START", 2: "ENGAGE", 3: "DISENGAGE"}.get(self.state)
        if command:
            self.bridge.send(command)

    def _setup_fields(self):
        return dict(vehicle_profile=self._vehicle_path, mode="robot" if self.robot.isChecked() else "simulation", trailer=self.trailer.isChecked(),
                    operation=(self.operation_box.currentData() or "") if self.robot.isChecked() else "autonomy",
                    map=self.map_box.currentData() or "", planner=self.planner_box.currentData() or "",
                    controller=self.controller_box.currentData() or "", steer_delay_s=self.sim_delay.value(),
                    max_speed_mps=self.max_speed.value())

    def _send_setup(self):
        self.bridge.send("CONFIGURE", **self._setup_fields())

    def _send_exact(self, goal):
        x, y, yaw = (box.value() for box in self.fields)
        self.bridge.publish_pose(goal, x, y, math.radians(yaw))

    def _open_logs(self):
        status = self.bridge.status.value
        if status is not None and status.log_dir:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(status.log_dir))

    def _open_terminals(self):
        status = self.bridge.status.value
        if status is None or not status.log_dir:
            return
        later = ("planning", "control") if self.state == OBSERVING else ()  # they start with Engage
        script = Path(os.environ.get("AGILEX_STACK_ROOT", ".")) / "scripts/watch_logs.sh"
        subprocess.Popen([str(script), status.log_dir, *later], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)

    def _sync_follow(self, on):
        self.follow.setChecked(on)

    def _sync_tool(self, tool):
        self.pose_tool.setChecked(tool == "pose")
        self.goal_tool.setChecked(tool == "goal")

    # ------------------------------------------------------------ refresh (10 Hz)

    def refresh(self):
        bridge = self.bridge
        if bridge.reply is not None:
            self.reply, bridge.reply = bridge.reply, None
            self.reply_until = time.monotonic() + 6.0
        self.connected = bridge.connected()
        status = bridge.status.value
        self.state = status.state if self.connected else 0
        self._show_session(status)
        profile_path = getattr(status, "vehicle_profile", "") if self.connected else self._vehicle_path
        if profile_path != self._vehicle_path or (time.monotonic() >= self._profile_refresh_at and
                                                not self.vehicle_selector.view().isVisible()):
            self._vehicle_path = profile_path
            self._refresh_profiles()
            if profile_path:
                try:
                    profile = load_profile(profile_path)
                    kind = profile['kinematics']
                    runtime = resolve_runtime(profile, mode="robot" if self.robot.isChecked() else "simulation",
                                              operation=getattr(status, "operation", "autonomy") if self.connected else
                                              ("manual" if kind == "differential" and self.robot.isChecked() else "autonomy"),
                                              trailer=self.trailer.isChecked())
                    mode = "Simulation" if self.simulation.isChecked() else CONNECTIONS[profile["hardware"]["transport"]]
                    detail = runtime.problem or ("Trailer attached" if self.trailer.isChecked() else "")
                    self.profile_hint.setText(" · ".join(part for part in (KINEMATICS[kind], mode, detail) if part))
                except (ValueError, OSError) as error:
                    self.profile_hint.setText(str(error))
            else:
                self.profile_hint.setText("")
            self.profile_hint.setVisible(bool(profile_path))
            self._profile_refresh_at = time.monotonic() + 2.
        self._show_sensors(status)
        self._show_hitch_calibration(status)
        trailer = status.trailer if self.connected else bridge.hitch.fresh(0.5)
        self._show_vehicle(status, trailer)
        self.view.trailer = trailer
        self.view.manual = self.connected and getattr(status, "operation", "autonomy") in ("manual", "mapping")
        self.view.show_goal = bridge.goal_sent
        self.view.show_vehicle = not self.connected or self.state != 0

    def _fill(self, combo, ids, labels, current):
        items = [(labels[i] if i < len(labels) else ids[i], ids[i]) for i in range(len(ids))]
        if [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())] != items:
            combo.clear()
            for text, data in items:
                combo.addItem(text, data)
        combo.setCurrentIndex(max(0, combo.findData(current)))

    def _show_setup(self, status):
        fields = (getattr(status, "vehicle_profile", ""), getattr(status, "operation", "autonomy"),
                  tuple(getattr(status, "operations", ("autonomy",))), status.mode, status.trailer, status.map, status.planner, status.controller, status.can_interface,
                  status.imu_port, tuple(status.maps), tuple(status.planners), tuple(status.planner_labels),
                  tuple(status.controllers), tuple(status.controller_labels))
        if fields == self.shown:
            return
        self.shown = fields
        for combo in (self.map_box, self.planner_box, self.controller_box):
            combo.blockSignals(True)
        self.simulation.setChecked(status.mode != "robot")
        self.robot.setChecked(status.mode == "robot")
        self.trailer.setChecked(status.trailer)
        self.operation_box.blockSignals(True)
        operations = list(getattr(status, "operations", ("autonomy",)))
        self._fill(self.operation_box, operations, [{"manual": "Manual driving", "autonomy": "Autonomous driving", "mapping": "2D mapping (SLAM)"}[name] for name in operations],
                   getattr(status, "operation", "autonomy"))
        self.operation_box.blockSignals(False)
        self.operation_row.setVisible(status.mode == "robot")
        manual = getattr(status, "operation", "autonomy") in ("manual", "mapping")
        self.trailer_row.setVisible(not manual and status.controller in
                                   ("truck_mpc", "truck_lqr", "truck_trailer_mpc", "truck_trailer_lqr"))
        for row in self.autonomy_rows:
            row.setVisible(not manual)
        self._fill(self.map_box, list(status.maps), list(status.maps), status.map)
        self._fill(self.planner_box, list(status.planners), list(status.planner_labels), status.planner)
        self._fill(self.controller_box, list(status.controllers), list(status.controller_labels), status.controller)
        for combo in (self.map_box, self.planner_box, self.controller_box):
            combo.blockSignals(False)

    def _show_session(self, status):
        connected, state = self.connected, self.state
        robot = connected and status.mode == "robot"
        self.hardware_note.setVisible(robot)
        self.layer_buttons["LiDAR"].setVisible(robot or not connected)
        manual = connected and getattr(status, "operation", "autonomy") in ("manual", "mapping")
        self.fit_button.setText("Fit view" if manual else "Fit map")
        self.goal_card.setVisible(not manual)
        self.max_speed_row.setVisible(connected and not manual)
        self.max_speed.setEnabled(connected and bool(getattr(status, "vehicle_profile", ""))
                                  and state in (IDLE, OBSERVING, ENGAGED))
        if connected and not self.max_speed.hasFocus():
            speed = getattr(status, "max_speed_mps", 0.)
            if speed > 0:
                self.max_speed.setValue(speed)
        self.sim_delay_row.setVisible(connected and status.mode == "simulation" and not manual
                                      and status.controller != "differential_controller")
        self.sim_delay.setEnabled(connected and state in (IDLE, OBSERVING, ENGAGED))
        if connected and not self.sim_delay.hasFocus():
            self.sim_delay.setValue(getattr(status, "steer_delay_s", 0.09))
        if connected:
            index = min(state, len(STATE_NAMES) - 1)
            set_chip(self.state_chip, STATE_NAMES[index], STATE_TONES[index])
            self._show_setup(status)
        else:
            set_chip(self.state_chip, "Offline", "")
        self.setup.setVisible(connected)
        self.actions.setVisible(connected)
        self.setup.setEnabled(connected and state == IDLE)
        problem = getattr(status, "runtime_problem", "") if connected else ""
        label, tone, enabled = "Start", "start", connected and state == IDLE and not problem
        if state == STARTING:
            label = "Starting…"
        elif state == OBSERVING:
            label, tone, enabled = ("Manual ready" if status.ready else "Waiting for controls", "start", False) if manual else ("Engage", "engage", status.ready)
        elif state == ENGAGED:
            label, tone, enabled = "Disengage", "disengage", True
        elif state == STOPPING:
            label = "Stopping…"
        elif state == CHECKING:
            label = "Checking sensors…"
        elif state == RECORDING:
            label = "Recording sensors…"
        elif state == MAPPING:
            label = "Making map…"
        if self.primary.text() != label:
            self.primary.setText(label)
        set_tone(self.primary, tone)
        self.primary.setEnabled(enabled)
        self.primary.setToolTip(problem or ("Waiting for the feedback marked red below" if state == OBSERVING and not status.ready else ""))
        self.stop.setEnabled(connected and state in (OBSERVING, ENGAGED, CHECKING, RECORDING, MAPPING))
        # On the robot the sensors card shows LiDAR and IMU.
        feedback = [(name, fresh) for name, fresh in zip(status.feedback, status.feedback_fresh)
                    if status.mode != "robot" or name not in status.sensors] if connected else []
        for index, chip in enumerate(self.health):
            chip.setVisible(index < len(feedback))
            if index < len(feedback):
                name, fresh = feedback[index]
                idle = state in (IDLE, CHECKING, RECORDING, MAPPING)
                set_chip(chip, name, "" if idle else "good" if fresh else "bad")
        recording = connected and status.recording
        if recording and not self.was_recording:
            self.recording_since = time.monotonic()
        self.was_recording = recording
        self.record.setEnabled(connected and (state in (2, 3) or recording))
        self.record.setChecked(recording)
        seconds = int(time.monotonic() - self.recording_since)
        text = f"■  {seconds // 60:02d}:{seconds % 60:02d}" if recording else "●  Rec"
        if self.record.text() != text:
            self.record.setText(text)
        self.logs.setEnabled(connected and bool(status.log_dir))
        self.terminals.setEnabled(self.has_terminator and connected and bool(status.log_dir))
        self.initial_button.setEnabled(state != 3 and not manual)
        for button in (self.pose_tool, self.goal_tool, self.send_goal, self.exact_toggle):
            button.setEnabled(not manual)
        if manual and self.view.tool:
            self.view.set_tool("")
        trailer = status.trailer if connected else self.trailer.isChecked()
        hint = "Drag on the map. Goal = trailer rear axle." if trailer else "Drag on the map. Goal = truck rear axle."
        if getattr(status, "operation", "autonomy") == "mapping":
            hint = "Drive with the manual enable bumper. Revisit mapped areas to close loops, then Save SLAM map before Stop."
        elif manual:
            hint = "Live view around the robot. Release both bumpers, then hold the manual enable bumper to drive."
        if self.goal_hint.text() != hint:
            self.goal_hint.setText(hint)
        bad = self.reply is not None and not self.reply[0] and time.monotonic() < self.reply_until
        if bad:
            message = self.reply[1]
        elif not connected:
            message = "Display only. Start ./launch.sh for session controls."
        else:
            message = problem if state == IDLE and problem else status.message
        if self.message.text() != message:
            self.message.setText(message)
        set_tone(self.message, "bad" if bad else "")

    def _show_sensors(self, status):
        visible = self.connected and status.mode == "robot"
        self.sensors_card.setVisible(visible)
        if not visible:
            return
        while len(self.sensor_chips) < len(status.sensors):
            chip = self._chip()
            self.sensor_chips.append(chip)
            self.sensor_chip_layout.insertWidget(self.sensor_chip_layout.count() - 1, chip)
        while len(self.sensor_chips) > len(status.sensors):
            chip = self.sensor_chips.pop()
            self.sensor_chip_layout.removeWidget(chip)
            chip.deleteLater()
        for index, chip in enumerate(self.sensor_chips):
            chip.setVisible(index < len(status.sensors))
        for chip, name, code in zip(self.sensor_chips, status.sensors, status.sensor_states):
            set_chip(chip, name, SENSOR_TONES[min(code, 3)])
            chip.setToolTip(SENSOR_TIPS[min(code, 3)])
        self.check_sensors.setEnabled(self.state == IDLE and not getattr(status, "runtime_problem", ""))
        self.check_sensors.setToolTip("Check this vehicle's configured base, gamepad and sensors with motion inhibited.")
        text = "Checking…" if self.state == CHECKING else "Check sensors"
        if self.check_sensors.text() != text:
            self.check_sensors.setText(text)
        slam = getattr(status, "operation", "autonomy") == "mapping"
        self.save_slam.setVisible(slam)
        self.save_slam.setEnabled(slam and self.state == OBSERVING and status.ready)
        recording = self.state == RECORDING
        mapping_problem = getattr(status, "mapping_problem", "")
        self.record_sensors.setEnabled((self.state == IDLE and not mapping_problem) or recording)
        self.record_sensors.setToolTip(mapping_problem or "Record LiDAR, IMU and measured wheel speed while driving manually.")
        self.record_sensors.setChecked(recording)
        seconds = int(time.monotonic() - self.recording_since)
        text = "●  Record rosbag" if not recording else \
            f"■  Stop  {seconds // 60:02d}:{seconds % 60:02d}" if status.recording else "■  Stop"
        if self.record_sensors.text() != text:
            self.record_sensors.setText(text)
        bags = list(status.bags)
        if [self.bag_box.itemData(i) for i in range(self.bag_box.count())] != (bags or [None]):
            self.bag_box.clear()  # a new recording comes first and is selected
            for bag in bags:
                self.bag_box.addItem(bag_label(bag), bag)
                self.bag_box.setItemData(self.bag_box.count() - 1, f"rosbags/{bag}", QtCore.Qt.ToolTipRole)
            if not bags:
                self.bag_box.addItem("No recordings yet", None)
        self.bag_box.setEnabled(self.state == IDLE and bool(bags))
        self.make_map.setEnabled(self.state == IDLE and bool(bags) and not mapping_problem)
        self.make_map.setToolTip(mapping_problem or "Create a map from the selected recording.")
        text = "Making…" if self.state == MAPPING else "Make map"
        if self.make_map.text() != text:
            self.make_map.setText(text)

    def _show_vehicle(self, status, trailer):
        bridge = self.bridge
        manual = self.connected and getattr(status, "operation", "autonomy") in ("manual", "mapping")
        differential = self.connected and status.controller == "differential_controller"
        for widget in (self.speed, self.speed_unit, self.direction):
            widget.setVisible(not manual)
        self.steering_row.setVisible(not manual and not differential)
        self.wheel_feedback_row.setVisible(manual or differential and status.mode == "robot")
        self.base_diagnostic_row.setVisible(manual or differential and status.mode == "robot")
        self.planner_row.setVisible(not manual)
        self.controller_row.setVisible(differential and not manual)
        collision_planner = self.connected and status.planner == "v5_planner"
        for source, row in self.collision_sources.items():
            row.setVisible(not manual and collision_planner and (source == "map" or status.mode == "robot"))
        if bridge.odometry.fresh(0.5):
            speed = bridge.odometry.value[3]
            if self.speed.text() != f"{abs(speed):.2f}":
                self.speed.setText(f"{abs(speed):.2f}")
            direction = ("Forward", "accent") if speed > MOVING_SPEED else \
                ("Reverse", "warn") if speed < -MOVING_SPEED else ("Stopped", "")
            set_chip(self.direction, *direction)
        else:
            if self.speed.text() != "—":
                self.speed.setText("—")
            set_chip(self.direction, "No odometry", "")
        mode = CONTROL_MODES.get(bridge.control_mode.value, ("No command", "")) \
            if bridge.control_mode.fresh(0.5) else None
        self.mode.setVisible(mode is not None and (not self.connected or status.mode == "robot"))
        if mode:
            set_chip(self.mode, *mode)
        commanded = bridge.command.fresh(0.5)
        self.steering.set(math.degrees(bridge.steering.value) if bridge.steering.fresh(0.5) else None,
                          math.degrees(bridge.command.value[1]) if commanded else None)
        self.hitch_row.setVisible(trailer)
        self.hitch.set(math.degrees(bridge.hitch.value) if bridge.hitch.fresh(0.5) else None, None)
        text = f"{bridge.command.value[0]:+.2f} m/s   {math.degrees(bridge.command.value[1]):+.1f}°" if commanded else "—"
        if manual or differential:
            diagnostic = getattr(bridge, "base_diagnostic", None)
            self.base_diagnostic.setText(diagnostic.value if diagnostic is not None and diagnostic.fresh(.5) else "—")
            wheels = getattr(bridge, "wheel_feedback", None)
            self.wheel_feedback.setText(f"L {wheels.value[0]:+.1f} · R {wheels.value[1]:+.1f} cm"
                                       if wheels is not None and wheels.fresh(.5) else "—")
            command = getattr(bridge, "wheel_command", None)
            text = f"L {command.value[0]:+.0f} · R {command.value[1]:+.0f} RPM" if command is not None and command.fresh(.5) else "—"
            if differential:
                command = getattr(bridge, "differential_command", None)
                text = f"{command.value[0]:+.2f} m/s   {math.degrees(command.value[1]):+.1f}°/s" if command is not None and command.fresh(.5) else "—"
        if self.command.text() != text:
            self.command.setText(text)
        planner = "Not running"
        if self.connected and self.state == 3:
            planner = bridge.planner_status.get(status.planner, "") or "Waiting for a goal"
        elif self.connected:
            bridge.planner_status.clear()  # a planner's latched status belongs to its own run
            getattr(bridge, "controller_status", {}).clear()
        if self.planner_status.text() != planner:
            self.planner_status.setText(planner)
        if differential:
            control = getattr(bridge, "controller_status", {}).get(status.controller, "Not running")
            if self.state == ENGAGED and status.mode == "robot":
                if not bridge.control_mode.fresh(.3):
                    control = "Motion paused: waiting for fresh command selector feedback."
                elif bridge.control_mode.value == 6:
                    control = "Motion paused: command selector is waiting for the base/gamepad."
                elif bridge.control_mode.value != 1:
                    control = "Motion paused: release both bumpers, then hold ROS enable (right bumper by default) to drive."
            if self.controller_status.text() != control:
                self.controller_status.setText(control)
