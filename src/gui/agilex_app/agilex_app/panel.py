"""The AgileX panel, as in RViz (src/gui/agilex_rviz): session, sensors, vehicle, pose and goal, view."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np

from . import theme
from .human_presence import PresenceClient
from .map_view import LAYERS
from .pedestrian_alignment import load_alignment, store_map_alignment, verify_map_alignment
from .pedestrian_configuration import bind_configuration
from .qt import QtCore, QtGui, QtWidgets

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


def select_json_file(parent, title, initial_path):
    # Keep the picker owned by the app window. Desktop/native picker plugins
    # can fail to appear or open behind the app on the robot's Linux desktop.
    path, _ = QtWidgets.QFileDialog.getOpenFileName(
        parent.window(), title, str(initial_path), "JSON (*.json)", "",
        QtWidgets.QFileDialog.DontUseNativeDialog)
    return path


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


def set_elided(label, text, lines):
    """Fixed-height text: at most `lines` lines, the last elided; the full text in the tooltip."""
    metrics, width = label.fontMetrics(), max(label.width(), 50)
    words, rows = " ".join(text.split()), []
    while words and len(rows) < lines - 1:
        fit = len(words)
        while fit > 0 and metrics.horizontalAdvance(words[:fit]) > width:
            space = words.rfind(" ", 0, fit)
            fit = space if space > 0 else fit - 1
        rows.append(words[:fit])
        words = words[fit:].strip()
    if words:
        rows.append(metrics.elidedText(words, QtCore.Qt.ElideRight, width))
    shown = "\n".join(rows)
    if label.text() != shown:
        label.setText(shown)
    label.setToolTip("" if shown == " ".join(text.split()) else text)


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
        self._goal(layout)
        self._presence(layout)
        self._vehicle(layout)
        self._view(layout)
        self._hitch_calibration(layout)
        note = QtWidgets.QLabel("Software stop only: the robot's e-stop stays independent.")
        note.setObjectName("note")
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
        title = QtWidgets.QLabel("AgileX")
        title.setObjectName("title")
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
        for widget in (title, None, self.record, self.logs, self.terminals):
            header.addStretch() if widget is None else header.addWidget(widget)
        layout.addLayout(header)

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
        self.trailer = ToggleSwitch()
        self.trailer.setChecked(True)
        setup.addWidget(self._row("Trailer", self.trailer))
        self.map_box, self.planner_box, self.controller_box = (QtWidgets.QComboBox() for _ in range(3))
        for label, combo in (("Map", self.map_box), ("Planner", self.planner_box), ("Controller", self.controller_box)):
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.activated.connect(lambda *_: self._send_setup())
            setup.addWidget(self._row(label, combo))
        self.robot_io = QtWidgets.QWidget()
        io = QtWidgets.QVBoxLayout(self.robot_io)
        io.setContentsMargins(0, 0, 0, 0)
        io.setSpacing(6)
        self.can, self.imu = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        for label, edit in (("CAN", self.can), ("IMU port", self.imu)):
            edit.editingFinished.connect(self._send_setup)
            io.addWidget(self._row(label, edit))
        self.robot_io.hide()
        setup.addWidget(self.robot_io)
        session.addWidget(self.setup)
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
        self.message.setFixedHeight(2 * self.message.fontMetrics().lineSpacing() + 2)
        self.message.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.message.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        session.addWidget(self.message)
        self._collision_override_controls(session)
        chips = QtWidgets.QHBoxLayout()
        chips.setSpacing(6)
        self.health = [self._chip() for _ in range(5)]
        for chip in self.health:
            chip.hide()
            chips.addWidget(chip)
        chips.addStretch()
        session.addLayout(chips)
        self.pedestrian_motion = QtWidgets.QWidget()
        self.pedestrian_motion_layout = QtWidgets.QVBoxLayout(self.pedestrian_motion)
        self.pedestrian_motion_layout.setContentsMargins(0, 0, 0, 0)
        self.pedestrian_motion.hide()
        session.addWidget(self.pedestrian_motion)

    def _sensors(self, layout):
        sensors = self._card(layout, "SENSORS AND MAPPING")
        self.sensors_card = sensors.parentWidget()
        chips = QtWidgets.QHBoxLayout()
        chips.setSpacing(6)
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
        self.record_sensors.setToolTip("Start the LiDAR, IMU and CAN (receive-only) and record them to "
                                       "rosbags/mapping_<time>/ while you drive with the RC remote, "
                                       "as ./launch_terminals.sh mapping does")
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
        self.sensors_card.hide()

    def _new_name(self, title, label, default=""):
        name, accepted = QtWidgets.QInputDialog.getText(
            self, title, label + "\nLetters, digits, underscores and hyphens.", text=default)
        return name.strip() if accepted else None

    def _hitch_calibration(self, layout):
        body = self._card(layout, "HITCH CALIBRATION")
        self.hitch_calibration_card = body.parentWidget()
        hint = QtWidgets.QLabel("Align truck and trailer. Hold still for 3–5 seconds, then press Set 0°. "
                               "Recording alone does not save calibration.")
        hint.setWordWrap(True)
        body.addWidget(hint)
        self.hitch_start = QtWidgets.QPushButton("Start calibration recording")
        self.hitch_start.clicked.connect(self._start_hitch_calibration)
        body.addWidget(self.hitch_start)
        self.hitch_zero = QtWidgets.QPushButton("Set 0° (straight)")
        self.hitch_zero.setEnabled(False)
        self.hitch_zero.clicked.connect(lambda: self.bridge.calibrate_hitch())
        body.addWidget(self.hitch_zero)
        self.hitch_preview = QtWidgets.QCheckBox("Show trailer detection points")
        self.hitch_preview.setToolTip("Green points are used by the estimator; the green box is its detection region.")
        self.hitch_preview.toggled.connect(self._preview_hitch)
        body.addWidget(self.hitch_preview)
        self.hitch_readout = QtWidgets.QLabel("Waiting for estimator")
        self.hitch_readout.setWordWrap(True)
        body.addWidget(self.hitch_readout)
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
        self.hitch_calibration_card.setVisible(visible and self.state in (IDLE, OBSERVING, RECORDING))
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
                     "Estimate rejected / angle unstable — check trailer detection points and region"
                     if 'filtered_deg' in data and data['filtered_deg'] is None else
                     "Waiting for stationary CAN feedback" if not data.get('stationary') else
                     "Steady — ready to zero" if data.get("ready") else
                     "Angle unstable — check trailer detection points and region" if std is not None and std > 2. else
                     f"Collecting steady samples: {data.get('samples', 0)}/25; need at least 3 seconds")
            if not active:
                state = "Disengage to calibrate" if self.state == ENGAGED else "Start sensors to set 0°; recording alone does not save zero."
            self.hitch_readout.setText(f"Angle {angle_text} · raw {raw_text}\n"
                                      f"{data.get('points', 0)} points · variation {jitter}\n{state}")
            self.hitch_zero.setToolTip("Save the current aligned pose as 0°" if self.hitch_zero.isEnabled() else state)
            if not self._hitch_settings_loaded:
                for key, spin in self.hitch_roi.items():
                    spin.setValue(data[key])
                self.hitch_flip.setChecked(data['hitch_angle_sign'] < 0)
                self._hitch_settings_loaded = True
        else:
            message = ("Waiting for live estimator feedback" if active else
                       "Start calibration recording or Start an observation session to set 0°. "
                       "A saved recording does not apply calibration automatically.")
            self.hitch_readout.setText(message)
            self.hitch_zero.setToolTip(message)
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

    def _make_map(self):
        bag = self.bag_box.currentData() or ""
        name = self._new_name("Make map", "Map name (blank uses the recording name):", bag)
        if name is not None:
            self.bridge.send("MAKE_MAP", bag=bag, map=name)

    def _presence(self, layout):
        card = self._card(layout, "LAB PEDESTRIANS")
        self.presence_card = card.parentWidget()
        self.presence_card.setVisible(getattr(self.bridge.status.value, "mode", None) != "simulation")
        self.presence_client = PresenceClient()
        self._presence_endpoint = ""
        self._presence_error = ""
        self._presence_alignment_map = None
        self._presence_alignment_path = ""
        self._presence_alignment_error = ""
        self._presence_settings = QtCore.QSettings("agilex_stack", "app")
        self.lab_address = QtWidgets.QLineEdit()
        self.lab_address.setPlaceholderText("http://LAB_IP:8765")
        self.lab_address.setText(str(self._presence_settings.value("lab_presence_url", "")))
        self.lab_address.setToolTip("Address of the node 3 status server on the lab computer")
        card.addWidget(self.lab_address)
        self.presence_connect = QtWidgets.QPushButton("Connect")
        self.presence_connect.clicked.connect(self._connect_presence)
        self.lab_address.textChanged.connect(self._update_presence_button)
        card.addWidget(self.presence_connect)
        self.presence_status = self._chip()
        self.presence_status.setText("Data unavailable")
        card.addWidget(self.presence_status)
        self.presence_detail = QtWidgets.QLabel("Not connected")
        self.presence_detail.setObjectName("muted")
        self.presence_detail.setWordWrap(True)
        card.addWidget(self.presence_detail)
        self.presence_positions = QtWidgets.QLabel()
        self.presence_positions.setObjectName("muted")
        self.presence_positions.setWordWrap(True)
        card.addWidget(self.presence_positions)
        self.presence_alignment = QtWidgets.QLabel("Map alignment required")
        self.presence_alignment.setObjectName("muted")
        self.presence_alignment.setWordWrap(True)
        card.addWidget(self.presence_alignment)
        self.load_presence_alignment = QtWidgets.QPushButton("Load map alignment…")
        self.load_presence_alignment.clicked.connect(self._load_presence_alignment)
        card.addWidget(self.load_presence_alignment)
        self.verify_presence_alignment = QtWidgets.QPushButton("Verify alignment…")
        self.verify_presence_alignment.setEnabled(False)
        self.verify_presence_alignment.clicked.connect(self._verify_presence_alignment)
        card.addWidget(self.verify_presence_alignment)
        self._alignment_process = None
        self.generate_presence_alignment = QtWidgets.QPushButton("Generate map alignment")
        self.generate_presence_alignment.setToolTip(
            "Match the bundled node 3 cloud to the selected map. Use a new capture if the sensor has moved.")
        self.generate_presence_alignment.clicked.connect(self._generate_presence_alignment)
        card.addWidget(self.generate_presence_alignment)
        self.alignment_generation_status = QtWidgets.QLabel()
        self.alignment_generation_status.setWordWrap(True)
        card.addWidget(self.alignment_generation_status)
        self.alignment_diagnostics = QtWidgets.QPushButton("Open alignment results")
        self.alignment_diagnostics.hide()
        self.alignment_diagnostics.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(self._alignment_output))))
        card.addWidget(self.alignment_diagnostics)
        self.load_generated_alignment = QtWidgets.QPushButton("Load generated alignment")
        self.load_generated_alignment.hide()
        self.load_generated_alignment.clicked.connect(lambda: self._apply_presence_alignment(
            self._alignment_output / "node3_alignment_candidate.json"))
        card.addWidget(self.load_generated_alignment)
        self.pedestrian_enable = ToggleSwitch()
        self.pedestrian_enable.setAccessibleName("Pedestrian protection")
        self.pedestrian_enable.clicked.connect(self._toggle_pedestrian_protection)
        card.addWidget(self._row("Pedestrian protection", self.pedestrian_enable))
        self.pedestrian_configure = QtWidgets.QPushButton("Configure protection…")
        self.pedestrian_configure.clicked.connect(self._configure_pedestrian_protection)
        card.addWidget(self.pedestrian_configure)
        self.pedestrian_configuration = QtWidgets.QLabel()
        self.pedestrian_configuration.setWordWrap(True)
        self.pedestrian_configuration.setObjectName("muted")
        card.addWidget(self.pedestrian_configuration)
        note = QtWidgets.QLabel("Pedestrian protection OFF · display only")
        note.setObjectName("chip")
        set_tone(note, "warn")
        note.setWordWrap(True)
        self.pedestrian_motion_layout.addWidget(note)
        self.pedestrian_runtime = note
        self.pedestrian_runtime_detail = QtWidgets.QLabel()
        self.pedestrian_runtime_detail.setObjectName("muted")
        self.pedestrian_runtime_detail.setWordWrap(True)
        self.pedestrian_motion_layout.addWidget(self.pedestrian_runtime_detail)
        self.pedestrian_release = QtWidgets.QPushButton("Confirm route clear / release hold")
        self.pedestrian_release.setEnabled(False)
        self.pedestrian_release.setToolTip(
            "Check the entire continuing route and surroundings before confirming. "
            "The supervisor checks fresh detections and measured rest before accepting. "
            "Without a route, this clears historical detections while keeping the hold; resend the goal to retry.")
        self.pedestrian_release.clicked.connect(lambda: self._pedestrian_action(False))
        self.pedestrian_motion_layout.addWidget(self.pedestrian_release)
        self.pedestrian_reset = QtWidgets.QPushButton("Reset pedestrian source")
        self.pedestrian_reset.setEnabled(False)
        self.pedestrian_reset.setToolTip(
            "Acknowledge a restarted or reordered source. This does not release the vehicle hold.")
        self.pedestrian_reset.clicked.connect(lambda: self._pedestrian_action(True))
        card.addWidget(self.pedestrian_reset)

    def _protection_bindings(self):
        status = self.bridge.status.value
        if not self.bridge.connected() or status.state != IDLE:
            raise ValueError("Stop the session before configuring pedestrian protection")
        if status.planner not in ('truck_hybrid_astar', 'v5_planner', 'cpp_v5_planner'):
            raise ValueError('Select Truck Hybrid A*, V5 or C++ V5 for pedestrian protection')
        self._restore_presence_alignment()
        if self.view._lanelet_name != status.map:
            raise ValueError("Wait for the selected map to load")
        alignment = self._presence_alignment_path
        if not alignment:
            raise ValueError("Load map alignment first")
        root = Path(os.environ.get("AGILEX_STACK_ROOT", ".")).resolve()
        maps = Path(os.environ.get("AGILEX_MAPS") or root / "maps")
        return dict(map_id=status.map, map_file=maps / status.map / "lanelet2_map.osm",
                    alignment_path=alignment, source_url=self.lab_address.text().strip(), mode=status.mode,
                    directory=root / "config/pedestrian/app")

    def _bind_pedestrian_profile(self, settings):
        path = bind_configuration(settings, **self._protection_bindings())
        self._presence_settings.setValue("pedestrian_profile", path)
        self.bridge.send("SET_PEDESTRIAN_CONFIG", pedestrian_config=path)

    def _toggle_pedestrian_protection(self, on):
        # Reflect the requested state only after the session manager accepts it.
        if not on:
            self.bridge.send("SET_PEDESTRIAN_CONFIG", pedestrian_config="")
        else:
            status = self.bridge.status.value
            profile = (getattr(status, "pedestrian_config", "") or
                       self._presence_settings.value("pedestrian_profile", ""))
            if not profile:
                self._configure_pedestrian_protection()
            else:
                try:
                    self._bind_pedestrian_profile(json.loads(Path(profile).read_text()))
                except (OSError, ValueError, TypeError, KeyError) as error:
                    QtWidgets.QMessageBox.warning(self, "Cannot enable pedestrian protection", str(error))
        self._show_pedestrian_runtime()

    def _configure_pedestrian_protection(self):
        try:
            bindings = self._protection_bindings()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "Cannot configure pedestrian protection", str(error))
            return
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Pedestrian protection · truck and trailer")
        dialog.resize(700, 650)
        layout = QtWidgets.QVBoxLayout(dialog)
        summary = QtWidgets.QLabel(f"Map: {bindings['map_id']}\nAlignment: {bindings['alignment_path']}\n"
                                  f"Sensor: {bindings['source_url']}\n"
                                  f"Session: {'Robot' if bindings['mode'] == 'robot' else 'Simulation'}\n"
                                  "person_radius_m sets the final circle radius in metres. Robot draft values are provisional "
                                  "assumptions, not measurements; simulation examples are for Simulation. "
                                  "Use Lab pedestrians → Verify alignment… after the physical position check.")
        summary.setWordWrap(True)
        layout.addWidget(summary)
        error_label = QtWidgets.QLabel()
        error_label.setWordWrap(True)
        error_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        error_label.setStyleSheet(f"color: {theme.BAD};")
        layout.addWidget(error_label)
        editor = QtWidgets.QPlainTextEdit()
        layout.addWidget(editor)

        def show_profile(path):
            data = json.loads(Path(path).read_text())
            editable = {k: data[k] for k in ("deployment", "policy", "cloud")}
            if "assumptions" in data:
                editable["assumptions"] = data["assumptions"]
            editor.setPlainText(json.dumps(editable, indent=2))

        status = self.bridge.status.value
        profile = getattr(status, "pedestrian_config", "") or self._presence_settings.value("pedestrian_profile", "")
        if not profile:
            from ament_index_python.packages import get_package_share_directory
            filename = "pedestrian.robot-draft.json" if bindings['mode'] == 'robot' else "pedestrian.example.json"
            profile = Path(get_package_share_directory("agilex_bringup")) / "config" / filename
        try:
            show_profile(profile)
        except (OSError, ValueError, KeyError, TypeError) as error:
            editor.setPlainText(str(error))
        load = QtWidgets.QPushButton("Load experiment settings…")
        load.setAutoDefault(False)

        def load_profile():
            path = select_json_file(dialog, "Load pedestrian settings", profile)
            if path:
                try:
                    show_profile(path)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    QtWidgets.QMessageBox.warning(dialog, "Cannot load settings", str(error))

        load.clicked.connect(load_profile)
        layout.addWidget(load)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        save_button = buttons.button(QtWidgets.QDialogButtonBox.Save)
        save_button.setText("Save and enable protection")
        save_button.setDefault(True)
        buttons.rejected.connect(dialog.reject)

        def save():
            try:
                self._bind_pedestrian_profile(json.loads(editor.toPlainText()))
                dialog.accept()
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                message = str(error)
                if message == "Load settings for deployment robot_experiment":
                    message = ("The session is in Robot mode, but these settings are the simulation example. "
                               "Load robot experiment settings with measured braking, reaction time and uncertainty bounds.")
                elif "physical_validation=verified" in message:
                    message = ("The saved map alignment is still an unverified candidate. Check the mapped person "
                               "positions against actual positions in the lab, then use Lab pedestrians → "
                               "Verify alignment… and confirm the check. Reopen Configure protection… afterward.")
                error_label.setText("Protection was not enabled: " + message)
                QtWidgets.QMessageBox.warning(dialog, "Pedestrian protection was not enabled", message)

        buttons.accepted.connect(save)
        layout.addWidget(buttons)
        dialog.exec()

    def _pedestrian_action(self, reset_source):
        action = getattr(self.bridge, "pedestrian_action", None)
        if action is not None:
            action(reset_source=reset_source)
        self._show_pedestrian_runtime()

    def _show_pedestrian_runtime(self):
        latest = getattr(self.bridge, "pedestrian_decision", None)
        data = latest.value if latest is not None and latest.fresh(.3) else None
        current = getattr(self.bridge, "status", None)
        session = current.value if current is not None and self.bridge.connected() else None
        configured = bool(session and getattr(session, "pedestrian_config", ""))
        self.pedestrian_motion.setVisible(configured)
        self.pedestrian_enable.setChecked(configured)
        editable = bool(session and session.state == IDLE)
        self.pedestrian_enable.setEnabled(editable)
        self.pedestrian_configure.setEnabled(editable)
        tip = "Stop the session to change protection. Optional; supports every controller with Truck Hybrid A*, V5 or C++ V5."
        self.pedestrian_enable.setToolTip(tip)
        self.pedestrian_configure.setToolTip(tip)
        config_detail = "Protection OFF · detections are display only. Driving remains available."
        if configured:
            config_detail = f"Configuration: {session.pedestrian_config}"
            try:
                settings = json.loads(Path(session.pedestrian_config).read_text())
                config_detail = (f"Map: {settings['map_id']} · {settings['deployment']}\n"
                                 f"Sensor: {settings['source_url']}\nAlignment: {settings['alignment_path']}\n"
                                 f"Person circle radius: {settings['policy'].get('person_radius_m', .3):.2f} m")
                assumptions = settings.get('assumptions')
                if isinstance(assumptions, dict) and assumptions.get('status') == 'draft_unvalidated':
                    config_detail += "\nDraft assumptions · physical bounds unvalidated"
            except (OSError, ValueError, KeyError, TypeError):
                config_detail += " · unavailable; configure again"
        self.pedestrian_configuration.setText(config_detail)
        mismatch = bool(data and session and (
            (data.get("map_id") and data["map_id"] != session.map)
            or ("trailer" in data and data["trailer"] != session.trailer)))
        enabled = bool(data and data["enabled"] and not mismatch and configured
                       and session.state == ENGAGED)
        waiting_for_route = bool(enabled and data["reason"] == "waiting_for_route")
        self.pedestrian_release.setText("Confirm clear before retrying goal" if waiting_for_route else
                                        "Confirm route clear / release hold")
        self.pedestrian_release.setEnabled(bool(enabled and data["stop_requested"]
                                               and data["operator_release_required"]))
        self.pedestrian_release.setVisible(bool(enabled and data["operator_release_required"]))
        self.pedestrian_reset.setEnabled(bool(data and configured and not mismatch
            and session.state == ENGAGED and not data['source_fresh']))
        if enabled:
            label = f"Pedestrian control: {data['state']} · limit {data['speed_limit_mps']:.2f} m/s"
            detail = (f"Source {'fresh' if data['source_fresh'] else 'unavailable'} · {data['reason']}"
                      + (f" · {data['source_reason']}" if data.get("source_reason") else "")
                      + (f" · replan {data['replan_state']}" if data.get("replan_state") else ""))
            if data["operator_release_required"]:
                detail += (" · Check the route, confirm clear, then resend the goal." if waiting_for_route else
                           " · Check the route and confirm clear to resume.")
            elif data["state"] == "CLEARING":
                detail += " · Resuming automatically after the route stays clear."
            tone = "warn" if data["stop_requested"] or not data["source_fresh"] else "good"
        else:
            label = "Protection requested · waiting for Engage" if configured else "Pedestrian protection OFF · display only"
            detail = "Detections alone do not enable protection."
            tone = "warn"
            if configured and session.state == ENGAGED:
                label = "Pedestrian hold · session inhibited" if data and not mismatch else "Pedestrian protection fault"
                detail = ("Supervisor configuration does not match this session" if mismatch else
                          f"{data['reason']} · {data.get('source_reason', '')}" if data else "Pedestrian supervisor unavailable")
                tone = "bad"
        self.pedestrian_runtime.setText(label)
        set_tone(self.pedestrian_runtime, tone)
        reply = getattr(self.bridge, "pedestrian_reply", None)
        if reply:
            detail += " · " + reply[1]
        self.pedestrian_runtime_detail.setText(detail)

    def _generate_presence_alignment(self):
        if self._alignment_process is not None:
            return
        map_name = self.view._lanelet_name
        if not map_name:
            self.alignment_generation_status.setText("Select a map first.")
            return
        status = self.bridge.status.value
        if self.bridge.connected() and status.map != map_name:
            self.alignment_generation_status.setText("Wait for the selected map to finish loading.")
            return
        root = Path(os.environ.get("AGILEX_STACK_ROOT", ".")).resolve()
        self._alignment_map = map_name
        self._alignment_output = root / "config/pedestrian_alignments" / f"app_{time.time_ns()}"
        self._alignment_log = ""
        process = QtCore.QProcess(self)
        self._alignment_process = process
        process.setWorkingDirectory(str(root))
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self._alignment_progress)
        process.finished.connect(self._alignment_finished)
        process.errorOccurred.connect(self._alignment_process_error)
        self.generate_presence_alignment.setEnabled(False)
        self.generate_presence_alignment.setText("Generating alignment…")
        self.alignment_generation_status.setText(f"Matching node 3 to {map_name}. This may take a few minutes.")
        self.alignment_diagnostics.hide()
        self.load_generated_alignment.hide()
        process.start("bash", [str(root / "scripts/align_pedestrians.sh"), "--map", map_name,
                               "--output", str(self._alignment_output)])

    def _alignment_progress(self):
        process = self._alignment_process
        if process is None:
            return
        self._alignment_log = (self._alignment_log + bytes(process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"))[-16000:]
        self.alignment_generation_status.setToolTip(self._alignment_log)
        lines = self._alignment_log.strip().splitlines()
        if lines:
            self.alignment_generation_status.setText(lines[-1])

    def _alignment_process_error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self._alignment_log = self._alignment_process.errorString()
            self._alignment_finished(-1, QtCore.QProcess.CrashExit)

    def _alignment_finished(self, exit_code, exit_status):
        self._alignment_progress()
        process, self._alignment_process = self._alignment_process, None
        if process is None:
            return
        process.deleteLater()
        self.generate_presence_alignment.setEnabled(True)
        self.generate_presence_alignment.setText("Generate map alignment")
        self.alignment_diagnostics.setVisible(self._alignment_output.is_dir())
        self.alignment_generation_status.setToolTip(self._alignment_log)
        if exit_code != 0 or exit_status != QtCore.QProcess.NormalExit:
            lines = self._alignment_log.strip().splitlines()
            reason = lines[-1] if lines else "Alignment process stopped unexpectedly."
            self.alignment_generation_status.setText(f"Could not generate alignment: {reason}")
            return
        path = self._alignment_output / "node3_alignment_candidate.json"
        try:
            alignment = load_alignment(path)
            if alignment.map_name != self._alignment_map:
                raise ValueError("Generated alignment belongs to a different map")
        except (OSError, ValueError, TypeError) as error:
            self.alignment_generation_status.setText(f"Generated alignment could not be read: {error}")
            return
        self.load_generated_alignment.show()
        if self.view._lanelet_name != self._alignment_map:
            self.alignment_generation_status.setText(
                f"Alignment generated for {self._alignment_map}. Select that map and load the result.")
            return
        self.alignment_generation_status.setText(
            "Alignment generated. Open results to check the overlay, then load the generated alignment and check person positions in the lab.")

    def _load_presence_alignment(self):
        map_name = self.view._lanelet_name
        initial = (self._presence_alignment_path or (str(self._map_alignment_path(map_name)) if map_name else
                   str(Path(os.environ.get("AGILEX_STACK_ROOT", ".")) / "maps")))
        path = select_json_file(self, "Load pedestrian map alignment", initial)
        if not path:
            return
        self._apply_presence_alignment(path)

    def _verify_presence_alignment(self):
        try:
            self._restore_presence_alignment()
            map_name = self.view._lanelet_name
            alignment = self.view.pedestrian_alignment
            status = self.bridge.status.value
            if self.bridge.connected() and status.state != IDLE:
                raise ValueError("Stop the session before verifying the alignment")
            if self.bridge.connected() and status.map != map_name:
                raise ValueError("Wait for the selected map to finish loading")
            if not alignment or alignment.map_name != map_name or not self._presence_alignment_path:
                raise ValueError("Load an alignment for the selected map first")
            destination = self._map_alignment_path(map_name)
            map_file = destination.parent / "lanelet2_map.osm"
            if not map_file.is_file():
                raise ValueError("The selected map must be available locally to save verification")
            answer = QtWidgets.QMessageBox.question(
                self, "Verify physical alignment",
                f"Map: {map_name}\n\nHave you checked that the displayed person positions match actual "
                "positions in the lab?\n\nYes records your physical check for this map. "
                "It does not measure position error or enable pedestrian protection.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
            if answer != QtWidgets.QMessageBox.Yes:
                return
            verify_map_alignment(self._presence_alignment_path, destination, map_name, map_file)
            self._apply_presence_alignment(destination)
        except (OSError, ValueError, TypeError) as error:
            QtWidgets.QMessageBox.warning(self, "Cannot verify alignment", str(error))

    def _apply_presence_alignment(self, path):
        try:
            alignment = load_alignment(path)
            if alignment.map_name != self.view._lanelet_name:
                raise ValueError(f"This alignment is for {alignment.map_name}. "
                                 f"The selected map is {self.view._lanelet_name or 'not available'}. "
                                 "Use an alignment calculated for the selected map.")
        except (OSError, ValueError, TypeError) as error:
            QtWidgets.QMessageBox.warning(self, "Cannot load alignment", str(error))
            return False
        self.view.pedestrian_alignment = alignment
        self._presence_alignment_map = alignment.map_name
        self._presence_alignment_error = ""
        self._remember_presence_alignment(path, alignment.map_name)
        self._show_presence()
        return True

    def _map_alignment_path(self, map_name):
        root = Path(os.environ.get("AGILEX_MAPS") or Path(os.environ.get("AGILEX_STACK_ROOT", ".")) / "maps")
        return root / map_name / "pedestrian_alignment.json"

    def _remember_presence_alignment(self, path, map_name):
        destination = self._map_alignment_path(map_name)
        # A display-only client may not have the map locally. Retain the
        # external file in that case; real local maps carry their own copy.
        if destination.parent.is_dir():
            try:
                path = store_map_alignment(path, destination, map_name)
            except OSError as error:
                self._presence_alignment_error = f"Alignment loaded; could not save with map: {error}"
        self._presence_alignment_path = str(Path(path).resolve())
        self._presence_settings.setValue(self._presence_alignment_key(map_name), self._presence_alignment_path)

    @staticmethod
    def _presence_alignment_key(map_name):
        # Map names can contain slashes or be absolute; keep QSettings keys stable.
        return "lab_alignment_files/" + hashlib.sha256(map_name.encode()).hexdigest()

    def _restore_presence_alignment(self):
        map_name = self.view._lanelet_name
        if map_name == self._presence_alignment_map:
            return
        self._presence_alignment_map = map_name
        self._presence_alignment_error = ""
        self._presence_alignment_path = ""
        self.view.pedestrian_alignment = None
        if not map_name:
            return
        map_alignment = self._map_alignment_path(map_name)
        path = (str(map_alignment) if map_alignment.is_file() else
                self._presence_settings.value(self._presence_alignment_key(map_name), ""))
        if not path:
            return
        try:
            alignment = load_alignment(path)
            if alignment.map_name != map_name:
                raise ValueError("Saved file belongs to a different map")
            self.view.pedestrian_alignment = alignment
            self._remember_presence_alignment(path, map_name)
        except (OSError, ValueError, TypeError) as error:
            self._presence_alignment_error = f"Saved alignment unavailable: {error}. Load map alignment again."

    def _connect_presence(self):
        self._presence_error = ""
        address = self.lab_address.text().strip()
        if self.presence_client.connected and address == self._presence_endpoint:
            self.presence_client.close()
        else:
            try:
                endpoint = self.presence_client.connect(address)
                self._presence_endpoint = endpoint
                self.lab_address.setText(endpoint)
                self._presence_settings.setValue("lab_presence_url", endpoint)
            except ValueError as error:
                self._presence_error = str(error)
        self._update_presence_button()
        self._show_presence()

    def _update_presence_button(self):
        label = "Connect"
        if self.presence_client.connected:
            label = "Disconnect" if self.lab_address.text().strip() == self._presence_endpoint else "Reconnect"
        self.presence_connect.setText(label)

    def _show_presence(self):
        self.presence_card.setVisible(getattr(self.bridge.status.value, "mode", None) != "simulation")
        self._show_pedestrian_runtime()
        self._restore_presence_alignment()
        status = self.presence_client.status()
        self.view.presence = status
        label, tone, detail = status.display()
        self.presence_status.setText(label)
        set_tone(self.presence_status, tone)
        set_elided(self.presence_detail, self._presence_error or detail, 2)
        points = status.positions()
        if points:
            text = "; ".join(f"({x:.2f}, {y:.2f})" for x, y in points)
            self.presence_positions.setText(f"{status.frame_id} · metres: {text}")
        else:
            self.presence_positions.setText("")
        alignment = self.view.pedestrian_alignment
        if alignment is None:
            text = self._presence_alignment_error or "Map alignment required for the selected map"
        elif alignment.map_name != self.view._lanelet_name:
            text = f"Alignment is for map {alignment.map_name}; select that map or load another alignment"
        elif status.frame_id and alignment.source_frame != status.frame_id:
            text = f"Alignment needs frame {alignment.source_frame}; received {status.frame_id}"
        elif points is None and status.human_present is not None and label != "Data unavailable":
            text = "Update the lab helper to send person positions"
        else:
            if alignment.method == "global_raster_search_then_robust_planar_icp":
                if alignment.physical_validation == "verified":
                    text = f"Map alignment verified · cloud inlier RMS {alignment.rmse_m:.3f} m"
                else:
                    text = f"Candidate loaded · cloud inlier RMS {alignment.rmse_m:.3f} m"
                    text += " · check positions in the lab"
            else:
                label = "Map alignment verified" if alignment.physical_validation == "verified" else "Map alignment loaded"
                text = f"{label} · fit RMS {alignment.rmse_m:.3f} m"
            if self._presence_alignment_path:
                text += (" · saved with map" if Path(self._presence_alignment_path) ==
                         self._map_alignment_path(alignment.map_name).resolve() else " · saved in app settings")
        self.presence_alignment.setText(text)
        self.presence_alignment.setToolTip(self._presence_alignment_error or self._presence_alignment_path)
        session = self.bridge.status.value if self.bridge.connected() else None
        can_verify = bool(alignment and alignment.map_name == self.view._lanelet_name
                          and alignment.physical_validation != "verified")
        self.verify_presence_alignment.setEnabled(can_verify and (session is None or session.state == IDLE))
        self.verify_presence_alignment.setToolTip(
            "Stop the session before verifying the alignment" if session is not None and session.state != IDLE else
            "Already verified for this map" if alignment and alignment.physical_validation == "verified" else
            "Confirm your lab position check and save verification with the selected map")
        self.view.update()

    def closeEvent(self, event):
        if self._alignment_process is not None:
            self._alignment_process.kill()
            self._alignment_process.waitForFinished(1000)
        self.presence_client.close()
        self.view.presence = self.presence_client.status()
        super().closeEvent(event)

    def _vehicle(self, layout):
        vehicle = self._card(layout, "VEHICLE")
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(6)
        self.speed = QtWidgets.QLabel("—")
        self.speed.setObjectName("speed")
        unit = QtWidgets.QLabel("m/s")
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
        vehicle.addWidget(self._row("Steering", self.steering))
        self.hitch = Gauge("°", 80.0, 50.0, 68.75)
        self.hitch.setToolTip("Hitch angle: V5 plans within 68.75°; 80° is a jackknife")
        self.hitch_row = self._row("Hitch", self.hitch)
        vehicle.addWidget(self.hitch_row)
        self.planner_status = QtWidgets.QLabel("—")
        self.planner_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        vehicle.addWidget(self._row("Planner", self.planner_status))
        self.command = QtWidgets.QLabel("—")
        vehicle.addWidget(self._row("Command", self.command))
        tips = {"map": "Stop when the truck or trailer would come within the collision margin of a mapped wall "
                       "in the next second. Send the goal again to continue.",
                "lidar": "Stop when the truck or trailer would come within the collision margin of anything the "
                         "LiDAR sees (red points on the map) in the next second. Robot only."}
        self.collision_switches = {}
        for source, label in (("map", "Map stop"), ("lidar", "LiDAR stop")):
            switch = ToggleSwitch()
            switch.setChecked(self.bridge.collision_stop[source])
            switch.setToolTip(tips[source])
            switch.clicked.connect(lambda on, source=source: self.bridge.set_collision_stop(source, on))
            self.collision_switches[source] = switch
            vehicle.addWidget(self._row(label, switch))
        self.collision_notice = QtWidgets.QLabel()
        self.collision_notice.setObjectName("note")
        self.collision_notice.setWordWrap(True)
        vehicle.addWidget(self.collision_notice)

    def _collision_override_controls(self, layout):
        self.ignore_obstacle = QtWidgets.QPushButton("Ignore current obstacle")
        self.ignore_obstacle.setToolTip(
            "While stopped, ignore the captured local detection and resume the retained path or retry the goal. "
            "Lasts up to 30 seconds or 1 metre. Other locations and pedestrian stops remain checked. "
            "New goal, stale feedback or planner restart clears it. C++ V5 only.")
        self.ignore_obstacle.setEnabled(False)
        self.ignore_obstacle.clicked.connect(lambda: self.bridge.ignore_current_obstacle())
        layout.addWidget(self.ignore_obstacle)
        self.restore_collision = QtWidgets.QPushButton("Restore checks")
        self.restore_collision.clicked.connect(lambda: self.bridge.ignore_current_obstacle(False))
        self.restore_collision.setVisible(False)
        layout.addWidget(self.restore_collision)
        self.override_notice = QtWidgets.QLabel()
        self.override_notice.setObjectName("note")
        self.override_notice.setWordWrap(True)
        layout.addWidget(self.override_notice)

    def _show_collision_stops(self, status):
        unsupported = self.connected and status.planner not in ("v5_planner", "cpp_v5_planner")
        for source, switch in self.collision_switches.items():
            switch.setEnabled(not unsupported)
            switch.setChecked(False if unsupported else self.bridge.collision_stop[source])
        self.collision_notice.setText("Map and LiDAR collision stops are not implemented for this planner."
                                      if unsupported else "")
        self.collision_notice.setVisible(unsupported)
        latest = getattr(self.bridge, "collision_override", None)
        fresh = (self.connected and status.planner == "cpp_v5_planner"
                 and latest is not None and latest.fresh(.5))
        data = latest.value if fresh else {}
        active = data.get("active", False)
        self.ignore_obstacle.setEnabled(fresh and data.get("available", False) and not active)
        self.restore_collision.setVisible(active)
        source = "mapped wall" if data.get("source") == "map" else "LiDAR detection"
        notice = (f"Ignoring captured {source}: {data['seconds']:.0f} s / {data['metres']:.2f} m remaining."
                  if active else f"Stopped for a {source}. Ignore for up to 30 s / 1 m after checking the area."
                  if data.get("available") else
                  "Pedestrian stop active or feedback unavailable. This button cannot release a pedestrian stop."
                  if data.get("blocked_reason") == "pedestrian_hold" else
                  "Waiting for planner feedback. Restart the app and session if this persists."
                  if self.connected and status.planner == "cpp_v5_planner" and not fresh else "")
        self.override_notice.setText(notice)
        self.override_notice.setVisible(bool(notice))

    def _goal(self, layout):
        goal = self._card(layout, "POSE AND GOAL")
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
        fit.setToolTip("Show the whole map")
        fit.clicked.connect(self.view.fit_map)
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
        for index, name in enumerate(LAYERS):
            button = QtWidgets.QPushButton(name)
            button.setObjectName("layer")
            button.setCheckable(True)
            button.setChecked(self.view.layers[name])
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda on, name=name: self.view.set_layer(name, on))
            grid.addWidget(button, index // 4, index % 4)
        view.addLayout(grid)

    # ------------------------------------------------------------ actions

    def _primary(self):
        command = {0: "START", 2: "ENGAGE", 3: "DISENGAGE"}.get(self.state)
        if command:
            self.bridge.send(command)

    def _setup_fields(self):
        return dict(mode="robot" if self.robot.isChecked() else "simulation", trailer=self.trailer.isChecked(),
                    map=self.map_box.currentData() or "", planner=self.planner_box.currentData() or "",
                    controller=self.controller_box.currentData() or "", can_interface=self.can.text().strip(),
                    imu_port=self.imu.text().strip(), steer_delay_s=self.sim_delay.value())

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
        self._show_presence()
        if bridge.reply is not None:
            self.reply, bridge.reply = bridge.reply, None
            self.reply_until = time.monotonic() + 6.0
        self.connected = bridge.connected()
        status = bridge.status.value
        self.state = status.state if self.connected else 0
        self._show_session(status)
        self._show_sensors(status)
        self._show_hitch_calibration(status)
        trailer = status.trailer if self.connected else bridge.hitch.fresh(0.5)
        self._show_vehicle(status, trailer)
        self.view.trailer = trailer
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
        fields = (status.mode, status.trailer, status.map, status.planner, status.controller, status.can_interface,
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
        self._fill(self.map_box, list(status.maps), list(status.maps), status.map)
        self._fill(self.planner_box, list(status.planners), list(status.planner_labels), status.planner)
        self._fill(self.controller_box, list(status.controllers), list(status.controller_labels), status.controller)
        for combo in (self.map_box, self.planner_box, self.controller_box):
            combo.blockSignals(False)
        if not self.can.hasFocus():
            self.can.setText(status.can_interface)
        if not self.imu.hasFocus():
            self.imu.setText(status.imu_port)
        self.robot_io.setVisible(status.mode == "robot")

    def _show_session(self, status):
        connected, state = self.connected, self.state
        self.sim_delay_row.setVisible(connected and status.mode == "simulation")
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
        label, tone, enabled = "Start", "start", connected and state == IDLE
        if state == STARTING:
            label = "Starting…"
        elif state == OBSERVING:
            label, tone, enabled = "Engage", "engage", status.ready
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
        self.primary.setToolTip("Waiting for the feedback marked red below"
                                if state == OBSERVING and not status.ready else "")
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
        self.initial_button.setEnabled(state != 3)
        trailer = status.trailer if connected else self.trailer.isChecked()
        hint = "Drag on the map. Goal = trailer rear axle." if trailer else "Drag on the map. Goal = truck rear axle."
        if self.goal_hint.text() != hint:
            self.goal_hint.setText(hint)
        bad = self.reply is not None and not self.reply[0] and time.monotonic() < self.reply_until
        if bad:
            message = self.reply[1]
        elif not connected:
            message = "Display only. Start ./launch.sh for session controls."
        else:
            message = status.message
        set_elided(self.message, message, 2)
        set_tone(self.message, "bad" if bad else "")

    def _show_sensors(self, status):
        visible = self.connected and status.mode == "robot"
        self.sensors_card.setVisible(visible)
        if not visible:
            return
        for chip, name, code in zip(self.sensor_chips, status.sensors, status.sensor_states):
            set_chip(chip, name, SENSOR_TONES[min(code, 3)])
            chip.setToolTip(SENSOR_TIPS[min(code, 3)])
        self.check_sensors.setEnabled(self.state == IDLE)
        text = "Checking…" if self.state == CHECKING else "Check sensors"
        if self.check_sensors.text() != text:
            self.check_sensors.setText(text)
        recording = self.state == RECORDING
        self.record_sensors.setEnabled(self.state == IDLE or recording)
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
        self.make_map.setEnabled(self.state == IDLE and bool(bags))
        text = "Making…" if self.state == MAPPING else "Make map"
        if self.make_map.text() != text:
            self.make_map.setText(text)

    def _show_vehicle(self, status, trailer):
        self._show_collision_stops(status)
        bridge = self.bridge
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
        self.mode.setVisible(mode is not None)
        if mode:
            set_chip(self.mode, *mode)
        commanded = bridge.command.fresh(0.5)
        self.steering.set(math.degrees(bridge.steering.value) if bridge.steering.fresh(0.5) else None,
                          math.degrees(bridge.command.value[1]) if commanded else None)
        self.hitch_row.setVisible(trailer)
        self.hitch.set(math.degrees(bridge.hitch.value) if bridge.hitch.fresh(0.5) else None, None)
        text = f"{bridge.command.value[0]:+.2f} m/s   {math.degrees(bridge.command.value[1]):+.1f}°" if commanded else "—"
        if self.command.text() != text:
            self.command.setText(text)
        planner = "Not running"
        if self.connected and self.state == 3:
            planner = bridge.planner_status.get(status.planner, "") or "Waiting for a goal"
        elif self.connected:
            bridge.planner_status.clear()  # a planner's latched status belongs to its own run
        set_elided(self.planner_status, planner, 1)
