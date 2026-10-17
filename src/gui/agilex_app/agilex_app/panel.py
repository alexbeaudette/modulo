"""The AgileX panel, as in RViz (src/gui/agilex_rviz): session, vehicle, pose and goal, view."""
import math
import time

from . import theme
from .map_view import LAYERS
from .qt import QtCore, QtGui, QtWidgets

MOVING_SPEED = 0.02   # [m/s]
STATE_NAMES = ("Idle", "Starting…", "Observing", "Engaged", "Stopping…")
STATE_TONES = ("", "accent", "accent", "good", "warn")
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
        self._vehicle(layout)
        self._goal(layout)
        self._view(layout)
        note = QtWidgets.QLabel("Software stop only: the robot's e-stop stays independent.")
        note.setObjectName("note")
        layout.addWidget(note)
        layout.addStretch()
        view.followChanged.connect(self._sync_follow)
        view.toolChanged.connect(self._sync_tool)

    # ------------------------------------------------------------ layout

    @staticmethod
    def _card(parent, title):
        frame = QtWidgets.QFrame()
        frame.setObjectName("card")
        body = QtWidgets.QVBoxLayout(frame)
        body.setContentsMargins(12, 9, 12, 10)
        body.setSpacing(7)
        heading = QtWidgets.QLabel(title)
        heading.setObjectName("cardTitle")
        body.addWidget(heading)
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
        self.record.clicked.connect(lambda: self.bridge.send("STOP_RECORDING" if self.was_recording else "RECORD"))
        self.logs = QtWidgets.QPushButton("Logs")
        self.logs.setObjectName("small")
        self.logs.setToolTip("Open this session's log folder")
        self.logs.clicked.connect(self._open_logs)
        self.state_chip = self._chip()
        for widget in (title, None, self.record, self.logs, self.state_chip):
            header.addStretch() if widget is None else header.addWidget(widget)
        layout.addLayout(header)

    def _session(self, layout):
        session = self._card(layout, "SESSION")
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
        chips = QtWidgets.QHBoxLayout()
        chips.setSpacing(6)
        self.health = [self._chip() for _ in range(5)]
        for chip in self.health:
            chip.hide()
            chips.addWidget(chip)
        chips.addStretch()
        session.addLayout(chips)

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
                    imu_port=self.imu.text().strip())

    def _send_setup(self):
        self.bridge.send("CONFIGURE", **self._setup_fields())

    def _send_exact(self, goal):
        x, y, yaw = (box.value() for box in self.fields)
        self.bridge.publish_pose(goal, x, y, math.radians(yaw))

    def _open_logs(self):
        status = self.bridge.status.value
        if status is not None and status.log_dir:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(status.log_dir))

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
        if self.connected and self.state <= 1:
            bridge.goal_sent = False  # a goal belongs to the session it was sent in
        self._show_session(status)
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
        if connected:
            set_chip(self.state_chip, STATE_NAMES[min(state, 4)], STATE_TONES[min(state, 4)])
            self._show_setup(status)
        else:
            set_chip(self.state_chip, "Offline", "")
        self.setup.setVisible(connected)
        self.actions.setVisible(connected)
        self.setup.setEnabled(connected and state == 0)
        label, tone, enabled = "Start", "start", connected and state == 0
        if state == 1:
            label = "Starting…"
        elif state == 2:
            label, tone, enabled = "Engage", "engage", status.ready
        elif state == 3:
            label, tone, enabled = "Disengage", "disengage", True
        elif state == 4:
            label = "Stopping…"
        if self.primary.text() != label:
            self.primary.setText(label)
        set_tone(self.primary, tone)
        self.primary.setEnabled(enabled)
        self.primary.setToolTip("Waiting for the feedback marked red below" if state == 2 and not status.ready else "")
        self.stop.setEnabled(connected and state in (2, 3))
        for index, chip in enumerate(self.health):
            visible = connected and index < len(status.feedback)
            chip.setVisible(visible)
            if visible:
                fresh = index < len(status.feedback_fresh) and status.feedback_fresh[index]
                set_chip(chip, status.feedback[index], "" if state == 0 else "good" if fresh else "bad")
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
        self.initial_button.setEnabled(state != 3)
        trailer = status.trailer if connected else self.trailer.isChecked()
        hint = "Drag on the map. Goal = trailer rear axle." if trailer else "Drag on the map. Goal = truck rear axle."
        if self.goal_hint.text() != hint:
            self.goal_hint.setText(hint)
        bad = self.reply is not None and not self.reply[0] and time.monotonic() < self.reply_until
        if bad:
            message = self.reply[1]
        elif not connected:
            message = "Display only. Start ./scripts/app.sh for session controls."
        else:
            message = status.message
        set_elided(self.message, message, 2)
        set_tone(self.message, "bad" if bad else "")

    def _show_vehicle(self, status, trailer):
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
