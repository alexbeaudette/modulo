"""Session controls for the driving app."""
import time

from .panel_state import (
    CHECKING, ENGAGED, IDLE, MAPPING, OBSERVING, RECORDING, STARTING, STATE_NAMES, STATE_TONES,
    STOPPING,
)
from .qt import QtCore, QtWidgets
from .widgets import Card, ToggleSwitch, set_chip, set_tone


class SessionCard(Card):
    def __init__(self, panel):
        state_chip = self._chip()
        super().__init__(panel, "SESSION", state_chip)
        self.state_chip = state_chip
        self.shown = None
        session = self.body
        self.setup = QtWidgets.QWidget()
        setup = QtWidgets.QVBoxLayout(self.setup)
        setup.setContentsMargins(0, 0, 0, 0)
        setup.setSpacing(6)
        modes, (self.simulation, self.robot) = self._segmented("Simulation", "Robot")
        self.simulation.setObjectName("simulation")
        self.robot.setObjectName("real")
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
        for button in (self.primary, self.stop):
            button.setProperty("sessionAction", True)
            button.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Minimum)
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

    def _setup_fields(self):
        return dict(vehicle_profile=self.panel.profiles._vehicle_path, mode="robot" if self.robot.isChecked() else "simulation", trailer=self.trailer.isChecked(),
                    operation=(self.operation_box.currentData() or "") if self.robot.isChecked() else "autonomy",
                    map=self.map_box.currentData() or "", planner=self.planner_box.currentData() or "",
                    controller=self.controller_box.currentData() or "", steer_delay_s=self.sim_delay.value(),
                    max_speed_mps=self.max_speed.value())

    def _send_setup(self):
        self.bridge.send("CONFIGURE", **self._setup_fields())

    def _primary(self):
        command = {0: "START", 2: "ENGAGE", 3: "DISENGAGE"}.get(self.panel.state)
        if command:
            self.bridge.send(command)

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

    def refresh(self, status):
        connected, state = self.panel.connected, self.panel.state
        manual = connected and getattr(status, "operation", "autonomy") in ("manual", "mapping")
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
            set_chip(self.state_chip, "Offline", "bad")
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
        bad = self.panel.reply is not None and not self.panel.reply[0] and time.monotonic() < self.panel.reply_until
        if bad:
            message = self.panel.reply[1]
        elif not connected:
            message = "Display only. Start ./launch.sh for session controls."
        else:
            message = problem if state == IDLE and problem else status.message
        if self.message.text() != message:
            self.message.setText(message)
        set_tone(self.message, "bad" if bad else "")
