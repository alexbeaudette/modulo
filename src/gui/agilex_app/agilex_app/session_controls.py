"""Session setup, live settings and lifecycle controls."""
import time

from .panel_state import (
    IDLE, STARTING, OBSERVING, ENGAGED, STOPPING, CHECKING, RECORDING, MAPPING, STATE_NAMES, STATE_TONES,
)
from .parking_spots import map_label
from .qt import QtCore, QtWidgets
from .widgets import ToggleSwitch, set_chip, set_tone


class SessionControls:
    def _session(self, layout):
        self.state_chip = self._chip()
        session = self._card(layout, "SESSION", self.state_chip)
        self.setup = QtWidgets.QWidget()
        setup = QtWidgets.QVBoxLayout(self.setup)
        setup.setContentsMargins(0, 0, 0, 0)
        setup.setSpacing(6)
        modes, (self.simulation, self.robot) = self._segmented("Simulation", "Robot")
        self.simulation.setObjectName("simulation")
        self.robot.setObjectName("real")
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
        self.max_speed = QtWidgets.QDoubleSpinBox()
        self.max_speed.setRange(.05, .5)
        self.max_speed.setDecimals(2)
        self.max_speed.setSingleStep(.05)
        self.max_speed.setSuffix(" m/s")
        self.max_speed.setValue(.3)
        self.max_speed.setKeyboardTracking(False)
        self.max_speed.setToolTip("Autonomous speed limit, up to the Hunter's 0.50 m/s cap. "
                                  "Press Enter or leave this field to apply. While engaged, "
                                  "pauses motion and replans the saved goal at the new limit. "
                                  "Lower reverse limits still apply.")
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

    def _primary(self):
        command = {0: "START", 2: "ENGAGE", 3: "DISENGAGE"}.get(self.state)
        if command:
            self.bridge.send(command)

    def _setup_fields(self):
        return dict(mode="robot" if self.robot.isChecked() else "simulation", trailer=self.trailer.isChecked(),
                    map=self.map_box.currentData() or "", planner=self.planner_box.currentData() or "",
                    controller=self.controller_box.currentData() or "", can_interface=self.can.text().strip(),
                    imu_port=self.imu.text().strip(), steer_delay_s=self.sim_delay.value(),
                    max_speed_mps=self.max_speed.value())

    def _send_setup(self):
        self.bridge.send("CONFIGURE", **self._setup_fields())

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
        self._fill(self.map_box, list(status.maps), [map_label(name) for name in status.maps], status.map)
        self.map_box.setToolTip(self.map_box.currentText())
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
        robot = connected and status.mode == "robot"
        self.hardware_note.setVisible(robot)
        self.layer_buttons["LiDAR"].setVisible(robot or not connected)
        self.max_speed_row.setVisible(connected)
        self.max_speed.setEnabled(connected and state in (IDLE, OBSERVING, ENGAGED))
        if connected and not self.max_speed.hasFocus():
            self.max_speed.setValue(getattr(status, "max_speed_mps", .3))
        self.sim_delay_row.setVisible(connected and status.mode == "simulation")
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
        if self.message.text() != message:
            self.message.setText(message)
        set_tone(self.message, "bad" if bad else "")
