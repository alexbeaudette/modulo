"""Sensor checks, recording and map generation controls."""
import time

from .panel_state import IDLE, CHECKING, RECORDING, MAPPING, SENSOR_TONES, SENSOR_TIPS
from .qt import QtCore, QtWidgets
from .widgets import bag_label, set_chip


class MappingControls:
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
