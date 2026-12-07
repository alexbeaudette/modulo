"""Sensors And Mapping controls for the driving app."""
import time

from .panel_state import CHECKING, IDLE, MAPPING, OBSERVING, RECORDING, SENSOR_TIPS, SENSOR_TONES
from .qt import QtCore, QtWidgets
from .widgets import Card, set_chip, bag_label


class MappingCard(Card):
    def __init__(self, panel):
        super().__init__(panel, "SENSORS AND MAPPING")
        sensors = self.body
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
        self.hide()

    def _record_sensors(self):
        if self.panel.state == RECORDING:
            self.bridge.send("STOP")
            return
        name = self.panel._new_name("Record sensors", "Rosbag name (blank uses a timestamp):")
        self.record_sensors.setChecked(False)
        if name is not None:
            self.bridge.send("RECORD_SENSORS", bag=name)

    def _save_slam(self):
        name = self.panel._new_name("Save SLAM map", "New map name:")
        if name:
            self.bridge.send("SAVE_SLAM_MAP", map=name)

    def _make_map(self):
        bag = self.bag_box.currentData() or ""
        name = self.panel._new_name("Make map", "Map name (blank uses the recording name):", bag)
        if name is not None:
            self.bridge.send("MAKE_MAP", bag=bag, map=name)

    def refresh(self, status):
        visible = self.panel.connected and status.mode == "robot"
        self.setVisible(visible)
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
        self.check_sensors.setEnabled(self.panel.state == IDLE and not getattr(status, "runtime_problem", ""))
        self.check_sensors.setToolTip("Check this vehicle's configured base, gamepad and sensors with motion inhibited.")
        text = "Checking…" if self.panel.state == CHECKING else "Check sensors"
        if self.check_sensors.text() != text:
            self.check_sensors.setText(text)
        slam = getattr(status, "operation", "autonomy") == "mapping"
        self.save_slam.setVisible(slam)
        self.save_slam.setEnabled(slam and self.panel.state == OBSERVING and status.ready)
        recording = self.panel.state == RECORDING
        mapping_problem = getattr(status, "mapping_problem", "")
        self.record_sensors.setEnabled((self.panel.state == IDLE and not mapping_problem) or recording)
        self.record_sensors.setToolTip(mapping_problem or "Record LiDAR, IMU and measured wheel speed while driving manually.")
        self.record_sensors.setChecked(recording)
        seconds = int(time.monotonic() - self.panel.recording_since)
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
        self.bag_box.setEnabled(self.panel.state == IDLE and bool(bags))
        self.make_map.setEnabled(self.panel.state == IDLE and bool(bags) and not mapping_problem)
        self.make_map.setToolTip(mapping_problem or "Create a map from the selected recording.")
        text = "Making…" if self.panel.state == MAPPING else "Make map"
        if self.make_map.text() != text:
            self.make_map.setText(text)
