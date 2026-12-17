"""Pose and goal placement, including exact coordinates."""
import math
import sys

from .panel_state import ENGAGED, OBSERVING
from .qt import QtCore, QtWidgets


class GoalControls:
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
        self.spot_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.spot_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.spot_box = QtWidgets.QComboBox()
        self.spot_box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.spot_box.setMinimumContentsLength(5)
        self.mark_spot = QtWidgets.QPushButton("Mark")
        self.mark_spot.setToolTip("Record the stationary trailer in Robot mode while Observing")
        self.send_spot = QtWidgets.QPushButton("Send goal")
        self.send_spot.setToolTip("Send the selected parking goal to the planner")
        row.addWidget(self.spot_box, 1)
        row.addWidget(self.mark_spot)
        row.addWidget(self.send_spot)
        self.spot_row.hide()
        goal.addWidget(self.spot_row)
        directions, (self.forward_in, self.reverse_in) = self._segmented("Forward in", "Reverse in")
        self.entry_row = self._row("Finish", directions)
        self.reverse_in.setChecked(True)
        for button in (self.forward_in, self.reverse_in):
            button.clicked.connect(lambda: self._show_spots(self.bridge.status.value))
        self.entry_row.hide()
        goal.addWidget(self.entry_row)
        self.spot_info = QtWidgets.QLabel()
        self.spot_info.setObjectName("muted")
        self.spot_info.setWordWrap(True)
        self.spot_info.hide()
        goal.addWidget(self.spot_info)
        self._spot_map = None
        self._displayed_spot = None
        self._capture = QtCore.QProcess(self)
        self._capture.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self._capture.finished.connect(self._capture_finished)
        self.mark_spot.clicked.connect(self._mark_spot)
        self.send_spot.clicked.connect(self._send_spot)
        self.clear_map = QtWidgets.QPushButton("Clear map")
        self.clear_map.setToolTip("Clear the saved goal and past pose/path overlays. Keeps the map and live vehicle; does not cancel driving.")
        self.clear_map.clicked.connect(self.view.clear_map)
        goal.addWidget(self.clear_map)
        self.goal_hint = QtWidgets.QLabel()
        self.goal_hint.setObjectName("muted")
        self.goal_hint.setWordWrap(True)
        goal.addWidget(self.goal_hint)
        self.exact = QtWidgets.QWidget()
        form = QtWidgets.QVBoxLayout(self.exact)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        self.fields = []
        for name, limit, suffix in (("x", 1000.0, " m"), ("y", 1000.0, " m"), ("yaw", 180.0, "°")):
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(-limit, limit)
            box.setDecimals(2)
            box.setSuffix(suffix)
            box.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
            form.addWidget(self._row(name, box))
            self.fields.append(box)
        self.initial_button = QtWidgets.QPushButton("Set pose")
        send_goal = QtWidgets.QPushButton("Send goal")
        actions = QtWidgets.QHBoxLayout()
        actions.addWidget(self.initial_button)
        actions.addWidget(send_goal)
        form.addLayout(actions)
        self.initial_button.clicked.connect(lambda: self._send_exact(False))
        send_goal.clicked.connect(lambda: self._send_exact(True))
        self.exact.hide()
        goal.addWidget(self.exact)

        def toggle(open_):
            self.exact.setVisible(open_)
            self.exact_toggle.setText("Exact ▾" if open_ else "Exact ▸")
        self.exact_toggle.toggled.connect(toggle)

    def _show_spots(self, status):
        active = (self.connected and status is not None and status.trailer and status.map == self.view._lanelet_name
                  and bool(self.view.spots))
        self.spot_row.setVisible(active)
        self._displayed_spot = None
        self.view.spot_preview = None
        if not active:
            self.entry_row.hide()
            self.spot_info.hide()
            self._spot_map = None
            return
        selected = self.spot_box.currentData() if self._spot_map == status.map else None
        self._spot_map = status.map
        spots = self.view.spots
        self._fill(self.spot_box, [None, *spots], ["Spot…", *spots], selected)
        name = self.spot_box.currentData()
        spot = spots.get(name)
        bay = self.view.bays.get(name)
        # Before selection, show the same disabled controls as the first bay.
        example = bay or next(iter(self.view.bays.values()), None)
        if example:
            first, second = example.finish_labels
            self.forward_in.setText(first)
            self.reverse_in.setText(second)
            self.entry_row.setToolTip(
                "Choose which way the rig faces on the map. The planner can finish in either gear."
                if example.heading_only else
                "Choose the final parking direction. The approach may include gear changes.")
        self.entry_row.setVisible(bool(bay and spot) or (not name and bool(self.view.bays)))
        self.mark_spot.setVisible(not spot)
        supported = not bay or status.planner in ("cpp_v5_planner", "v5_planner")
        self.entry_row.setEnabled(bool(bay and spot and supported))
        busy = self._capture.state() != QtCore.QProcess.NotRunning
        self.spot_box.setEnabled(not busy)
        self.mark_spot.setEnabled(bool(name and not spot and not busy and status.mode == "robot"
                                      and status.state == OBSERVING and status.ready))
        self.send_spot.setEnabled(bool(spot and supported and not busy and status.state == ENGAGED))
        if busy:
            text = "Capturing… Keep the rig still."
        elif not supported:
            text = "Choose a V5 trailer planner to use parking bays."
        elif spot:
            forward = self.forward_in.isChecked()
            self._displayed_spot = (name, spot, bay, forward)
            x, y, yaw = bay.goal(spot, forward) if bay else (spot["x"], spot["y"], spot["yaw"])
            if bay:
                self.view.spot_preview = (name, yaw)
            text = f"Final heading {math.degrees(yaw):.2f}°\nTrailer axle ({x:.3f}, {y:.3f}) m"
        elif name:
            text = "Unmarked. Stop in Robot mode while Observing."
        else:
            text = ""
        self.spot_info.setText(text)
        self.spot_info.setVisible(bool(text))

    def _mark_spot(self):
        name = self.spot_box.currentData()
        if name and self._spot_map and self._capture.state() == QtCore.QProcess.NotRunning:
            self._capture.start(sys.executable, ["-m", "agilex_app.parking_spots", self._spot_map, name])

    def _capture_finished(self, code, _status):
        message = bytes(self._capture.readAllStandardOutput()).decode(errors="replace").strip()
        if code:
            QtWidgets.QMessageBox.warning(self, "Parking spot", message or "Capture failed")
        elif self.view._spots_path:
            self.view.refresh_spots()

    def _send_spot(self):
        status = self.bridge.status.value
        if (not self.bridge.connected() or not status.trailer or status.state != ENGAGED
                or status.map != self._spot_map or status.map != self.view._lanelet_name):
            return
        if not self.view.refresh_spots():
            return
        name = self.spot_box.currentData()
        spot = self.view.spots.get(name)
        forward = self.forward_in.isChecked()
        bay = self.view.bays.get(name)
        if spot and (name, spot, bay, forward) == self._displayed_spot:
            if bay and status.planner not in ("cpp_v5_planner", "v5_planner"):
                return
            goal = bay.goal(spot, forward) if bay else (spot["x"], spot["y"], spot["yaw"])
            self.bridge.publish_pose(True, *goal)

    def _send_exact(self, goal):
        x, y, yaw = (box.value() for box in self.fields)
        self.bridge.publish_pose(goal, x, y, math.radians(yaw))

    def _sync_tool(self, tool):
        self.pose_tool.setChecked(tool == "pose")
        self.goal_tool.setChecked(tool == "goal")
