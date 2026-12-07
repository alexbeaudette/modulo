"""Pose and goal placement, including exact coordinates."""
import math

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

    def _send_exact(self, goal):
        x, y, yaw = (box.value() for box in self.fields)
        self.bridge.publish_pose(goal, x, y, math.radians(yaw))

    def _sync_tool(self, tool):
        self.pose_tool.setChecked(tool == "pose")
        self.goal_tool.setChecked(tool == "goal")
