"""Vehicle controls for the driving app."""
import math

from .panel_state import CONTROL_MODES, ENGAGED, MOVING_SPEED
from .qt import QtCore, QtWidgets
from .widgets import Card, ToggleSwitch, Gauge, set_chip


class VehicleCard(Card):
    def __init__(self, panel):
        super().__init__(panel, "VEHICLE")
        vehicle = self.body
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

    def refresh(self, status, trailer):
        bridge = self.bridge
        manual = self.panel.connected and getattr(status, "operation", "autonomy") in ("manual", "mapping")
        differential = self.panel.connected and status.controller == "differential_controller"
        for widget in (self.speed, self.speed_unit, self.direction):
            widget.setVisible(not manual)
        self.steering_row.setVisible(not manual and not differential)
        self.wheel_feedback_row.setVisible(manual or differential and status.mode == "robot")
        self.base_diagnostic_row.setVisible(manual or differential and status.mode == "robot")
        self.planner_row.setVisible(not manual)
        self.controller_row.setVisible(differential and not manual)
        collision_planner = self.panel.connected and status.planner == "v5_planner"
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
        self.mode.setVisible(mode is not None and (not self.panel.connected or status.mode == "robot"))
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
        if self.panel.connected and self.panel.state == 3:
            planner = bridge.planner_status.get(status.planner, "") or "Waiting for a goal"
        elif self.panel.connected:
            bridge.planner_status.clear()  # a planner's latched status belongs to its own run
            getattr(bridge, "controller_status", {}).clear()
        if self.planner_status.text() != planner:
            self.planner_status.setText(planner)
        if differential:
            control = getattr(bridge, "controller_status", {}).get(status.controller, "Not running")
            if self.panel.state == ENGAGED and status.mode == "robot":
                if not bridge.control_mode.fresh(.3):
                    control = "Motion paused: waiting for fresh command selector feedback."
                elif bridge.control_mode.value == 6:
                    control = "Motion paused: command selector is waiting for the base/gamepad."
                elif bridge.control_mode.value != 1:
                    control = "Motion paused: release both bumpers, then hold ROS enable (right bumper by default) to drive."
            if self.controller_status.text() != control:
                self.controller_status.setText(control)
