"""Vehicle telemetry and planner collision-stop controls."""
import math

from .panel_state import MOVING_SPEED, CONTROL_MODES
from .qt import QtCore, QtWidgets
from .widgets import Gauge, ToggleSwitch, set_chip, set_elided


class VehicleStatus:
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
        self.hitch.setToolTip("V5 can replan above 68.75° up to the trailer's 80° physical limit.")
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
        self.collision_rows = {}
        for source, label in (("map", "Map stop"), ("lidar", "LiDAR stop")):
            switch = ToggleSwitch()
            switch.setChecked(self.bridge.collision_stop[source])
            switch.setToolTip(tips[source])
            switch.clicked.connect(lambda on, source=source: self.bridge.set_collision_stop(source, on))
            self.collision_switches[source] = switch
            self.collision_rows[source] = self._row(label, switch)
            vehicle.addWidget(self.collision_rows[source])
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
            self.collision_rows[source].setVisible(not unsupported and
                (source == "map" or not self.connected or getattr(status, "mode", "robot") == "robot"))
        self.collision_notice.setText("Map and LiDAR collision stops are not implemented for this planner."
                                      if unsupported else "")
        self.collision_notice.setVisible(unsupported)
        latest = getattr(self.bridge, "collision_override", None)
        fresh = (self.connected and status.planner == "cpp_v5_planner"
                 and latest is not None and latest.fresh(.5))
        data = latest.value if fresh else {}
        active = data.get("active", False)
        self.ignore_obstacle.setEnabled(fresh and data.get("available", False) and not active)
        self.ignore_obstacle.setVisible(self.connected and status.planner == "cpp_v5_planner")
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
        self.mode.setVisible(mode is not None and (not self.connected or status.mode == "robot"))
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
