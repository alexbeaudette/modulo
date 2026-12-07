"""Assemble panel widgets and distribute the latest session state."""
import time

from .goal_controls import GoalCard
from .hitch_controls import HitchCard
from .mapping_controls import MappingCard
from .panel_state import IDLE
from .profile_bar import ProfileBar
from .qt import QtCore, QtWidgets
from .session_controls import SessionCard
from .vehicle_status import VehicleCard
from .view_controls import ViewCard


class Panel(QtWidgets.QScrollArea):
    def __init__(self, bridge, view, parent=None):
        super().__init__(parent)
        self.bridge, self.view = bridge, view
        self.state, self.connected = IDLE, False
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
        self.profiles = ProfileBar(self)
        self.session = SessionCard(self)
        self.mapping = MappingCard(self)
        self.vehicle = VehicleCard(self)
        self.goal = GoalCard(self)
        self.view_controls = ViewCard(self)
        self.calibration = HitchCard(self)
        for widget in (self.profiles, self.session, self.mapping, self.vehicle,
                       self.goal, self.view_controls, self.calibration):
            layout.addWidget(widget)
        self.hardware_note = QtWidgets.QLabel("Software stop only: the robot's e-stop stays independent.")
        self.hardware_note.setObjectName("note")
        self.hardware_note.hide()
        layout.addWidget(self.hardware_note)
        layout.addStretch()

    def _new_name(self, title, label, default=""):
        name, accepted = QtWidgets.QInputDialog.getText(
            self, title, label + "\nLetters, digits, underscores and hyphens.", text=default)
        return name.strip() if accepted else None

    def refresh(self):
        bridge = self.bridge
        if bridge.reply is not None:
            self.reply, bridge.reply = bridge.reply, None
            self.reply_until = time.monotonic() + 6.0
        self.connected = bridge.connected()
        status = bridge.status.value
        self.state = status.state if self.connected else IDLE
        recording = self.connected and status.recording
        if recording and not self.was_recording:
            self.recording_since = time.monotonic()
        self.was_recording = recording
        self.session.refresh(status)
        self.profiles.refresh(status)
        self.mapping.refresh(status)
        self.calibration.refresh(status)
        trailer = status.trailer if self.connected else bridge.hitch.fresh(0.5)
        self.vehicle.refresh(status, trailer)
        self.goal.refresh(status)
        self.view_controls.refresh(status)
        self.hardware_note.setVisible(self.connected and status.mode == "robot")
        self.view.trailer = trailer
        self.view.manual = self.connected and getattr(status, "operation", "autonomy") in ("manual", "mapping")
        self.view.show_goal = bridge.goal_sent
        self.view.show_vehicle = not self.connected or self.state != IDLE
