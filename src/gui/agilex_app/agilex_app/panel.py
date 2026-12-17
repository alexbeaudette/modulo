"""Assemble panel controls and distribute the latest session state."""
import os
from pathlib import Path
import shutil
import subprocess
import time

from .goal_controls import GoalControls
from .hitch_controls import HitchControls
from .mapping_controls import MappingControls
from .panel_state import IDLE, STARTING, OBSERVING, ENGAGED, STOPPING, CHECKING, RECORDING, MAPPING
from .pedestrian_controls import PedestrianControls
from .qt import QtCore, QtGui, QtWidgets
from .session_controls import SessionControls
from .vehicle_status import VehicleStatus
from .view_controls import ViewControls
from .widgets import PanelWidgets


class Panel(SessionControls, MappingControls, HitchControls, GoalControls, ViewControls,
            VehicleStatus, PedestrianControls, PanelWidgets, QtWidgets.QScrollArea):
    def __init__(self, bridge, view, parent=None):
        super().__init__(parent)
        self.bridge, self.view = bridge, view
        self.state, self.connected = 0, False
        self.shown = None              # setup fields shown last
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
        self._header(layout)
        self._session(layout)
        self._sensors(layout)
        self._vehicle(layout)
        self._goal(layout)
        self._presence(layout)
        self._view(layout)
        self._hitch_calibration(layout)
        note = QtWidgets.QLabel("Software stop only: the robot's e-stop stays independent.")
        note.setObjectName("note")
        note.setWordWrap(True)
        self.hardware_note = note
        note.hide()
        layout.addWidget(note)
        layout.addStretch()
        view.followChanged.connect(self._sync_follow)
        view.toolChanged.connect(self._sync_tool)

    def eventFilter(self, watched, event):
        # QScrollArea already watches its content. Hiding the horizontal bar
        # alone still lets a trackpad pan if a card outgrows the viewport.
        if event.type() == QtCore.QEvent.LayoutRequest and watched is self.widget():
            required = watched.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
            self.setMaximumWidth(max(380, required))
            self.setMinimumWidth(max(330, required))
        return super().eventFilter(watched, event)

    def _header(self, layout):
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(6)
        title = QtWidgets.QLabel("modulo")
        title.setObjectName("title")
        self.record = QtWidgets.QPushButton("●  Rec")
        self.record.setObjectName("record")
        self.record.setCheckable(True)
        self.record.setToolTip("Record this run to rosbags/ (everything except raw LiDAR)")
        self.record.clicked.connect(self._record_run)
        self.logs = QtWidgets.QPushButton("Logs")
        self.logs.setObjectName("small")
        self.logs.setToolTip("Open this session's log folder")
        self.logs.clicked.connect(self._open_logs)
        self.terminals = QtWidgets.QPushButton("Terminals")
        self.terminals.setObjectName("small")
        self.has_terminator = shutil.which("terminator") is not None
        self.terminals.setToolTip("Follow each part's output live in Terminator panes; closing them stops nothing"
                                  if self.has_terminator else "Install Terminator: sudo apt install terminator")
        self.terminals.clicked.connect(self._open_terminals)
        for widget in (title, None, self.record, self.logs, self.terminals):
            header.addStretch() if widget is None else header.addWidget(widget)
        layout.addLayout(header)

    def _new_name(self, title, label, default=""):
        name, accepted = QtWidgets.QInputDialog.getText(
            self, title, label + "\nLetters, digits, underscores and hyphens.", text=default)
        return name.strip() if accepted else None

    def _record_run(self):
        if self.was_recording:
            self.bridge.send("STOP_RECORDING")
            return
        name = self._new_name("Record run", "Rosbag name (blank uses a timestamp):")
        self.record.setChecked(False)  # status confirms whether recording starts
        if name is not None:
            self.bridge.send("RECORD", bag=name)

    def closeEvent(self, event):
        if self._alignment_process is not None:
            self._alignment_process.kill()
            self._alignment_process.waitForFinished(1000)
        self.presence_client.close()
        self.view.presence = self.presence_client.status()
        super().closeEvent(event)

    def _open_logs(self):
        status = self.bridge.status.value
        if status is not None and status.log_dir:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(status.log_dir))

    def _open_terminals(self):
        status = self.bridge.status.value
        if status is None or not status.log_dir:
            return
        later = ("planning", "control") if self.state == OBSERVING else ()  # they start with Engage
        script = Path(os.environ.get("AGILEX_STACK_ROOT", ".")) / "scripts/watch_logs.sh"
        subprocess.Popen([str(script), status.log_dir, *later], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)

    def refresh(self):
        bridge = self.bridge
        self._show_presence()
        if bridge.reply is not None:
            self.reply, bridge.reply = bridge.reply, None
            self.reply_until = time.monotonic() + 6.0
        self.connected = bridge.connected()
        status = bridge.status.value
        self.state = status.state if self.connected else 0
        self._show_session(status)
        self._show_spots(status)
        self._show_sensors(status)
        self._show_hitch_calibration(status)
        trailer = status.trailer if self.connected else bridge.hitch.fresh(0.5)
        self._show_vehicle(status, trailer)
        self.view.trailer = trailer
        self.view.show_goal = bridge.goal_sent
        self.view.show_vehicle = not self.connected or self.state != 0
