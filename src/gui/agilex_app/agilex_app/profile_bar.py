"""Profile selection and run access controls for the driving app."""
from pathlib import Path
import os
import shutil
import subprocess
import time

from .panel_state import ENGAGED, IDLE, OBSERVING, RECORDING
from .qt import QtCore, QtGui, QtWidgets
from .widgets import PanelWidget, set_tone
from agilex_bringup.vehicle_profiles import (
    CONNECTIONS, KINEMATICS, available_profiles, load_profile,
)
from agilex_bringup.vehicle_runtime import resolve_runtime


class ProfileBar(PanelWidget):
    def __init__(self, panel):
        super().__init__(panel)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(6)
        title = QtWidgets.QComboBox()
        title.setObjectName("vehicleTitle")
        self.vehicle_selector = title
        title.setMinimumContentsLength(7)
        title.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        title.setToolTip("Select a vehicle profile or open Vehicle Builder")
        self._vehicle_path = ""
        self._builders = []
        self._profile_refresh_at = 0.
        self._refresh_profiles()
        title.activated.connect(self._select_profile)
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
        layout.addWidget(title)
        for widget in (self.record, self.logs, None, self.terminals):
            header.addStretch() if widget is None else header.addWidget(widget)
        layout.addLayout(header)
        self.profile_hint = QtWidgets.QLabel()
        self.profile_hint.setWordWrap(True)
        self.profile_hint.setObjectName("muted")
        layout.addWidget(self.profile_hint)
        self.restart_hint = QtWidgets.QLabel()
        self.restart_hint.setObjectName("profileRestartHint")
        self.restart_hint.setTextFormat(QtCore.Qt.PlainText)
        self.restart_hint.setWordWrap(True)
        self.restart_hint.setToolTip("The current session continues using the profile loaded at Start.")
        set_tone(self.restart_hint, "warn")
        self.restart_hint.hide()
        layout.addWidget(self.restart_hint)

    def _refresh_profiles(self):
        self.vehicle_selector.blockSignals(True)
        self.vehicle_selector.clear()
        self.vehicle_selector.addItem("Select a vehicle…", "")
        for label, path in available_profiles():
            self.vehicle_selector.addItem(label, path)
        if self.vehicle_selector.findData(self._vehicle_path) < 0:
            self.vehicle_selector.addItem(Path(self._vehicle_path).stem, self._vehicle_path)
        self.vehicle_selector.insertSeparator(self.vehicle_selector.count())
        self.vehicle_selector.addItem("Vehicle Builder…", "__builder__")
        self.vehicle_selector.setCurrentIndex(self.vehicle_selector.findData(self._vehicle_path))
        self.vehicle_selector.blockSignals(False)

    def _select_profile(self, index):
        path = self.vehicle_selector.itemData(index)
        if path == "__builder__":
            self.vehicle_selector.setCurrentIndex(self.vehicle_selector.findData(self._vehicle_path))
            from .vehicle_builder import VehicleBuilder
            try:
                builder = VehicleBuilder(self._vehicle_path, self.window())
            except (ValueError, OSError) as error:
                QtWidgets.QMessageBox.warning(self, "Cannot open vehicle", str(error))
                return
            builder.saved.connect(lambda *_: self._refresh_profiles())
            builder.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            self._builders.append(builder)
            builder.destroyed.connect(lambda *_: self._builders.remove(builder))
            builder.show()
            return
        if not self.panel.connected or self.panel.state != IDLE:
            self.vehicle_selector.setCurrentIndex(self.vehicle_selector.findData(self._vehicle_path))
            self.bridge.reply = (False, "Stop the session before selecting a vehicle profile.")
            return
        try:
            profile = load_profile(path) if path else None
        except (ValueError, OSError) as error:
            self.bridge.reply = (False, str(error))
            self._refresh_profiles()
            return
        # The manager's status confirms selection; do not assume CONFIGURE succeeded.
        fields = self.panel.session._setup_fields()
        fields["vehicle_profile"] = path
        if path:
            fields.update(trailer=False, operation="", steer_delay_s=profile['limits']['steering_delay'],
                          max_speed_mps=profile['limits']['forward_speed'])
        else:
            fields["max_speed_mps"] = 0.
        self.bridge.send("CONFIGURE", **fields)

    def _record_run(self):
        if self.panel.was_recording:
            self.bridge.send("STOP_RECORDING")
            return
        name = self.panel._new_name("Record run", "Rosbag name (blank uses a timestamp):")
        self.record.setChecked(False)  # status confirms whether recording starts
        if name is not None:
            self.bridge.send("RECORD", bag=name)

    def _open_logs(self):
        status = self.bridge.status.value
        if status is not None and status.log_dir:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(status.log_dir))

    def _open_terminals(self):
        status = self.bridge.status.value
        if status is None or not status.log_dir:
            return
        later = ("planning", "control") if self.panel.state == OBSERVING else ()  # they start with Engage
        script = Path(os.environ.get("AGILEX_STACK_ROOT", ".")) / "scripts/watch_logs.sh"
        subprocess.Popen([str(script), status.log_dir, *later], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)

    def refresh(self, status):
        connected, state = self.panel.connected, self.panel.state
        recording = connected and status.recording
        changed = connected and getattr(status, "profile_changed", False)
        self.restart_hint.setVisible(changed)
        self.restart_hint.setText(getattr(status, "profile_change_message", "") if changed else "")
        profile_path = getattr(status, "vehicle_profile", "") if self.panel.connected else self._vehicle_path
        if profile_path != self._vehicle_path or (time.monotonic() >= self._profile_refresh_at and
                                                not self.vehicle_selector.view().isVisible()):
            self._vehicle_path = profile_path
            self._refresh_profiles()
            if profile_path:
                try:
                    snapshot = Path(getattr(status, "log_dir", "")) / "vehicle_profile.json"
                    active = connected and state in (OBSERVING, ENGAGED, RECORDING)
                    profile = load_profile(snapshot if active and snapshot.is_file() else profile_path)
                    kind = profile['kinematics']
                    runtime = resolve_runtime(profile, mode="robot" if self.panel.session.robot.isChecked() else "simulation",
                                              operation=getattr(status, "operation", "autonomy") if self.panel.connected else
                                              ("manual" if kind == "differential" and self.panel.session.robot.isChecked() else "autonomy"),
                                              trailer=self.panel.session.trailer.isChecked())
                    mode = "Simulation" if self.panel.session.simulation.isChecked() else CONNECTIONS[profile["hardware"]["transport"]]
                    detail = runtime.problem or ("Trailer attached" if self.panel.session.trailer.isChecked() else "")
                    self.profile_hint.setText(" · ".join(part for part in (KINEMATICS[kind], mode, detail) if part))
                except (ValueError, OSError) as error:
                    self.profile_hint.setText(str(error))
            else:
                self.profile_hint.setText("")
            self.profile_hint.setVisible(bool(profile_path))
            self._profile_refresh_at = time.monotonic() + 2.
        self.record.setEnabled(connected and (state in (2, 3) or recording))
        self.record.setChecked(recording)
        seconds = int(time.monotonic() - self.panel.recording_since)
        text = f"■  {seconds // 60:02d}:{seconds % 60:02d}" if recording else "●  Rec"
        if self.record.text() != text:
            self.record.setText(text)
        self.logs.setEnabled(connected and bool(status.log_dir))
        self.terminals.setEnabled(self.has_terminator and connected and bool(status.log_dir))
