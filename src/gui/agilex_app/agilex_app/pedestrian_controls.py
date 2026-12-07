"""Lab presence, map alignment and pedestrian protection controls."""
import hashlib
import json
import os
from pathlib import Path
import time

from . import theme
from .human_presence import PresenceClient
from .panel_state import IDLE, ENGAGED
from .pedestrian_alignment import load_alignment, store_map_alignment, verify_map_alignment
from .pedestrian_configuration import bind_configuration
from .qt import QtCore, QtGui, QtWidgets
from .widgets import ToggleSwitch, select_json_file, set_elided, set_tone


class PedestrianControls:
    def _presence(self, layout):
        card = self._card(layout, "LAB PEDESTRIANS")
        self.presence_card = card.parentWidget()
        self.presence_card.setVisible(getattr(self.bridge.status.value, "mode", None) != "simulation")
        self.presence_client = PresenceClient()
        self._presence_endpoint = ""
        self._presence_error = ""
        self._presence_alignment_map = None
        self._presence_alignment_path = ""
        self._presence_alignment_error = ""
        self._presence_settings = QtCore.QSettings("agilex_stack", "app")
        self.lab_address = QtWidgets.QLineEdit()
        self.lab_address.setPlaceholderText("http://LAB_IP:8765")
        self.lab_address.setText(str(self._presence_settings.value("lab_presence_url", "")))
        self.lab_address.setToolTip("Address of the node 3 status server on the lab computer")
        card.addWidget(self.lab_address)
        self.presence_connect = QtWidgets.QPushButton("Connect")
        self.presence_connect.clicked.connect(self._connect_presence)
        self.lab_address.textChanged.connect(self._update_presence_button)
        card.addWidget(self.presence_connect)
        self.presence_status = self._chip()
        self.presence_status.setText("Data unavailable")
        card.addWidget(self.presence_status)
        self.presence_detail = QtWidgets.QLabel("Not connected")
        self.presence_detail.setObjectName("muted")
        self.presence_detail.setWordWrap(True)
        card.addWidget(self.presence_detail)
        self.presence_positions = QtWidgets.QLabel()
        self.presence_positions.setObjectName("muted")
        self.presence_positions.setWordWrap(True)
        card.addWidget(self.presence_positions)
        self.presence_alignment = QtWidgets.QLabel("Map alignment required")
        self.presence_alignment.setObjectName("muted")
        self.presence_alignment.setWordWrap(True)
        card.addWidget(self.presence_alignment)
        self.load_presence_alignment = QtWidgets.QPushButton("Load map alignment…")
        self.load_presence_alignment.clicked.connect(self._load_presence_alignment)
        card.addWidget(self.load_presence_alignment)
        self.verify_presence_alignment = QtWidgets.QPushButton("Verify alignment…")
        self.verify_presence_alignment.setEnabled(False)
        self.verify_presence_alignment.clicked.connect(self._verify_presence_alignment)
        card.addWidget(self.verify_presence_alignment)
        self._alignment_process = None
        self.generate_presence_alignment = QtWidgets.QPushButton("Generate map alignment")
        self.generate_presence_alignment.setToolTip(
            "Match the bundled node 3 cloud to the selected map. Use a new capture if the sensor has moved.")
        self.generate_presence_alignment.clicked.connect(self._generate_presence_alignment)
        card.addWidget(self.generate_presence_alignment)
        self.alignment_generation_status = QtWidgets.QLabel()
        self.alignment_generation_status.setWordWrap(True)
        card.addWidget(self.alignment_generation_status)
        self.alignment_diagnostics = QtWidgets.QPushButton("Open alignment results")
        self.alignment_diagnostics.hide()
        self.alignment_diagnostics.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(self._alignment_output))))
        card.addWidget(self.alignment_diagnostics)
        self.load_generated_alignment = QtWidgets.QPushButton("Load generated alignment")
        self.load_generated_alignment.hide()
        self.load_generated_alignment.clicked.connect(lambda: self._apply_presence_alignment(
            self._alignment_output / "node3_alignment_candidate.json"))
        card.addWidget(self.load_generated_alignment)
        self.pedestrian_enable = ToggleSwitch()
        self.pedestrian_enable.setAccessibleName("Pedestrian protection")
        self.pedestrian_enable.clicked.connect(self._toggle_pedestrian_protection)
        card.addWidget(self._row("Pedestrian protection", self.pedestrian_enable))
        self.pedestrian_configure = QtWidgets.QPushButton("Configure protection…")
        self.pedestrian_configure.clicked.connect(self._configure_pedestrian_protection)
        card.addWidget(self.pedestrian_configure)
        self.pedestrian_configuration = QtWidgets.QLabel()
        self.pedestrian_configuration.setWordWrap(True)
        self.pedestrian_configuration.setObjectName("muted")
        card.addWidget(self.pedestrian_configuration)
        note = QtWidgets.QLabel("Pedestrian protection OFF · display only")
        note.setObjectName("chip")
        set_tone(note, "warn")
        note.setWordWrap(True)
        self.pedestrian_motion_layout.addWidget(note)
        self.pedestrian_runtime = note
        self.pedestrian_runtime_detail = QtWidgets.QLabel()
        self.pedestrian_runtime_detail.setObjectName("muted")
        self.pedestrian_runtime_detail.setWordWrap(True)
        self.pedestrian_motion_layout.addWidget(self.pedestrian_runtime_detail)
        self.pedestrian_release = QtWidgets.QPushButton("Confirm route clear / release hold")
        self.pedestrian_release.setEnabled(False)
        self.pedestrian_release.setToolTip(
            "Check the entire continuing route and surroundings before confirming. "
            "The supervisor checks fresh detections and measured rest before accepting. "
            "Without a route, this clears historical detections while keeping the hold; resend the goal to retry.")
        self.pedestrian_release.clicked.connect(lambda: self._pedestrian_action(False))
        self.pedestrian_motion_layout.addWidget(self.pedestrian_release)
        self.pedestrian_reset = QtWidgets.QPushButton("Reset pedestrian source")
        self.pedestrian_reset.setEnabled(False)
        self.pedestrian_reset.setToolTip(
            "Acknowledge a restarted or reordered source. This does not release the vehicle hold.")
        self.pedestrian_reset.clicked.connect(lambda: self._pedestrian_action(True))
        card.addWidget(self.pedestrian_reset)

    def _protection_bindings(self):
        status = self.bridge.status.value
        if not self.bridge.connected() or status.state != IDLE:
            raise ValueError("Stop the session before configuring pedestrian protection")
        if status.planner not in ('truck_hybrid_astar', 'v5_planner', 'cpp_v5_planner'):
            raise ValueError('Select Truck Hybrid A*, V5 or C++ V5 for pedestrian protection')
        self._restore_presence_alignment()
        if self.view._lanelet_name != status.map:
            raise ValueError("Wait for the selected map to load")
        alignment = self._presence_alignment_path
        if not alignment:
            raise ValueError("Load map alignment first")
        root = Path(os.environ.get("AGILEX_STACK_ROOT", ".")).resolve()
        maps = Path(os.environ.get("AGILEX_MAPS") or root / "maps")
        return dict(map_id=status.map, map_file=maps / status.map / "lanelet2_map.osm",
                    alignment_path=alignment, source_url=self.lab_address.text().strip(), mode=status.mode,
                    directory=root / "config/pedestrian/app")

    def _bind_pedestrian_profile(self, settings):
        path = bind_configuration(settings, **self._protection_bindings())
        self._presence_settings.setValue("pedestrian_profile", path)
        self.bridge.send("SET_PEDESTRIAN_CONFIG", pedestrian_config=path)

    def _toggle_pedestrian_protection(self, on):
        # Reflect the requested state only after the session manager accepts it.
        if not on:
            self.bridge.send("SET_PEDESTRIAN_CONFIG", pedestrian_config="")
        else:
            status = self.bridge.status.value
            profile = (getattr(status, "pedestrian_config", "") or
                       self._presence_settings.value("pedestrian_profile", ""))
            if not profile:
                self._configure_pedestrian_protection()
            else:
                try:
                    self._bind_pedestrian_profile(json.loads(Path(profile).read_text()))
                except (OSError, ValueError, TypeError, KeyError) as error:
                    QtWidgets.QMessageBox.warning(self, "Cannot enable pedestrian protection", str(error))
        self._show_pedestrian_runtime()

    def _configure_pedestrian_protection(self):
        try:
            bindings = self._protection_bindings()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "Cannot configure pedestrian protection", str(error))
            return
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Pedestrian protection · truck and trailer")
        dialog.resize(700, 650)
        layout = QtWidgets.QVBoxLayout(dialog)
        summary = QtWidgets.QLabel(f"Map: {bindings['map_id']}\nAlignment: {bindings['alignment_path']}\n"
                                  f"Sensor: {bindings['source_url']}\n"
                                  f"Session: {'Robot' if bindings['mode'] == 'robot' else 'Simulation'}\n"
                                  "person_radius_m sets the final circle radius in metres. Robot draft values are provisional "
                                  "assumptions, not measurements; simulation examples are for Simulation. "
                                  "Use Lab pedestrians → Verify alignment… after the physical position check.")
        summary.setWordWrap(True)
        layout.addWidget(summary)
        error_label = QtWidgets.QLabel()
        error_label.setWordWrap(True)
        error_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        error_label.setStyleSheet(f"color: {theme.BAD};")
        layout.addWidget(error_label)
        editor = QtWidgets.QPlainTextEdit()
        layout.addWidget(editor)

        def show_profile(path):
            data = json.loads(Path(path).read_text())
            editable = {k: data[k] for k in ("deployment", "policy", "cloud")}
            if "assumptions" in data:
                editable["assumptions"] = data["assumptions"]
            editor.setPlainText(json.dumps(editable, indent=2))

        status = self.bridge.status.value
        profile = getattr(status, "pedestrian_config", "") or self._presence_settings.value("pedestrian_profile", "")
        if not profile:
            from ament_index_python.packages import get_package_share_directory
            filename = "pedestrian.robot-draft.json" if bindings['mode'] == 'robot' else "pedestrian.example.json"
            profile = Path(get_package_share_directory("agilex_bringup")) / "config" / filename
        try:
            show_profile(profile)
        except (OSError, ValueError, KeyError, TypeError) as error:
            editor.setPlainText(str(error))
        load = QtWidgets.QPushButton("Load experiment settings…")
        load.setAutoDefault(False)

        def load_profile():
            path = select_json_file(dialog, "Load pedestrian settings", profile)
            if path:
                try:
                    show_profile(path)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    QtWidgets.QMessageBox.warning(dialog, "Cannot load settings", str(error))

        load.clicked.connect(load_profile)
        layout.addWidget(load)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        save_button = buttons.button(QtWidgets.QDialogButtonBox.Save)
        save_button.setText("Save and enable protection")
        save_button.setDefault(True)
        buttons.rejected.connect(dialog.reject)

        def save():
            try:
                self._bind_pedestrian_profile(json.loads(editor.toPlainText()))
                dialog.accept()
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                message = str(error)
                if message == "Load settings for deployment robot_experiment":
                    message = ("The session is in Robot mode, but these settings are the simulation example. "
                               "Load robot experiment settings with measured braking, reaction time and uncertainty bounds.")
                elif "physical_validation=verified" in message:
                    message = ("The saved map alignment is still an unverified candidate. Check the mapped person "
                               "positions against actual positions in the lab, then use Lab pedestrians → "
                               "Verify alignment… and confirm the check. Reopen Configure protection… afterward.")
                error_label.setText("Protection was not enabled: " + message)
                QtWidgets.QMessageBox.warning(dialog, "Pedestrian protection was not enabled", message)

        buttons.accepted.connect(save)
        layout.addWidget(buttons)
        dialog.exec()

    def _pedestrian_action(self, reset_source):
        action = getattr(self.bridge, "pedestrian_action", None)
        if action is not None:
            action(reset_source=reset_source)
        self._show_pedestrian_runtime()

    def _show_pedestrian_runtime(self):
        latest = getattr(self.bridge, "pedestrian_decision", None)
        data = latest.value if latest is not None and latest.fresh(.3) else None
        current = getattr(self.bridge, "status", None)
        session = current.value if current is not None and self.bridge.connected() else None
        configured = bool(session and getattr(session, "pedestrian_config", ""))
        self.pedestrian_motion.setVisible(configured)
        self.pedestrian_enable.setChecked(configured)
        editable = bool(session and session.state == IDLE)
        self.pedestrian_enable.setEnabled(editable)
        self.pedestrian_configure.setEnabled(editable)
        tip = "Stop the session to change protection. Optional; supports every controller with Truck Hybrid A*, V5 or C++ V5."
        self.pedestrian_enable.setToolTip(tip)
        self.pedestrian_configure.setToolTip(tip)
        config_detail = "Protection OFF · detections are display only. Driving remains available."
        if configured:
            config_detail = f"Configuration: {session.pedestrian_config}"
            try:
                settings = json.loads(Path(session.pedestrian_config).read_text())
                config_detail = (f"Map: {settings['map_id']} · {settings['deployment']}\n"
                                 f"Sensor: {settings['source_url']}\nAlignment: {settings['alignment_path']}\n"
                                 f"Person circle radius: {settings['policy'].get('person_radius_m', .3):.2f} m")
                assumptions = settings.get('assumptions')
                if isinstance(assumptions, dict) and assumptions.get('status') == 'draft_unvalidated':
                    config_detail += "\nDraft assumptions · physical bounds unvalidated"
            except (OSError, ValueError, KeyError, TypeError):
                config_detail += " · unavailable; configure again"
        self.pedestrian_configuration.setText(config_detail)
        mismatch = bool(data and session and (
            (data.get("map_id") and data["map_id"] != session.map)
            or ("trailer" in data and data["trailer"] != session.trailer)))
        enabled = bool(data and data["enabled"] and not mismatch and configured
                       and session.state == ENGAGED)
        waiting_for_route = bool(enabled and data["reason"] == "waiting_for_route")
        self.pedestrian_release.setText("Confirm clear before retrying goal" if waiting_for_route else
                                        "Confirm route clear / release hold")
        self.pedestrian_release.setEnabled(bool(enabled and data["stop_requested"]
                                               and data["operator_release_required"]))
        self.pedestrian_release.setVisible(bool(enabled and data["operator_release_required"]))
        self.pedestrian_reset.setEnabled(bool(data and configured and not mismatch
            and session.state == ENGAGED and not data['source_fresh']))
        if enabled:
            label = f"Pedestrian control: {data['state']} · limit {data['speed_limit_mps']:.2f} m/s"
            detail = (f"Source {'fresh' if data['source_fresh'] else 'unavailable'} · {data['reason']}"
                      + (f" · {data['source_reason']}" if data.get("source_reason") else "")
                      + (f" · replan {data['replan_state']}" if data.get("replan_state") else ""))
            if data["operator_release_required"]:
                detail += (" · Check the route, confirm clear, then resend the goal." if waiting_for_route else
                           " · Check the route and confirm clear to resume.")
            elif data["state"] == "CLEARING":
                detail += " · Resuming automatically after the route stays clear."
            tone = "warn" if data["stop_requested"] or not data["source_fresh"] else "good"
        else:
            label = "Protection requested · waiting for Engage" if configured else "Pedestrian protection OFF · display only"
            detail = "Detections alone do not enable protection."
            tone = "warn"
            if configured and session.state == ENGAGED:
                label = "Pedestrian hold · session inhibited" if data and not mismatch else "Pedestrian protection fault"
                detail = ("Supervisor configuration does not match this session" if mismatch else
                          f"{data['reason']} · {data.get('source_reason', '')}" if data else "Pedestrian supervisor unavailable")
                tone = "bad"
        self.pedestrian_runtime.setText(label)
        set_tone(self.pedestrian_runtime, tone)
        reply = getattr(self.bridge, "pedestrian_reply", None)
        if reply:
            detail += " · " + reply[1]
        self.pedestrian_runtime_detail.setText(detail)

    def _generate_presence_alignment(self):
        if self._alignment_process is not None:
            return
        map_name = self.view._lanelet_name
        if not map_name:
            self.alignment_generation_status.setText("Select a map first.")
            return
        status = self.bridge.status.value
        if self.bridge.connected() and status.map != map_name:
            self.alignment_generation_status.setText("Wait for the selected map to finish loading.")
            return
        root = Path(os.environ.get("AGILEX_STACK_ROOT", ".")).resolve()
        self._alignment_map = map_name
        self._alignment_output = root / "config/pedestrian_alignments" / f"app_{time.time_ns()}"
        self._alignment_log = ""
        process = QtCore.QProcess(self)
        self._alignment_process = process
        process.setWorkingDirectory(str(root))
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self._alignment_progress)
        process.finished.connect(self._alignment_finished)
        process.errorOccurred.connect(self._alignment_process_error)
        self.generate_presence_alignment.setEnabled(False)
        self.generate_presence_alignment.setText("Generating alignment…")
        self.alignment_generation_status.setText(f"Matching node 3 to {map_name}. This may take a few minutes.")
        self.alignment_diagnostics.hide()
        self.load_generated_alignment.hide()
        process.start("bash", [str(root / "scripts/align_pedestrians.sh"), "--map", map_name,
                               "--output", str(self._alignment_output)])

    def _alignment_progress(self):
        process = self._alignment_process
        if process is None:
            return
        self._alignment_log = (self._alignment_log + bytes(process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"))[-16000:]
        self.alignment_generation_status.setToolTip(self._alignment_log)
        lines = self._alignment_log.strip().splitlines()
        if lines:
            self.alignment_generation_status.setText(lines[-1])

    def _alignment_process_error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self._alignment_log = self._alignment_process.errorString()
            self._alignment_finished(-1, QtCore.QProcess.CrashExit)

    def _alignment_finished(self, exit_code, exit_status):
        self._alignment_progress()
        process, self._alignment_process = self._alignment_process, None
        if process is None:
            return
        process.deleteLater()
        self.generate_presence_alignment.setEnabled(True)
        self.generate_presence_alignment.setText("Generate map alignment")
        self.alignment_diagnostics.setVisible(self._alignment_output.is_dir())
        self.alignment_generation_status.setToolTip(self._alignment_log)
        if exit_code != 0 or exit_status != QtCore.QProcess.NormalExit:
            lines = self._alignment_log.strip().splitlines()
            reason = lines[-1] if lines else "Alignment process stopped unexpectedly."
            self.alignment_generation_status.setText(f"Could not generate alignment: {reason}")
            return
        path = self._alignment_output / "node3_alignment_candidate.json"
        try:
            alignment = load_alignment(path)
            if alignment.map_name != self._alignment_map:
                raise ValueError("Generated alignment belongs to a different map")
        except (OSError, ValueError, TypeError) as error:
            self.alignment_generation_status.setText(f"Generated alignment could not be read: {error}")
            return
        self.load_generated_alignment.show()
        if self.view._lanelet_name != self._alignment_map:
            self.alignment_generation_status.setText(
                f"Alignment generated for {self._alignment_map}. Select that map and load the result.")
            return
        self.alignment_generation_status.setText(
            "Alignment generated. Open results to check the overlay, then load the generated alignment and check person positions in the lab.")

    def _load_presence_alignment(self):
        map_name = self.view._lanelet_name
        initial = (self._presence_alignment_path or (str(self._map_alignment_path(map_name)) if map_name else
                   str(Path(os.environ.get("AGILEX_STACK_ROOT", ".")) / "maps")))
        path = select_json_file(self, "Load pedestrian map alignment", initial)
        if not path:
            return
        self._apply_presence_alignment(path)

    def _verify_presence_alignment(self):
        try:
            self._restore_presence_alignment()
            map_name = self.view._lanelet_name
            alignment = self.view.pedestrian_alignment
            status = self.bridge.status.value
            if self.bridge.connected() and status.state != IDLE:
                raise ValueError("Stop the session before verifying the alignment")
            if self.bridge.connected() and status.map != map_name:
                raise ValueError("Wait for the selected map to finish loading")
            if not alignment or alignment.map_name != map_name or not self._presence_alignment_path:
                raise ValueError("Load an alignment for the selected map first")
            destination = self._map_alignment_path(map_name)
            map_file = destination.parent / "lanelet2_map.osm"
            if not map_file.is_file():
                raise ValueError("The selected map must be available locally to save verification")
            answer = QtWidgets.QMessageBox.question(
                self, "Verify physical alignment",
                f"Map: {map_name}\n\nHave you checked that the displayed person positions match actual "
                "positions in the lab?\n\nYes records your physical check for this map. "
                "It does not measure position error or enable pedestrian protection.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
            if answer != QtWidgets.QMessageBox.Yes:
                return
            verify_map_alignment(self._presence_alignment_path, destination, map_name, map_file)
            self._apply_presence_alignment(destination)
        except (OSError, ValueError, TypeError) as error:
            QtWidgets.QMessageBox.warning(self, "Cannot verify alignment", str(error))

    def _apply_presence_alignment(self, path):
        try:
            alignment = load_alignment(path)
            if alignment.map_name != self.view._lanelet_name:
                raise ValueError(f"This alignment is for {alignment.map_name}. "
                                 f"The selected map is {self.view._lanelet_name or 'not available'}. "
                                 "Use an alignment calculated for the selected map.")
        except (OSError, ValueError, TypeError) as error:
            QtWidgets.QMessageBox.warning(self, "Cannot load alignment", str(error))
            return False
        self.view.pedestrian_alignment = alignment
        self._presence_alignment_map = alignment.map_name
        self._presence_alignment_error = ""
        self._remember_presence_alignment(path, alignment.map_name)
        self._show_presence()
        return True

    def _map_alignment_path(self, map_name):
        root = Path(os.environ.get("AGILEX_MAPS") or Path(os.environ.get("AGILEX_STACK_ROOT", ".")) / "maps")
        return root / map_name / "pedestrian_alignment.json"

    def _remember_presence_alignment(self, path, map_name):
        destination = self._map_alignment_path(map_name)
        # A display-only client may not have the map locally. Retain the
        # external file in that case; real local maps carry their own copy.
        if destination.parent.is_dir():
            try:
                path = store_map_alignment(path, destination, map_name)
            except OSError as error:
                self._presence_alignment_error = f"Alignment loaded; could not save with map: {error}"
        self._presence_alignment_path = str(Path(path).resolve())
        self._presence_settings.setValue(self._presence_alignment_key(map_name), self._presence_alignment_path)

    @staticmethod
    def _presence_alignment_key(map_name):
        # Map names can contain slashes or be absolute; keep QSettings keys stable.
        return "lab_alignment_files/" + hashlib.sha256(map_name.encode()).hexdigest()

    def _restore_presence_alignment(self):
        map_name = self.view._lanelet_name
        if map_name == self._presence_alignment_map:
            return
        self._presence_alignment_map = map_name
        self._presence_alignment_error = ""
        self._presence_alignment_path = ""
        self.view.pedestrian_alignment = None
        if not map_name:
            return
        map_alignment = self._map_alignment_path(map_name)
        path = (str(map_alignment) if map_alignment.is_file() else
                self._presence_settings.value(self._presence_alignment_key(map_name), ""))
        if not path:
            return
        try:
            alignment = load_alignment(path)
            if alignment.map_name != map_name:
                raise ValueError("Saved file belongs to a different map")
            self.view.pedestrian_alignment = alignment
            self._remember_presence_alignment(path, map_name)
        except (OSError, ValueError, TypeError) as error:
            self._presence_alignment_error = f"Saved alignment unavailable: {error}. Load map alignment again."

    def _connect_presence(self):
        self._presence_error = ""
        address = self.lab_address.text().strip()
        if self.presence_client.connected and address == self._presence_endpoint:
            self.presence_client.close()
        else:
            try:
                endpoint = self.presence_client.connect(address)
                self._presence_endpoint = endpoint
                self.lab_address.setText(endpoint)
                self._presence_settings.setValue("lab_presence_url", endpoint)
            except ValueError as error:
                self._presence_error = str(error)
        self._update_presence_button()
        self._show_presence()

    def _update_presence_button(self):
        label = "Connect"
        if self.presence_client.connected:
            label = "Disconnect" if self.lab_address.text().strip() == self._presence_endpoint else "Reconnect"
        self.presence_connect.setText(label)

    def _show_presence(self):
        self.presence_card.setVisible(getattr(self.bridge.status.value, "mode", None) != "simulation")
        self._show_pedestrian_runtime()
        self._restore_presence_alignment()
        status = self.presence_client.status()
        self.view.presence = status
        label, tone, detail = status.display()
        self.presence_status.setText(label)
        set_tone(self.presence_status, tone)
        set_elided(self.presence_detail, self._presence_error or detail, 2)
        points = status.positions()
        if points:
            text = "; ".join(f"({x:.2f}, {y:.2f})" for x, y in points)
            self.presence_positions.setText(f"{status.frame_id} · metres: {text}")
        else:
            self.presence_positions.setText("")
        alignment = self.view.pedestrian_alignment
        if alignment is None:
            text = self._presence_alignment_error or "Map alignment required for the selected map"
        elif alignment.map_name != self.view._lanelet_name:
            text = f"Alignment is for map {alignment.map_name}; select that map or load another alignment"
        elif status.frame_id and alignment.source_frame != status.frame_id:
            text = f"Alignment needs frame {alignment.source_frame}; received {status.frame_id}"
        elif points is None and status.human_present is not None and label != "Data unavailable":
            text = "Update the lab helper to send person positions"
        else:
            if alignment.method == "global_raster_search_then_robust_planar_icp":
                if alignment.physical_validation == "verified":
                    text = f"Map alignment verified · cloud inlier RMS {alignment.rmse_m:.3f} m"
                else:
                    text = f"Candidate loaded · cloud inlier RMS {alignment.rmse_m:.3f} m"
                    text += " · check positions in the lab"
            else:
                label = "Map alignment verified" if alignment.physical_validation == "verified" else "Map alignment loaded"
                text = f"{label} · fit RMS {alignment.rmse_m:.3f} m"
            if self._presence_alignment_path:
                text += (" · saved with map" if Path(self._presence_alignment_path) ==
                         self._map_alignment_path(alignment.map_name).resolve() else " · saved in app settings")
        self.presence_alignment.setText(text)
        self.presence_alignment.setToolTip(self._presence_alignment_error or self._presence_alignment_path)
        session = self.bridge.status.value if self.bridge.connected() else None
        can_verify = bool(alignment and alignment.map_name == self.view._lanelet_name
                          and alignment.physical_validation != "verified")
        self.verify_presence_alignment.setEnabled(can_verify and (session is None or session.state == IDLE))
        self.verify_presence_alignment.setToolTip(
            "Stop the session before verifying the alignment" if session is not None and session.state != IDLE else
            "Already verified for this map" if alignment and alignment.physical_validation == "verified" else
            "Confirm your lab position check and save verification with the selected map")
        self.view.update()
