"""Standalone vehicle profile editor, also opened from the driving app."""
from copy import deepcopy
from pathlib import Path
import signal
import sys

from agilex_bringup.vehicle_profiles import (
    KINEMATICS, SENSORS, TRAILER_TEMPLATE, available_profiles, load_profile, new_profile,
    runtime_problem, save_profile, validate, sensor_connection,
)
from . import desktop, theme
from .qt import QtCore, QtWidgets, Signal
from .vehicle_preview import VehiclePreview
from .connection_editor import ConnectionEditor
from .widgets import BrandCard
from .appearance_editor import AppearanceEditor, AppearancePreview

GEOMETRY = {
    "length": "Body length", "width": "Body width", "height": "Body height",
    "wheelbase": "Wheelbase", "track_width": "Wheel track",
    "wheel_radius": "Wheel radius", "wheel_width": "Wheel width", "rear_overhang": "Rear overhang",
}
LIMITS = {
    "forward_speed": ("Forward speed", " m/s"), "reverse_speed": ("Reverse speed", " m/s"),
    "acceleration": ("Acceleration", " m/s²"), "steering_angle_deg": ("Maximum steering angle", " °"),
    "steering_rate_deg_s": ("Maximum steering rate", " °/s"),
    "yaw_rate_deg_s": ("Maximum yaw rate", " °/s"), "steering_delay": ("Steering delay", " s"),
}


class VehicleBuilder(QtWidgets.QMainWindow):
    saved = Signal(str)

    def __init__(self, path="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("modulo · Vehicle Builder")
        self.setWindowIcon(theme.icon())
        self.resize(1360, 930)
        self.path = str(Path(path).expanduser().resolve()) if path else None
        self.dirty, self.loading = False, True
        self.profile = load_profile(self.path) if self.path else new_profile()
        central = QtWidgets.QWidget()
        central.setObjectName("VehicleBuilder")
        central.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(18, 16, 18, 12)
        layout.setSpacing(12)
        heading = QtWidgets.QHBoxLayout()
        titles = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel("Vehicle Builder")
        title.setObjectName("builderTitle")
        subtitle = QtWidgets.QLabel("Geometry, sensors & motion")
        subtitle.setObjectName("muted")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        heading.addLayout(titles)
        heading.addStretch()
        self.save_state = QtWidgets.QLabel("Saved")
        self.save_state.setObjectName("chip")
        self.save_state.setFixedHeight(24)
        self.save_state.setAlignment(QtCore.Qt.AlignCenter)
        self.save_state.setProperty("tone", "good")
        heading.addWidget(self.save_state)
        layout.addLayout(heading)
        toolbar = QtWidgets.QHBoxLayout()
        self.profiles = QtWidgets.QComboBox()
        self.profiles.setMinimumWidth(220)
        self.profiles.setPlaceholderText("New vehicle · unsaved")
        self.profiles.activated.connect(self._open)
        self.profiles.setMaximumWidth(360)
        toolbar.addWidget(self.profiles, 1)
        for label, callback in (("New vehicle", self._new), ("Save as new…", self._save_as), ("Save profile", self._save)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(callback)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            if label == "Save profile":
                button.setObjectName("builderSave")
            heading.addWidget(button)
        self.notice = QtWidgets.QLabel()
        self.notice.setWordWrap(True)
        self.notice.setObjectName("muted")
        toolbar.addWidget(self.notice, 2)
        layout.addLayout(toolbar)
        splitter = QtWidgets.QSplitter()
        splitter.setHandleWidth(12)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setMinimumWidth(370)
        self.tabs.setMaximumWidth(450)
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        splitter.addWidget(self.tabs)
        self.preview = VehiclePreview()
        self.preview_stack = QtWidgets.QStackedWidget()
        self.preview_stack.addWidget(self.preview)
        self.trailer_preview = AppearancePreview()
        self.preview_stack.addWidget(self.trailer_preview)
        preview_panel = QtWidgets.QWidget()
        preview_layout = QtWidgets.QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(8)
        preview_layout.addWidget(self.preview_stack, 1)
        brand_row = QtWidgets.QHBoxLayout()
        brand_row.addStretch()
        self.brand_card = BrandCard()
        brand_row.addWidget(self.brand_card)
        preview_layout.addLayout(brand_row)
        splitter.addWidget(preview_panel)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([390, 920])
        self.preview.dimensionChanged.connect(self._edit_dimension)
        self.preview.sensorSelected.connect(self._pick_sensor)
        self.fields = {}
        identity, form = self._form_page("VEHICLE PROFILE", "An independent configuration for your robot.")
        self.name = QtWidgets.QLineEdit()
        self.name.textChanged.connect(self._changed)
        form.addRow("Profile name", self.name)
        self.kind = QtWidgets.QComboBox()
        for key, label in KINEMATICS.items():
            self.kind.addItem(label, key)
        self.kind.currentIndexChanged.connect(self._changed)
        form.addRow("Robot type", self.kind)
        self.axles = QtWidgets.QSpinBox()
        self.axles.setRange(1, 6)
        self.axles.valueChanged.connect(self._axles_changed)
        form.addRow("Axle count", self.axles)
        self.axle_note = QtWidgets.QLabel()
        self.axle_note.setObjectName("muted")
        self.axle_note.setWordWrap(True)
        form.addRow(self.axle_note)
        self.model = QtWidgets.QComboBox()
        form.addRow("Motion model", self.model)
        self.appearance = QtWidgets.QLabel("Dimensions are measured from the rear-axle origin. Click a dimension in the drawing to edit it in place.")
        self.appearance.setWordWrap(True)
        self.appearance.setObjectName("muted")
        form.addRow(self.appearance)
        self.tabs.addTab(identity, "Vehicle")
        self.field_rows = {}
        for group, entries in (("geometry", GEOMETRY), ("limits", LIMITS)):
            page, form = self._form_page("BODY & WHEELS" if group == "geometry" else "MOTION LIMITS",
                                         "Metres · rear axle at the origin" if group == "geometry" else "Physical limits for the selected motion model")
            for key, entry in entries.items():
                label, suffix = (entry, " m") if group == "geometry" else entry
                spin = self._spin(0, 1000, suffix)
                spin.setToolTip("Distance between wheel centres" if key == "track_width" else label)
                self.fields[group, key] = spin
                spin.valueChanged.connect(self._changed)
                field_label = QtWidgets.QLabel(label)
                self.field_rows[group, key] = (field_label, spin)
                form.addRow(field_label, spin)
            if group == 'limits':
                note = QtWidgets.QLabel("Geometry and limits apply automatically to compatible planners and controllers. Ackermann uses separate forward/reverse speeds and steering limits. Differential uses forward speed, yaw rate and acceleration.")
                note.setWordWrap(True)
                note.setObjectName("muted")
                form.addRow(note)
            if group == 'geometry':
                hitch_title = QtWidgets.QLabel("REAR HITCH")
                hitch_title.setObjectName("cardTitle")
                form.addRow(hitch_title)
                self.hitch_enabled = QtWidgets.QCheckBox("Fitted to vehicle")
                self.hitch_enabled.toggled.connect(self._changed)
                form.addRow(self.hitch_enabled)
                for key, label in (("offset", "Axle to coupling"), ("height", "Coupling height")):
                    spin = self._spin(0, 1000, " m")
                    spin.valueChanged.connect(self._changed)
                    self.fields['hitch', key] = spin
                    form.addRow(label, spin)
            self.tabs.addTab(page, group.title())
        self._sensor_tab()
        self._trailer_tab()
        self.tabs.currentChanged.connect(lambda index: self.preview_stack.setCurrentIndex(
            1 if self.tabs.widget(index) is self.trailer_page else 0))
        self.stack = QtWidgets.QLabel()
        self.stack.setWordWrap(True)
        self.stack.setAlignment(QtCore.Qt.AlignTop)
        page, stack_form = self._form_page("STACK COMPATIBILITY", "Adapters available for this vehicle.")
        stack_form.addRow(self.stack)
        self.tabs.addTab(page, "Stack")
        page, form = self._form_page("VEHICLE CONNECTION", "Choose how this base communicates. CAN is optional.")
        self.hardware = ConnectionEditor()
        self.hardware.changed.connect(self._hardware_changed)
        form.addRow(self.hardware)
        note = QtWidgets.QLabel("ESP32 bases support manual and autonomous driving. Autonomous commands use physical wheel RPM; swap/sign settings map these to the firmware. Encoder signs affect wheel odometry. Body/wheel dimensions are editable in Geometry.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        form.addRow(note)
        self.tabs.addTab(page, "I/O")
        page, form = self._form_page("APPEARANCE", "Body and wheel visuals for this saved profile.")
        self.appearance_editor = AppearanceEditor()
        self.appearance_editor.changed.connect(self._appearance_changed)
        form.addRow(self.appearance_editor)
        self.tabs.addTab(page, "Appearance")
        self._populate()

    def _trailer_tab(self):
        self.trailer_page, form = self._form_page("TRAILER GEOMETRY",
            "Save a trailer with this vehicle, then attach or detach it in the driving app.")
        self.trailer_enabled = QtWidgets.QCheckBox("Configure a trailer")
        self.trailer_enabled.toggled.connect(self._trailer_changed)
        form.addRow(self.trailer_enabled)
        self.trailer_fields = {}
        labels = {"wheelbase": "Coupling to axle", "front_overhang": "Body ahead of coupling",
                  "rear_overhang": "Body behind axle", "width": "Body width", "height": "Deck thickness",
                  "track_width": "Wheel track", "wheel_radius": "Wheel radius", "wheel_width": "Wheel width",
                  "max_hitch_angle_deg": "Maximum hitch angle"}
        for key, label in labels.items():
            spin = self._spin(0, 89.9 if key == "max_hitch_angle_deg" else 1000,
                              " °" if key == "max_hitch_angle_deg" else " m")
            spin.setValue(TRAILER_TEMPLATE[key])
            spin.valueChanged.connect(self._trailer_changed)
            self.trailer_fields[key] = spin
            form.addRow(label, spin)
        note = QtWidgets.QLabel("Supported with two-axle Ackermann vehicles. The hitch is configured in Geometry. "
                               "Trailer goals refer to the trailer axle; the planner, controller and simulator share these dimensions.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        form.addRow(note)
        self.tabs.addTab(self.trailer_page, "Trailer")

    def _trailer_changed(self, *_):
        if self.loading:
            return
        enabled = self.trailer_enabled.isChecked()
        self.profile["trailer"] = {key: spin.value() for key, spin in self.trailer_fields.items()} if enabled else None
        if enabled and not self.hitch_enabled.isChecked():
            self.loading = True
            self.hitch_enabled.setChecked(True)
            self.fields["hitch", "offset"].setValue(max(self.fields["hitch", "offset"].value(),
                                                       self.fields["geometry", "rear_overhang"].value()))
            self.loading = False
        self._changed()

    def _appearance_changed(self, value):
        if not self.loading:
            self.profile["appearance"] = deepcopy(value)
            self.dirty = True
            self._refresh()

    def _hardware_changed(self):
        if not self.loading:
            self.profile['hardware'] = self.hardware.value()
            self.dirty = True
            self._refresh()

    def _axles_changed(self, *_):
        if self.loading:
            return
        count = self.axles.value()
        self.profile['running_gear']['axle_count'] = count
        if count > 1:
            self.loading = True
            radius = self.fields['geometry', 'wheel_radius'].value()
            span = max(self.fields['geometry', 'wheelbase'].value(), (count - 1) * (2 * radius + .04))
            self.fields['geometry', 'wheelbase'].setValue(span)
            rear = self.fields['geometry', 'rear_overhang'].value()
            self.fields['geometry', 'length'].setValue(max(self.fields['geometry', 'length'].value(), rear + span + .15))
            self.loading = False
        self._changed()

    @staticmethod
    def _form_page(title, subtitle):
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("builderScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        content = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(content)
        outer.setContentsMargins(0, 12, 0, 0)
        card = QtWidgets.QFrame()
        card.setObjectName("card")
        inside = QtWidgets.QVBoxLayout(card)
        inside.setContentsMargins(16, 16, 16, 18)
        inside.setSpacing(12)
        heading = QtWidgets.QLabel(title)
        heading.setObjectName("cardTitle")
        description = QtWidgets.QLabel(subtitle)
        description.setObjectName("muted")
        description.setWordWrap(True)
        inside.addWidget(heading)
        inside.addWidget(description)
        form = QtWidgets.QFormLayout()
        form.setVerticalSpacing(12)
        form.setHorizontalSpacing(12)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        inside.addLayout(form)
        outer.addWidget(card)
        outer.addStretch()
        scroll.setWidget(content)
        return scroll, form

    def _edit_dimension(self, key, value):
        # Use the same fields/change path as the inspector so validation and saving agree.
        group, field = ('hitch', key[6:]) if key.startswith('hitch_') else ('geometry', key)
        self.fields[group, field].setValue(value)

    def _pick_sensor(self, index):
        self.tabs.setCurrentIndex(3)
        self.sensor_list.setCurrentRow(index)

    @staticmethod
    def _spin(low, high, suffix=""):
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(3)
        spin.setSingleStep(.01 if suffix == " m" else .1)
        spin.setSuffix(suffix)
        return spin

    def _sensor_tab(self):
        page, sensor_form = self._form_page("SENSOR RIG", "Select a sensor here or directly on the vehicle.")
        holder = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        sensor_form.addRow(holder)
        self.sensor_list = QtWidgets.QListWidget()
        self.sensor_list.setMaximumHeight(140)
        self.sensor_list.setMinimumHeight(90)
        self.sensor_list.currentRowChanged.connect(self._select_sensor)
        layout.addWidget(self.sensor_list)
        row = QtWidgets.QHBoxLayout()
        self.sensor_type = QtWidgets.QComboBox()
        for key, label in SENSORS.items():
            self.sensor_type.addItem(label, key)
        row.addWidget(self.sensor_type)
        for label, callback in (("Add", self._add_sensor), ("Remove", self._remove_sensor)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(callback)
            row.addWidget(button)
        layout.addLayout(row)
        self.sensor_editor = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.sensor_editor)
        self.sensor_name = QtWidgets.QLineEdit()
        self.sensor_name.textEdited.connect(self._sensor_changed)
        form.addRow("Frame name", self.sensor_name)
        self.sensor_connection = ConnectionEditor(role="sensor")
        self.sensor_connection.changed.connect(self._sensor_changed)
        form.addRow(self.sensor_connection)
        self.sensor_fields = {}
        for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
            angle = axis in ("roll", "pitch", "yaw")
            spin = self._spin(-360 if angle else -100, 360 if angle else 100, " °" if angle else " m")
            spin.valueChanged.connect(self._sensor_changed)
            self.sensor_fields[axis] = spin
            form.addRow(axis.title(), spin)
        layout.addWidget(self.sensor_editor)
        hint = QtWidgets.QLabel("Positions are relative to base_link on the floor below the reference axle: x forward, y left, z height above the floor. Rotations use degrees. Connected Airy and WT905 sensors run with supported ESP32 bases. Choose Not connected for placement only.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        layout.addWidget(hint)
        self.tabs.addTab(page, "Sensors")

    def _populate(self):
        self.preview._cancel()
        self.loading = True
        self.name.setText(self.profile['name'])
        self.kind.setCurrentIndex(self.kind.findData(self.profile['kinematics']))
        self.axles.setMinimum(1 if self.profile['kinematics'] == 'differential' else 2)
        self.axles.setValue(self.profile['running_gear']['axle_count'])
        self.hardware.set_value(self.profile['hardware'])
        self.appearance_editor.set_value(self.profile.get('appearance'), self.profile)
        self.hitch_enabled.setChecked(self.profile['hitch']['enabled'])
        self.trailer_enabled.setChecked(self.profile.get('trailer') is not None)
        for key, spin in self.trailer_fields.items():
            spin.setValue((self.profile.get('trailer') or TRAILER_TEMPLATE)[key])
        for (group, key), spin in self.fields.items():
            spin.setValue(self.profile[group][key])
        self.profiles.clear()
        for label, path in available_profiles():
            self.profiles.addItem(label, path)
        self.profiles.setCurrentIndex(self.profiles.findData(self.path) if self.path is not None else -1)
        self.sensor_list.clear()
        for s in self.profile['sensors']:
            self.sensor_list.addItem(f"{s['name']} · {SENSORS[s['type']]}")
        self.sensor_list.setCurrentRow(0)
        self.loading = False
        self.dirty = False
        self._select_sensor(self.sensor_list.currentRow())
        self._refresh()

    def _changed(self, *_):
        if self.loading:
            return
        self.profile['name'] = self.name.text()
        previous = self.profile['kinematics']
        self.profile['kinematics'] = self.kind.currentData()
        if previous != self.profile['kinematics']:
            self.loading = True
            count = 1 if self.profile['kinematics'] == 'differential' else 2
            self.axles.setMinimum(1 if count == 1 else 2)
            self.axles.setValue(count)
            self.hitch_enabled.setChecked(False)
            self.profile['running_gear']['axle_count'] = count
            rear = self.fields['geometry', 'length'].value() / 2 if count == 1 else .15
            self.fields['geometry', 'rear_overhang'].setValue(rear)
            if count > 1:
                available = self.fields['geometry', 'length'].value() - rear
                if self.fields['geometry', 'wheelbase'].value() > available:
                    self.fields['geometry', 'wheelbase'].setValue(max(.01, available * .8))
            self.loading = False
        self.profile['running_gear']['axle_count'] = self.axles.value()
        self.profile['hitch']['enabled'] = self.hitch_enabled.isChecked()
        for (group, key), spin in self.fields.items():
            self.profile[group][key] = spin.value()
        self.dirty = True
        self._refresh()

    def _refresh(self):
        self.appearance_editor.update_profile(self.profile)
        for key in ('offset', 'height'):
            self.fields['hitch', key].setEnabled(self.profile['hitch']['enabled'])
        differential = self.profile['kinematics'] == 'differential'
        trailer_supported = self.profile['kinematics'] == 'ackermann' and self.axles.value() == 2
        self.trailer_enabled.setEnabled(trailer_supported)
        for spin in self.trailer_fields.values():
            spin.setEnabled(trailer_supported and self.trailer_enabled.isChecked())
        self.trailer_preview.set_profile(self.profile, trailer=(self.profile.get('trailer') is not None
                                                              and self.profile['hitch']['enabled']))
        self.axles.setMinimum(1 if differential else 2)
        count = self.profile['running_gear']['axle_count']
        single = count == 1
        self.field_rows['geometry', 'rear_overhang'][0].setText('Axle to rear body' if single else 'Rear overhang')
        self.axle_note.setText(f"{count} axle{'s' if count != 1 else ''} · {count * 2} drive wheels" +
                              (" · independently driven sides" if differential else " · front steering" if self.profile['kinematics'] == 'ackermann' else " · front and rear steering") + ("\nAxles are evenly spaced across the axle span." if count > 1 else ""))
        self.field_rows['geometry', 'wheelbase'][0].setText('Axle span' if count > 2 else 'Wheelbase')
        for widget in self.field_rows['geometry', 'wheelbase']:
            widget.setVisible(not single)
            widget.setEnabled(not single)
        for key in ('steering_angle_deg', 'steering_rate_deg_s', 'steering_delay', 'yaw_rate_deg_s'):
            visible = differential if key == 'yaw_rate_deg_s' else not differential
            for widget in self.field_rows['limits', key]:
                widget.setVisible(visible)
                widget.setEnabled(visible)
        model = {'ackermann': 'Kinematic bicycle', 'differential': 'Differential / skid steer',
                 'four_wheel_steering': 'Coordinated four-wheel steering (placeholder)'}[self.profile['kinematics']]
        self.model.clear()
        self.model.addItem(model)
        from agilex_bringup.vehicle_runtime import resolve_runtime
        simulation = resolve_runtime(self.profile, mode="simulation", trailer=False)
        hardware = resolve_runtime(self.profile, mode="robot", trailer=False,
                                   operation="manual" if differential else "autonomy")
        trailer = resolve_runtime(self.profile, mode="simulation", trailer=True)
        self.stack.setText(f"Motion model: {model}\n\n"
                           f"Simulation: {simulation.problem or ('Supported · geometric/A* + Pure Pursuit' if differential else 'Supported · Hybrid A* + truck MPC/LQR')}\n\n"
                           f"Robot: {hardware.problem or ('Supported · manual driving / wheel-odometry autonomy' if differential else 'Supported · Hunter CAN + truck MPC/LQR')}\n\n"
                           f"Mapping: {hardware.mapping_problem or 'Supported'}\n\n"
                           "Start checks installed packages and device access. Live readiness appears in the app.\n"
                           f"Trailer simulation: {trailer.problem or 'Supported · V5 + trailer MPC/LQR'}\n\n"
                           "Four-wheel steering requires a runtime adapter.")
        try:
            validate(self.profile)
            message = "New independent vehicle profile" if self.path is None else "Profile ready · " + self.profile["name"]
            if self.profile.get('geometry_verified') is False:
                message += " · Estimated geometry; edit body and wheel measurements in Geometry"
            self.notice.setText(message + (" · Unsaved changes" if self.dirty else ""))
        except ValueError as error:
            self.notice.setText(str(error))
        self.save_state.setText("Unsaved changes" if self.dirty or self.path is None else "Saved")
        self.save_state.setProperty("tone", "warn" if self.dirty or self.path is None else "good")
        self.save_state.style().unpolish(self.save_state)
        self.save_state.style().polish(self.save_state)
        self.preview.profile = self.profile
        self.preview.selected_sensor = self.sensor_list.currentRow()
        self.preview.update()
        self.setWindowTitle(f"modulo · {self.profile['name'] or 'New vehicle'}{' *' if self.dirty else ''} — Vehicle Builder")

    def _select_sensor(self, index):
        self.sensor_editor.setEnabled(index >= 0)
        if index < 0:
            self.preview.selected_sensor = -1
            self.preview.update()
            return
        sensor = self.profile['sensors'][index]
        self.loading = True
        self.sensor_name.setText(sensor['name'])
        self.sensor_connection.set_value(sensor.get('connection', sensor_connection(sensor['type'])))
        for axis, spin in self.sensor_fields.items():
            spin.setValue(sensor[axis])
        self.loading = False
        self.preview.selected_sensor = index
        self.preview.update()

    def _sensor_changed(self, *_):
        index = self.sensor_list.currentRow()
        if self.loading or index < 0:
            return
        sensor = self.profile['sensors'][index]
        sensor['name'] = self.sensor_name.text()
        sensor['connection'] = self.sensor_connection.value()
        for axis, spin in self.sensor_fields.items():
            sensor[axis] = spin.value()
        self.sensor_list.item(index).setText(f"{sensor['name']} · {SENSORS[sensor['type']]}")
        self.dirty = True
        self._refresh()

    def _add_sensor(self):
        kind = self.sensor_type.currentData()
        names = {s['name'] for s in self.profile['sensors']}
        index = 1
        while f'{kind}_{index}' in names:
            index += 1
        sensor = dict(connection=sensor_connection(kind), name=f'{kind}_{index}', type=kind, x=0., y=0., z=.5, roll=0., pitch=0., yaw=0.)
        self.profile['sensors'].append(sensor)
        self.sensor_list.addItem(f"{sensor['name']} · {SENSORS[kind]}")
        self.sensor_list.setCurrentRow(len(self.profile['sensors']) - 1)
        self.dirty = True
        self._refresh()

    def _remove_sensor(self):
        index = self.sensor_list.currentRow()
        if index >= 0:
            self.sensor_list.blockSignals(True)
            del self.profile['sensors'][index]
            self.sensor_list.takeItem(index)
            self.sensor_list.blockSignals(False)
            self._select_sensor(self.sensor_list.currentRow())
            self.dirty = True
            self._refresh()

    def _can_leave(self):
        if self.preview.editing:
            self.preview.editor.interpretText()
            self.preview._commit(self.preview.editor.value())
        if not self.dirty:
            return True
        result = QtWidgets.QMessageBox.question(self, "Unsaved vehicle", "Save changes to this vehicle?",
                    QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
                    QtWidgets.QMessageBox.Save)
        return self._save() if result == QtWidgets.QMessageBox.Save else result == QtWidgets.QMessageBox.Discard

    def _new(self):
        if self._can_leave():
            self.path, self.profile = None, new_profile()
            self._populate()

    def _open(self, index):
        target = self.profiles.itemData(index)
        if not self._can_leave():
            self.profiles.setCurrentIndex(self.profiles.findData(self.path))
            return
        try:
            profile = load_profile(target)
        except (ValueError, OSError) as error:
            QtWidgets.QMessageBox.warning(self, "Cannot open vehicle", str(error))
            self.profiles.setCurrentIndex(self.profiles.findData(self.path))
            return
        self.path, self.profile = target, profile
        self._populate()

    def _save_as(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "New vehicle profile", "Profile name", text=self.name.text() + " copy")
        if ok:
            previous = self.path
            self.name.setText(name)
            self.path = None
            if not self._save():
                self.path = previous

    def _save(self):
        if self.preview.editing:
            self.preview.editor.interpretText()
            self.preview._commit(self.preview.editor.value())
        try:
            profile = deepcopy(self.profile)
            profile['visual_model'] = 'generic'
            path = save_profile(profile, self.path or None)
        except (ValueError, OSError) as error:
            QtWidgets.QMessageBox.warning(self, "Cannot save vehicle", str(error))
            return False
        self.path, self.profile = path, profile
        self._populate()
        self.saved.emit(path)
        self.statusBar().showMessage("Vehicle saved. Select it in the main app while the session is stopped.", 8000)
        return True

    def closeEvent(self, event):
        event.accept() if self._can_leave() else event.ignore()


def main():
    try:
        desktop.install()
    except OSError as error:
        print(f"Could not register modulo's desktop launcher: {error}", file=sys.stderr)
    app = QtWidgets.QApplication([desktop.APP_ID])
    app.setApplicationName("modulo")
    app.setApplicationDisplayName("modulo")
    app.setDesktopFileName(desktop.APP_ID)
    theme.apply(app)
    window = VehicleBuilder(sys.argv[1] if len(sys.argv) > 1 else '')
    window.show()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.quit())
    pulse = QtCore.QTimer()
    pulse.timeout.connect(lambda: None)
    pulse.start(200)
    app.exec()


if __name__ == '__main__':
    main()
