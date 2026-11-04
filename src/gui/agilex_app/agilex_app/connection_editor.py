"""Connection and driver metadata, shared by vehicle and sensor editors."""
from agilex_bringup.vehicle_profiles import CONNECTIONS, connection_defaults
from agilex_bringup.vehicle_runtime import DRIVERS, adapter_id, driver_settings
from .qt import QtWidgets, Signal


class ConnectionEditor(QtWidgets.QWidget):
    changed = Signal()

    def __init__(self, role="base"):
        super().__init__()
        self.loading = False
        form = QtWidgets.QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setVerticalSpacing(10)
        self.adapter = QtWidgets.QComboBox()
        self.adapter.addItem("Not configured", "none")
        for key, driver in DRIVERS.items():
            if driver.role == role:
                self.adapter.addItem(driver.label, key)
        form.addRow("Driver", self.adapter)
        self.transport = QtWidgets.QComboBox()
        for key, label in CONNECTIONS.items():
            self.transport.addItem(label, key)
        form.addRow('Connection', self.transport)
        self.endpoint = QtWidgets.QLineEdit()
        self.endpoint_label = QtWidgets.QLabel('Endpoint')
        form.addRow(self.endpoint_label, self.endpoint)
        self.port = QtWidgets.QSpinBox()
        self.port.setRange(0, 65535)
        self.baud_rate = QtWidgets.QSpinBox()
        self.baud_rate.setRange(1, 10000000)
        self.rows = {}
        for name, widget in (('Port', self.port), ('Baud rate', self.baud_rate)):
            label = QtWidgets.QLabel(name)
            form.addRow(label, widget)
            self.rows[name] = (label, widget)
        self.driver_package = QtWidgets.QLineEdit()
        self.driver_executable = QtWidgets.QLineEdit()
        self.driver_package.setPlaceholderText('e.g. my_robot_driver')
        self.driver_executable.setPlaceholderText('e.g. base_node')
        form.addRow('Driver package', self.driver_package)
        form.addRow('Executable', self.driver_executable)
        self.parameter_form = QtWidgets.QFormLayout()
        form.addRow(self.parameter_form)
        self.parameter_fields = {}
        self._original = {}
        self.adapter.currentIndexChanged.connect(self._adapter_changed)
        self.transport.currentIndexChanged.connect(self._change)
        for widget in (self.endpoint, self.driver_package, self.driver_executable):
            widget.textEdited.connect(self._change)
        for widget in (self.port, self.baud_rate):
            widget.valueChanged.connect(self._change)
        self.set_value(connection_defaults())

    def set_value(self, value):
        self.loading = True
        self._original = dict(value)
        name = adapter_id(value)
        self.adapter.setCurrentIndex(max(0, self.adapter.findData(name)))
        self.transport.setCurrentIndex(self.transport.findData(value['transport']))
        for key in ('endpoint', 'driver_package', 'driver_executable'):
            getattr(self, key).setText(value[key])
        self.port.setValue(value['port'])
        self.baud_rate.setValue(value['baud_rate'])
        self._parameters(name, driver_settings(value))
        self.loading = False
        self._visibility()

    def value(self):
        value = dict(self._original, transport=self.transport.currentData(), endpoint=self.endpoint.text().strip(),
                    port=self.port.value(), baud_rate=self.baud_rate.value(),
                    driver_package=self.driver_package.text().strip(), driver_executable=self.driver_executable.text().strip())
        name = self.adapter.currentData()
        if name != "none":
            value.update(adapter=name, parameters={key: field.isChecked() if isinstance(field, QtWidgets.QCheckBox)
                                                   else field.value() for key, field in self.parameter_fields.items()})
        else:
            value.pop("adapter", None)
            value.pop("parameters", None)
        return value

    def _parameters(self, name, values):
        while self.parameter_form.rowCount():
            self.parameter_form.removeRow(0)
        self.parameter_fields = {}
        driver = DRIVERS.get(name)
        if driver is None:
            return
        for key, setting in driver.settings.items():
            if type(setting.default) is bool:
                field = QtWidgets.QCheckBox()
                field.setChecked(values.get(key, setting.default))
                field.toggled.connect(self._change)
            else:
                field = QtWidgets.QSpinBox() if type(setting.default) is int else QtWidgets.QDoubleSpinBox()
                if isinstance(field, QtWidgets.QDoubleSpinBox):
                    field.setDecimals(3)
                    field.setSingleStep(.01)
                field.setRange(setting.minimum, setting.maximum)
                field.setValue(values.get(key, setting.default))
                field.valueChanged.connect(self._change)
            self.parameter_fields[key] = field
            self.parameter_form.addRow(setting.label, field)

    def _adapter_changed(self, *_):
        if self.loading:
            return
        self.loading = True
        name = self.adapter.currentData()
        driver = DRIVERS.get(name)
        if driver is not None:
            previous_transport = self.transport.currentData()
            self.transport.setCurrentIndex(self.transport.findData(driver.transport))
            self.driver_package.setText(driver.package)
            self.driver_executable.setText(driver.executable)
            if previous_transport != driver.transport or not self.endpoint.text():
                self.endpoint.setText({"esp32_serial": "/dev/ttyACM0", "hunter_can": "can0",
                                       "airy": "192.168.1.200", "wt905": "/dev/ttyUSB0"}.get(name, ""))
            if driver.transport == "udp":
                self.port.setValue(6699)
        else:
            self.driver_package.clear()
            self.driver_executable.clear()
            self.transport.setCurrentIndex(self.transport.findData("none"))
            self.endpoint.clear()
        self._parameters(name, {})
        self.loading = False
        self._change()

    def _visibility(self):
        kind = self.transport.currentData()
        registered = self.adapter.currentData() != "none"
        self.driver_package.setReadOnly(registered)
        self.driver_executable.setReadOnly(registered)
        self.transport.setEnabled(not registered)
        labels = {'can': ('CAN interface', 'can0'), 'serial': ('Device path', '/dev/ttyUSB0 or /dev/video0'),
                  'usb': ('Device path', '/dev/video0'),
                  'udp': ('Host / address', '192.168.1.200'), 'tcp': ('Host / address', '192.168.1.200'),
                  'ros': ('Topic', '/cmd_vel')}
        label, placeholder = labels.get(kind, ('Endpoint', ''))
        self.endpoint_label.setText(label)
        self.endpoint.setPlaceholderText(placeholder)
        for widget in (self.endpoint, self.endpoint_label):
            widget.setVisible(kind != 'none')
        for key, widgets in self.rows.items():
            for widget in widgets:
                widget.setVisible(kind in ('udp', 'tcp') if key == 'Port' else kind == 'serial')

    def _change(self, *_):
        if not self.loading:
            self._visibility()
            self.changed.emit()
