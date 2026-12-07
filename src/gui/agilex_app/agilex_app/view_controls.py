"""View controls for the driving app."""
from .map_view import LAYERS
from .qt import QtCore, QtWidgets
from .widgets import Card, ToggleSwitch


class ViewCard(Card):
    def __init__(self, panel):
        super().__init__(panel, "VIEW")
        view = self.body
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(8)
        fit = QtWidgets.QPushButton("Fit map")
        self.fit_button = fit
        fit.setToolTip("Show the whole map")
        fit.clicked.connect(lambda: self.view.frame_vehicle() if self.view.frame != "map" else self.view.fit_map())
        centre = QtWidgets.QPushButton("Center")
        centre.setToolTip("Follow the vehicle, about 14 m across")
        centre.clicked.connect(self.view.frame_vehicle)
        for button in (fit, centre):
            button.setCursor(QtCore.Qt.PointingHandCursor)
            buttons.addWidget(button, 1)
        view.addLayout(buttons)
        self.follow = ToggleSwitch()
        self.follow.setChecked(self.view.follow)
        self.follow.setToolTip("Keep the view on the vehicle")
        self.follow.clicked.connect(self.view.set_follow)
        view.addWidget(self._row("Follow vehicle", self.follow))
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        self.layer_buttons = {}
        for index, name in enumerate(LAYERS):
            button = QtWidgets.QPushButton(name)
            button.setObjectName("layer")
            button.setCheckable(True)
            button.setChecked(self.view.layers[name])
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(lambda on, name=name: self.view.set_layer(name, on))
            self.layer_buttons[name] = button
            grid.addWidget(button, index // 4, index % 4)
        view.addLayout(grid)
        self.view.followChanged.connect(self._sync_follow)

    def _sync_follow(self, on):
        self.follow.setChecked(on)

    def refresh(self, status):
        connected = self.panel.connected
        robot = connected and status.mode == "robot"
        manual = connected and getattr(status, "operation", "autonomy") in ("manual", "mapping")
        self.layer_buttons["LiDAR"].setVisible(robot or not connected)
        self.fit_button.setText("Fit view" if manual else "Fit map")
