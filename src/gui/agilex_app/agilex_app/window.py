"""modulo window: profile controls beside the live map."""
import signal
import sys

import rclpy

from . import desktop, theme
from .map_view import MapView
from .panel import Panel
from .panel_state import RECORDING
from .qt import BINDING, QtCore, QtWidgets
from .ros import RosBridge


class Window(QtWidgets.QMainWindow):
    def __init__(self, bridge):
        super().__init__()
        self.bridge = bridge
        self.setWindowTitle("modulo")
        self.setWindowIcon(theme.icon())
        self.resize(1500, 960)
        self.view = MapView(bridge)
        self.panel = Panel(bridge, self.view)
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(self.panel)
        splitter.addWidget(self.view)
        splitter.setStretchFactor(1, 1)
        splitter.setHandleWidth(1)
        self.setCentralWidget(splitter)
        self._previous_state = 0
        self._panel_timer = QtCore.QTimer(self)
        self._panel_timer.timeout.connect(self._refresh_panel)
        self._panel_timer.start(100)
        self._map_timer = QtCore.QTimer(self)
        self._map_timer.timeout.connect(self._refresh_map)
        self._map_timer.start(33)
        self.view.poseChosen.connect(lambda tool, x, y, yaw: bridge.publish_pose(tool == "goal", x, y, yaw))

    def _refresh_panel(self):
        self.panel.refresh()
        status = self.bridge.status.value
        manual = self.panel.connected and getattr(status, "operation", "autonomy") == "manual"
        # A sensor recording has no map or localization yet: show the scan around the vehicle.
        self.view.set_frame("base_link" if self.view.hitch_calibration or
                            (self.panel.connected and (self.panel.state == RECORDING or manual and self.panel.state != 0)) else "map")
        mapping = self.panel.connected and getattr(status, "operation", "") == "mapping"
        if mapping and self.panel.state in (1, 2) and self._previous_state == 0:
            self.view._ways = []
            self.view._display_mask = None
            self.view._recording_start = None
            self.view._lanelet_name = None
            self.view._map_image = self.view._map_rect = None
            self.bridge.map_cloud = None
            self.bridge.map_version += 1
        # Frame the vehicle whenever a session starts, using the current session pose.
        if self.panel.connected and self.panel.state == 2 and self._previous_state <= 1:
            self.view.frame_vehicle()
        elif self.panel.connected and self.panel.state == 0 and self._previous_state != 0:
            self.view.fit_map()  # session over: back to the whole map
        self._previous_state = self.panel.state

    def _refresh_map(self):
        status = self.bridge.status.value
        mapping = status is not None and getattr(status, "operation", "") == "mapping"
        self.view.refresh(status.map if status is not None and self.bridge.connected() and self.view.frame == "map" and not mapping else None)


def main():
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl+C closes the window instead
    print(f"modulo: {BINDING} {QtCore.qVersion()}", flush=True)
    try:
        desktop.install()
    except OSError as error:
        print(f"Could not register modulo's desktop launcher: {error}", file=sys.stderr)
    # Use a stable executable name for X11 WM_CLASS; Wayland uses desktopFileName.
    app = QtWidgets.QApplication([desktop.APP_ID])
    app.setApplicationName("modulo")
    app.setApplicationDisplayName("modulo")
    app.setDesktopFileName(desktop.APP_ID)
    theme.apply(app)
    bridge = RosBridge()
    bridge.start()
    window = Window(bridge)
    window.show()
    # Let Python see SIGINT/SIGTERM (the session manager stops this process with SIGINT).
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.quit())
    pulse = QtCore.QTimer()
    pulse.timeout.connect(lambda: None)
    pulse.start(200)
    try:
        app.exec()
    finally:
        bridge.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
