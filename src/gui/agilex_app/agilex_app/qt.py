"""Qt binding: PySide6 where it is installed (Ubuntu 24.04 and later), otherwise PyQt5."""
try:
    from PySide6 import QtCore, QtGui, QtWidgets
    Signal = QtCore.Signal
    BINDING = "PySide6"
except ImportError:
    from PyQt5 import QtCore, QtGui, QtWidgets
    Signal = QtCore.pyqtSignal
    BINDING = "PyQt5"


def event_position(event):
    """A mouse event's position in widget coordinates (Qt 6 and Qt 5)."""
    return event.position() if hasattr(event, "position") else event.localPos()


__all__ = ["BINDING", "QtCore", "QtGui", "QtWidgets", "Signal", "event_position"]
