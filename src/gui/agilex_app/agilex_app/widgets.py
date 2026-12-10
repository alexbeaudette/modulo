"""Shared panel widgets and layout helpers, independent of ROS."""
import time

from . import theme
from .qt import QtCore, QtGui, QtWidgets


def set_tone(widget, tone):
    if widget.property("tone") != tone:
        widget.setProperty("tone", tone)
        widget.style().unpolish(widget)
        widget.style().polish(widget)



def select_json_file(parent, title, initial_path):
    # Keep the picker owned by the app window. Desktop/native picker plugins
    # can fail to appear or open behind the app on the robot's Linux desktop.
    path, _ = QtWidgets.QFileDialog.getOpenFileName(
        parent.window(), title, str(initial_path), "JSON (*.json)", "",
        QtWidgets.QFileDialog.DontUseNativeDialog)
    return path



def set_chip(label, text, tone):
    if label.text() != text:
        label.setText(text)
    set_tone(label, tone)



def bag_label(name):
    """mapping_20261017_184211 -> Oct 17  18:42:11; other recordings keep their folder name."""
    try:
        return time.strftime("%b %d  %H:%M:%S", time.strptime(name, "mapping_%Y%m%d_%H%M%S"))
    except ValueError:
        return name



def set_elided(label, text, lines):
    """Fixed-height text: at most `lines` lines, the last elided; the full text in the tooltip."""
    metrics, width = label.fontMetrics(), max(label.width(), 50)
    words, rows = " ".join(text.split()), []
    while words and len(rows) < lines - 1:
        fit = len(words)
        while fit > 0 and metrics.horizontalAdvance(words[:fit]) > width:
            space = words.rfind(" ", 0, fit)
            fit = space if space > 0 else fit - 1
        rows.append(words[:fit])
        words = words[fit:].strip()
    if words:
        rows.append(metrics.elidedText(words, QtCore.Qt.ElideRight, width))
    shown = "\n".join(rows)
    if label.text() != shown:
        label.setText(shown)
    label.setToolTip("" if shown == " ".join(text.split()) else text)



class ToggleSwitch(QtWidgets.QAbstractButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)

    def sizeHint(self):
        return QtCore.QSize(40, 22)

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        track = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        radius = track.height() / 2.0
        fill = theme.color(theme.ACCENT if self.isChecked() else theme.INPUT)
        if not self.isEnabled():
            fill = fill.darker(170 if self.isChecked() else 110)
        painter.setPen(QtGui.QPen(fill if self.isChecked() else theme.color(theme.BORDER), 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(track, radius, radius)
        knob = track.height() - 6
        x = track.right() - 3 - knob if self.isChecked() else track.left() + 3
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(theme.color(theme.ON_ACCENT) if self.isEnabled() else theme.color(theme.MUTED))
        painter.drawEllipse(QtCore.QRectF(x, track.top() + 3, knob, knob))
        painter.end()



class Gauge(QtWidgets.QWidget):
    """Centred bar to the value, a target tick, amber/red past the warning and danger magnitudes."""

    def __init__(self, unit, limit, warn, danger, parent=None):
        super().__init__(parent)
        self.unit, self.limit, self.warn, self.danger = unit, limit, warn, danger
        self.value = self.target = None
        self.setMinimumHeight(30)

    def set(self, value, target):
        value = None if value is None else round(value, 1)
        target = None if target is None else round(target, 1)
        if (value, target) != (self.value, self.target):
            self.value, self.target = value, target
            self.update()

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        label_width = 62
        bar = QtCore.QRectF(0, self.height() / 2.0 - 4, self.width() - label_width - 8, 8)
        centre = bar.center().x()

        def x_of(v):
            return centre + max(-1.0, min(1.0, v / self.limit)) * bar.width() / 2.0
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(theme.color(theme.INPUT))
        painter.drawRoundedRect(bar, 4, 4)
        for start, end, colour in ((self.warn, self.danger, theme.WARN), (self.danger, self.limit, theme.BAD)):
            painter.setBrush(theme.color(colour, 45))
            for sign in (-1, 1):
                a, b = x_of(sign * start), x_of(sign * end)
                painter.drawRect(QtCore.QRectF(min(a, b), bar.top(), abs(b - a), bar.height()))
        if self.value is not None:
            magnitude = abs(self.value)
            colour = theme.BAD if magnitude >= self.danger else theme.WARN if magnitude >= self.warn else theme.GOOD
            x = x_of(self.value)
            painter.setBrush(theme.color(colour))
            painter.drawRoundedRect(QtCore.QRectF(min(centre, x), bar.top(), max(abs(x - centre), 2.0), bar.height()), 3, 3)
        painter.setBrush(theme.color(theme.MUTED))
        painter.drawRect(QtCore.QRectF(centre - 0.5, bar.top() - 3, 1, bar.height() + 6))
        if self.target is not None:
            painter.setBrush(theme.color(theme.ON_ACCENT))
            painter.drawRoundedRect(QtCore.QRectF(x_of(self.target) - 1.5, bar.top() - 4, 3, bar.height() + 8), 1.5, 1.5)
        painter.setPen(theme.color(theme.TEXT if self.value is not None else theme.MUTED))
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        text = "—" if self.value is None else f"{self.value:+.1f}{self.unit}"
        painter.drawText(QtCore.QRectF(self.width() - label_width, 0, label_width, self.height()),
                         QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, text)
        painter.end()



class PanelWidgets:
    """Common card, row, chip and mode-selector layouts."""

    @staticmethod
    def _card(parent, title, extra=None):
        """A card with its title, and `extra` at the right of the title."""
        frame = QtWidgets.QFrame()
        frame.setObjectName("card")
        body = QtWidgets.QVBoxLayout(frame)
        body.setContentsMargins(12, 9, 12, 10)
        body.setSpacing(7)
        heading = QtWidgets.QLabel(title)
        heading.setObjectName("cardTitle")
        if extra is None:
            body.addWidget(heading)
        else:
            row = QtWidgets.QHBoxLayout()
            row.addWidget(heading)
            row.addStretch()
            row.addWidget(extra)
            body.addLayout(row)
        parent.addWidget(frame)
        return body

    @staticmethod
    def _row(label, field):
        widget = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        name = QtWidgets.QLabel(label)
        name.setObjectName("muted")
        name.setMinimumWidth(70)
        row.addWidget(name)
        if isinstance(field, ToggleSwitch):
            row.addStretch()
            row.addWidget(field)
        else:
            row.addWidget(field, 1)
        return widget

    @staticmethod
    def _chip():
        chip = QtWidgets.QLabel()
        chip.setObjectName("chip")
        return chip

    @staticmethod
    def _segmented(*labels):
        frame = QtWidgets.QFrame()
        frame.setObjectName("segmented")
        row = QtWidgets.QHBoxLayout(frame)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(3)
        buttons = []
        for label in labels:
            button = QtWidgets.QPushButton(label)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            row.addWidget(button)
            buttons.append(button)
        return frame, buttons
