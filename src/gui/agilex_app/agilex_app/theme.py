"""Dark theme shared with the RViz panel (src/gui/agilex_rviz/src/theme.cpp)."""
from .qt import QtGui, QtWidgets

WINDOW = "#16181d"
SURFACE = "#1f232b"
INPUT = "#282d37"
BORDER = "#323844"
TEXT = "#e6e9ef"
MUTED = "#8b93a3"
ACCENT = "#4c9aff"
GOOD = "#3ecf8e"
WARN = "#f5a524"
BAD = "#f04f5f"
TRAILER = "#f28c28"
PREDICTION = "#ec5cd6"
REFERENCE = "#1abf33"


def color(name, alpha=255):
    result = QtGui.QColor(name)
    result.setAlpha(alpha)
    return result


def apply(app):
    """Fusion with a dark palette for the whole window."""
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    for role, value in (("Window", WINDOW), ("WindowText", TEXT), ("Base", INPUT), ("AlternateBase", SURFACE),
                        ("ToolTipBase", SURFACE), ("ToolTipText", TEXT), ("Text", TEXT), ("Button", SURFACE),
                        ("ButtonText", TEXT), ("BrightText", BAD), ("Highlight", ACCENT),
                        ("HighlightedText", "#ffffff"), ("Link", ACCENT), ("PlaceholderText", MUTED)):
        palette.setColor(getattr(QtGui.QPalette, role), QtGui.QColor(value))
    for role in ("WindowText", "Text", "ButtonText"):
        palette.setColor(QtGui.QPalette.Disabled, getattr(QtGui.QPalette, role), QtGui.QColor(MUTED).darker(130))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)


STYLESHEET = """
QMainWindow, QSplitter { background: #16181d; }
QToolTip { background: #1f232b; color: #e6e9ef; border: 1px solid #323844; padding: 4px; }
#AgilexPanel { background: #16181d; }
#panelScroll QScrollBar:vertical { background: #16181d; width: 8px; margin: 0; }
#panelScroll QScrollBar::handle:vertical { background: #323844; border-radius: 4px; min-height: 32px; }
#panelScroll QScrollBar::handle:vertical:hover { background: #4a5262; }
#panelScroll QScrollBar::add-line:vertical, #panelScroll QScrollBar::sub-line:vertical { height: 0; }
#panelScroll QScrollBar::add-page:vertical, #panelScroll QScrollBar::sub-page:vertical { background: none; }
#AgilexPanel QLabel { color: #e6e9ef; background: transparent; }
#AgilexPanel QLabel#muted { color: #8b93a3; }
#AgilexPanel QLabel#title { font-size: 13pt; font-weight: 700; }
#AgilexPanel QLabel#cardTitle { color: #8b93a3; font-size: 7.5pt; font-weight: 700; }
#AgilexPanel QLabel#speed { font-size: 19pt; font-weight: 700; }
#AgilexPanel QLabel#unit { color: #8b93a3; font-size: 10pt; }
#AgilexPanel QLabel#message { color: #c9ced8; }
#AgilexPanel QLabel#message[tone="bad"] { color: #f04f5f; }
#AgilexPanel QLabel#profileRestartHint { color: #f5a524; background: rgba(245, 165, 36, 0.10);
  border: 1px solid rgba(245, 165, 36, 0.30); border-radius: 6px; padding: 7px 9px; }
#AgilexPanel QLabel#note { color: #6f7787; font-size: 7.5pt; }
#AgilexPanel QFrame#card { background: #1f232b; border: 1px solid #2b303a; border-radius: 10px; }

#AgilexPanel QComboBox, #AgilexPanel QLineEdit, #AgilexPanel QDoubleSpinBox {
  background: #282d37; color: #e6e9ef; border: 1px solid #353b47; border-radius: 6px;
  padding: 3px 8px; min-height: 20px; selection-background-color: #4c9aff; }
#AgilexPanel QComboBox:hover, #AgilexPanel QLineEdit:hover, #AgilexPanel QDoubleSpinBox:hover {
  border-color: #4a5262; }
#AgilexPanel QComboBox:disabled, #AgilexPanel QLineEdit:disabled, #AgilexPanel QDoubleSpinBox:disabled {
  color: #5d6573; background: #222630; border-color: #2b303a; }
#AgilexPanel QComboBox::drop-down { border: none; width: 20px; }
#AgilexPanel QComboBox#vehicleTitle { font-size: 13pt; font-weight: 700; }
#AgilexPanel QComboBox QAbstractItemView { background: #282d37; color: #e6e9ef; border: 1px solid #353b47;
  selection-background-color: #4c9aff; outline: none; }

#AgilexPanel QPushButton, #AgilexPanel QToolButton {
  background: #2a303b; color: #e6e9ef; border: 1px solid #353b47; border-radius: 8px; padding: 6px 12px; }
#AgilexPanel QPushButton:hover, #AgilexPanel QToolButton:hover { background: #323946; }
#AgilexPanel QPushButton:pressed { background: #272c36; }
#AgilexPanel QPushButton:disabled { color: #5d6573; background: #222630; border-color: #2b303a; }
#AgilexPanel QToolButton:checked, #AgilexPanel QPushButton#tool:checked {
  background: rgba(76, 154, 255, 0.18); border-color: rgba(76, 154, 255, 0.55); }

#AgilexPanel QPushButton#primary { font-size: 11pt; font-weight: 700; min-height: 38px; border: none; color: #0f1115; }
#AgilexPanel QPushButton#primary[tone="start"] { background: #4c9aff; }
#AgilexPanel QPushButton#primary[tone="start"]:hover { background: #64a8ff; }
#AgilexPanel QPushButton#primary[tone="engage"] { background: #3ecf8e; }
#AgilexPanel QPushButton#primary[tone="engage"]:hover { background: #55d89c; }
#AgilexPanel QPushButton#primary[tone="disengage"] { background: #f5a524; }
#AgilexPanel QPushButton#primary[tone="disengage"]:hover { background: #f7b343; }
#AgilexPanel QPushButton#primary:disabled { background: #2a303b; color: #6b7280; }
#AgilexPanel QPushButton#danger { background: transparent; color: #f04f5f; border: 1px solid #6a2a33; }
#AgilexPanel QPushButton#danger:hover { background: rgba(240, 79, 95, 0.12); }
#AgilexPanel QPushButton#danger:disabled { color: #5d6573; border-color: #2b303a; }
#AgilexPanel QPushButton#record, #AgilexPanel QPushButton#small { padding: 2px 8px; font-size: 8pt;
  border-radius: 9px; min-height: 14px; }
#AgilexPanel QPushButton#record:checked, #AgilexPanel QPushButton#recordSensors:checked {
  color: #f04f5f; border-color: #6a2a33; background: rgba(240, 79, 95, 0.12); }

#AgilexPanel QFrame#segmented { background: #282d37; border: 1px solid #353b47; border-radius: 8px; }
#AgilexPanel QFrame#segmented QPushButton { background: transparent; border: none; border-radius: 6px;
  color: #8b93a3; padding: 5px 10px; font-weight: 600; }
#AgilexPanel QFrame#segmented QPushButton:checked { background: #3a4252; color: #e6e9ef; }
#AgilexPanel QFrame#segmented QPushButton:disabled:checked { color: #8b93a3; }

#AgilexPanel QPushButton#layer { border-radius: 10px; padding: 2px 8px; min-height: 16px; font-size: 8pt;
  color: #8b93a3; background: transparent; border: 1px solid #353b47; }
#AgilexPanel QPushButton#layer:checked { color: #e6e9ef; background: rgba(76, 154, 255, 0.18);
  border-color: rgba(76, 154, 255, 0.55); }

#AgilexPanel QLabel#chip { border-radius: 7px; padding: 2px 8px; font-size: 8pt; font-weight: 600;
  color: #8b93a3; background: #282d37; }
#AgilexPanel QLabel#chip[tone="good"] { color: #3ecf8e; background: rgba(62, 207, 142, 0.14); }
#AgilexPanel QLabel#chip[tone="warn"] { color: #f5a524; background: rgba(245, 165, 36, 0.14); }
#AgilexPanel QLabel#chip[tone="bad"] { color: #f04f5f; background: rgba(240, 79, 95, 0.14); }
#AgilexPanel QLabel#chip[tone="accent"] { color: #4c9aff; background: rgba(76, 154, 255, 0.16); }
"""

# The builder uses the same panel controls/cards so palette changes stay consistent.
STYLESHEET += STYLESHEET.replace("#AgilexPanel", "#VehicleBuilder")
STYLESHEET += """
#VehicleBuilder { background: #16181d; }
#VehicleBuilder QLabel#builderTitle { font-size: 17pt; font-weight: 700; }
#VehicleBuilder QPushButton#builderSave { background: #4c9aff; color: #0f1115;
  border-color: #4c9aff; font-weight: 700; padding: 8px 22px; }
#VehicleBuilder QPushButton#builderSave:hover { background: #64a8ff; }
#VehicleBuilder QTabWidget::pane { border: none; background: #16181d; }
#VehicleBuilder QTabBar::tab { background: #222731; color: #8b93a3; border: none;
  padding: 10px 10px; margin-right: 3px; border-radius: 7px; font-size: 8.5pt; }
#VehicleBuilder QTabBar::tab:selected { background: #29394f; color: #9dc6ff; }
#VehicleBuilder QTabBar::tab:hover { color: #e6e9ef; background: #2a3342; }
#VehicleBuilder QTabBar::scroller { width: 64px; }
#VehicleBuilder QTabBar QToolButton { padding: 0; border-radius: 5px; }
#VehicleBuilder QTabBar QToolButton:disabled { color: #5d6573; background: #222630; }
#VehicleBuilder QScrollArea, #VehicleBuilder QScrollArea > QWidget > QWidget { background: #16181d; }
#VehicleBuilder QScrollBar:vertical { background: #16181d; width: 6px; margin: 0; }
#VehicleBuilder QScrollBar::handle:vertical { background: #323844; border-radius: 3px; min-height: 28px; }
#VehicleBuilder QScrollBar::add-line:vertical, #VehicleBuilder QScrollBar::sub-line:vertical { height: 0; }
#VehicleBuilder QScrollBar::add-page:vertical, #VehicleBuilder QScrollBar::sub-page:vertical { background: none; }
#VehicleBuilder QListWidget { background: #282d37; border: 1px solid #353b47; border-radius: 7px; padding: 4px; }
#VehicleBuilder QListWidget::item { padding: 7px; border-radius: 4px; }
#VehicleBuilder QListWidget::item:selected { background: #303d51; color: #c9e0ff; }
#VehicleBuilder QDoubleSpinBox::up-button, #VehicleBuilder QDoubleSpinBox::down-button {
  width: 16px; border: none; background: transparent; }
#VehicleBuilder QCheckBox { spacing: 9px; color: #c9ced8; }
#VehicleBuilder QCheckBox::indicator { width: 16px; height: 16px; border-radius: 5px;
  border: 1px solid #48556a; background: #282d37; }
#VehicleBuilder QCheckBox::indicator:checked { background: #4c9aff; border-color: #6aafff; }
#VehicleBuilder QDoubleSpinBox#dimensionEditor { background: #243b5b; color: #e6f0ff;
  border: 1px solid #4c9aff; border-radius: 7px; padding: 0 4px; min-height: 0; }
"""

STYLESHEET += """
#VehicleBuilder QSpinBox { background: #282d37; color: #e6e9ef; border: 1px solid #353b47;
  border-radius: 6px; padding: 3px 8px; min-height: 20px; }
#VehicleBuilder QSpinBox:disabled { color: #5d6573; background: #222630; }
#VehicleBuilder QSpinBox::up-button, #VehicleBuilder QSpinBox::down-button {
  width: 16px; border: none; background: transparent; }
"""
