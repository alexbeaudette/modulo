"""modulo's dark theme. All palette values live in assets/modulo-tokens.json."""
import json
from pathlib import Path
import re

from .qt import QtGui

ASSETS = Path(__file__).with_name("assets")
TOKENS = json.loads((ASSETS / "modulo-tokens.json").read_text())["dark"]

WINDOW = TOKENS["color-bg"]
SURFACE = TOKENS["color-surface"]
INPUT = TOKENS["color-surface-raised"]
BORDER = TOKENS["color-border"]
TEXT = TOKENS["color-text"]
MUTED = TOKENS["color-text-muted"]
DISABLED = TOKENS["color-text-disabled"]
ACCENT = TOKENS["color-accent"]
ON_ACCENT = TOKENS["color-on-accent"]
LINK = TOKENS["color-link"]
SIM = TOKENS["color-sim"]
REAL = TOKENS["color-real"]
# Preserve the original vehicle marker when no model has arrived yet.
VEHICLE_FALLBACK = TOKENS["color-vehicle-fallback"]
GOOD = TOKENS["color-success"]
WARN = TOKENS["color-warning"]
BAD = TOKENS["color-danger"]
TRAILER = SIM
PREDICTION = TEXT
REFERENCE = LINK


def color(name, alpha=255):
    result = QtGui.QColor(name)
    result.setAlpha(alpha)
    return result


def rgb(name):
    value = QtGui.QColor(name)
    return value.red(), value.green(), value.blue()


def tint(name, alpha):
    return color(name, alpha).name(QtGui.QColor.HexArgb)


def stylesheet():
    values = dict(TOKENS)
    for role in ("success", "warning", "danger"):
        values[f"color-{role}-tint"] = tint(TOKENS[f"color-{role}"], 28)
    source = (ASSETS / "modulo.qss").read_text()
    source += source.replace("#AgilexPanel", "#VehicleBuilder")
    source += (ASSETS / "modulo-builder.qss").read_text()
    return re.sub(r"@(color-[a-z-]+)@", lambda match: values[match[1]], source)


STYLESHEET = stylesheet()


def icon():
    # PNG fallback also works on systems without the Qt SVG image plugin.
    result = QtGui.QIcon(str(ASSETS / "modulo-icon-512.png"))
    for size in (16, 32, 48):
        result.addFile(str(ASSETS / f"modulo-favicon-{size}.png"))
    return result


def apply_font(app):
    """Load the supplied Jost faces without requiring a system font installation."""
    bundled_families = []
    for path in sorted((ASSETS / "fonts").glob("*")):
        if path.suffix.lower() in (".ttf", ".otf", ".ttc"):
            font_id = QtGui.QFontDatabase.addApplicationFont(str(path))
            if font_id >= 0:
                bundled_families.extend(QtGui.QFontDatabase.applicationFontFamilies(font_id))
    families = ["Jost"]
    families.extend(family for family in bundled_families if family not in families)
    font = app.font()
    font.setFamilies(families)
    font.setWeight(QtGui.QFont.Normal)
    app.setFont(font)
    return QtGui.QFontInfo(font).family()


def apply(app):
    """Apply Fusion, the modulo palette, icon and bundled app font."""
    app.setStyle("Fusion")
    apply_font(app)
    app.setWindowIcon(icon())
    palette = QtGui.QPalette()
    for role, value in (("Window", WINDOW), ("WindowText", TEXT), ("Base", INPUT),
                        ("AlternateBase", SURFACE), ("ToolTipBase", INPUT), ("ToolTipText", TEXT),
                        ("Text", TEXT), ("Button", SURFACE), ("ButtonText", TEXT),
                        ("BrightText", BAD), ("Highlight", ACCENT), ("HighlightedText", ON_ACCENT),
                        ("Link", LINK), ("LinkVisited", SIM), ("PlaceholderText", MUTED),
                        ("Light", BORDER), ("Midlight", BORDER), ("Mid", BORDER),
                        ("Dark", WINDOW), ("Shadow", WINDOW)):
        palette.setColor(getattr(QtGui.QPalette, role), QtGui.QColor(value))
    for role in ("WindowText", "Text", "ButtonText", "PlaceholderText"):
        palette.setColor(QtGui.QPalette.Disabled, getattr(QtGui.QPalette, role), QtGui.QColor(DISABLED))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)
