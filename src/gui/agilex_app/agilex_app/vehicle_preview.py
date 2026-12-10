"""Interactive orthographic vehicle drawing for the profile builder."""
import math

from agilex_bringup.vehicle_profiles import hitch_geometry, axle_positions

from . import theme
from .qt import QtCore, QtGui, QtWidgets, Signal, event_position


class DimensionEditor(QtWidgets.QDoubleSpinBox):
    """An on-canvas value editor; Enter/focus loss commits, Escape cancels."""
    committed = Signal(float)
    cancelled = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setDecimals(3)
        self.setRange(0, 1000)
        self.setSingleStep(.01)
        self.setSuffix(" m")
        self.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setObjectName("dimensionEditor")

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape:
            self.cancelled.emit()
        elif event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.interpretText()
            self.committed.emit(self.value())
        else:
            super().keyPressEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if self.isVisible():
            self.interpretText()
            self.committed.emit(self.value())


class VehiclePreview(QtWidgets.QWidget):
    dimensionChanged = Signal(str, float)
    sensorSelected = Signal(int)

    def __init__(self):
        super().__init__()
        from agilex_bringup.vehicle_profiles import new_profile
        self.profile = new_profile()
        self.selected_sensor = -1
        self.dimension_regions = {}
        self.sensor_regions = []
        self.hovered = None
        self.editing = None
        self.setMinimumSize(570, 570)
        self.setMouseTracking(True)
        self.editor = DimensionEditor(self)
        self.editor.hide()
        self.editor.committed.connect(self._commit)
        self.editor.cancelled.connect(self._cancel)
        self.setToolTip("Click a dimension to edit it. Click a sensor to select it.")

    def _commit(self, value):
        key = self.editing
        self.editing = None
        self.editor.hide()
        if key is not None:
            self.dimensionChanged.emit(key, value)
        self.update()

    def _cancel(self):
        self.editing = None
        self.editor.hide()
        self.update()

    def mouseMoveEvent(self, event):
        position = event_position(event)
        hovered = next((key for key, rect in self.dimension_regions.items() if rect.contains(position)), None)
        sensor = any(rect.contains(position) for _, rect in self.sensor_regions)
        self.setCursor(QtCore.Qt.PointingHandCursor if hovered or sensor else QtCore.Qt.ArrowCursor)
        if hovered != self.hovered:
            self.hovered = hovered
            self.update()

    def leaveEvent(self, event):
        self.hovered = None
        self.update()

    def mousePressEvent(self, event):
        if event.button() != QtCore.Qt.LeftButton:
            return super().mousePressEvent(event)
        position = event_position(event)
        for key, rect in self.dimension_regions.items():
            if rect.contains(position):
                if self.editing:
                    self._commit(self.editor.value())
                self.editing = key
                value = hitch_geometry(self.profile)[key[6:]] if key.startswith('hitch_') else self.profile['geometry'][key]
                self.editor.setValue(value)
                self.editor.setGeometry(rect.toAlignedRect())
                self.editor.show()
                self.editor.setFocus()
                self.editor.selectAll()
                return
        for index, rect in reversed(self.sensor_regions):
            if rect.contains(position):
                self.sensorSelected.emit(index)
                return
        if self.editing:
            self._commit(self.editor.value())

    def resizeEvent(self, event):
        if self.editing:
            self._commit(self.editor.value())
        super().resizeEvent(event)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        self.dimension_regions = {}
        self.sensor_regions = []
        g = self.profile['geometry']
        sensors = self.profile['sensors']
        hitch = hitch_geometry(self.profile)
        positions = axle_positions(self.profile)
        differential = self.profile['kinematics'] == 'differential'
        w, h = self.width(), self.height()
        gap = 12
        card_height = (h - gap - 34) / 2
        top_card = QtCore.QRectF(0, 0, w, card_height)
        side_card = QtCore.QRectF(0, card_height + gap, w, card_height)
        font = self.font()
        font.setPointSizeF(9)
        p.setFont(font)

        def pen(color, width=1, dashed=False):
            result = QtGui.QPen(QtGui.QColor(color), width)
            if dashed:
                result.setStyle(QtCore.Qt.DashLine)
            p.setPen(result)

        def line(x1, y1, x2, y2, color=theme.BORDER, dashed=False):
            pen(color, 1, dashed)
            p.drawLine(QtCore.QLineF(x1, y1, x2, y2))

        def text(x, y, value, color=theme.MUTED):
            pen(color)
            p.drawText(QtCore.QPointF(x, y), value)

        def rounded(rect, fill, stroke=theme.BORDER, radius=6, stroke_width=1):
            pen(stroke, stroke_width)
            p.setBrush(QtGui.QColor(fill))
            p.drawRoundedRect(rect, radius, radius)

        def card(rect, title, subtitle, number):
            rounded(rect.adjusted(.5, .5, -.5, -.5), theme.SURFACE, theme.BORDER, 12, 2)
            text(rect.left() + 20, rect.top() + 27, title, theme.TEXT)
            text(rect.left() + 20, rect.top() + 46, subtitle)
            text(rect.right() - 55, rect.top() + 29, number, theme.MUTED)
            # Fine drafting grid, kept inside the viewing area.
            p.save()
            p.setClipRect(rect.adjusted(12, 58, -12, -12))
            for x in range(24, w, 24):
                for y in range(int(rect.top() + 70), int(rect.bottom()), 24):
                    pen(theme.BORDER)
                    p.drawPoint(QtCore.QPointF(x, y))
            p.restore()

        def dimension(key, label, x, y, x1=None, x2=None, vertical=None):
            value = hitch[key[6:]] if key.startswith("hitch_") else g[key]
            caption = f'{label}  {value:.3f} m'
            width = p.fontMetrics().horizontalAdvance(caption) + 24
            rect = QtCore.QRectF(max(8, min(x - width / 2, w - width - 8)), y - 14, width, 28)
            color = theme.ACCENT if self.hovered == key or self.editing == key else theme.MUTED
            if x1 is not None:
                line(x1, y, x2, y, color)
                for end in (x1, x2):
                    line(end, y - 5, end, y + 5, color)
            if vertical is not None:
                vx, y1, y2 = vertical
                line(vx, y1, vx, y2, color)
                for end in (y1, y2):
                    line(vx - 5, end, vx + 5, end, color)
            rounded(rect, theme.INPUT, color, 7, 2)
            pen(theme.TEXT)
            p.drawText(rect, QtCore.Qt.AlignCenter, caption)
            self.dimension_regions[key] = rect

        card(top_card, 'PLAN VIEW', 'Footprint, wheel track & sensor placement', '→ X')
        card(side_card, 'SIDE ELEVATION', 'Body envelope & axle geometry', '↑ Z')
        # Both views use the same longitudinal scale. Allow room around off-body sensors.
        xmin = min(-g['rear_overhang'], -g['wheel_radius'], *[s['x'] - .08 for s in sensors])
        if hitch['enabled']:
            xmin = min(xmin, -hitch['offset'] - .04)
        xmax = max(g['length'] - g['rear_overhang'], positions[-1] + g['wheel_radius'], *[s['x'] + .08 for s in sensors])
        ymax = max(g['width'] / 2, g['track_width'] / 2 + g['wheel_width'] / 2, *[abs(s['y']) + .08 for s in sensors])
        zmin = min([0.] + [s['z'] - .08 for s in sensors])
        zmax = max(g['wheel_radius'] + g['height'], 2 * g['wheel_radius'], *[s['z'] + .08 for s in sensors])
        if hitch['enabled']:
            zmax = max(zmax, hitch['height'] + .04)
        scale = max(.001, min((w - 250) / max(xmax - xmin, .01),
                             (card_height - 155) / max(2 * ymax, zmax - zmin, .01)))
        left = (w - (xmax - xmin) * scale) / 2
        sx = lambda x: left + (x - xmin) * scale
        center = top_card.top() + 85 + (card_height - 145) / 2
        ty = lambda y: center - y * scale
        ground = side_card.bottom() - 63
        sz = lambda z: ground - (z - zmin) * scale
        rear, front = sx(-g['rear_overhang']), sx(g['length'] - g['rear_overhang'])
        body_top, body_bottom = ty(g['width'] / 2), ty(-g['width'] / 2)
        length, width = g['length'] * scale, g['width'] * scale
        # Shadow and a tapered, chamfered outer shell, always inside the physical envelope.
        body = QtGui.QPainterPath()
        body.moveTo(rear + length * .06, body_top)
        body.lineTo(front - length * .13, body_top)
        body.lineTo(front, body_top + width * .15)
        body.lineTo(front, body_bottom - width * .15)
        body.lineTo(front - length * .13, body_bottom)
        body.lineTo(rear + length * .06, body_bottom)
        body.lineTo(rear, body_bottom - width * .08)
        body.lineTo(rear, body_top + width * .08)
        body.closeSubpath()
        if differential:
            body = QtGui.QPainterPath()
            body.addRoundedRect(QtCore.QRectF(rear, body_top, length, width), min(20, width * .18), min(20, width * .18))
        p.save()
        p.translate(0, 5)
        p.fillPath(body, QtGui.QColor('#14181f'))
        p.restore()
        gradient = QtGui.QLinearGradient(rear, body_top, front, body_bottom)
        gradient.setColorAt(0, QtGui.QColor('#738091'))
        gradient.setColorAt(.45, QtGui.QColor('#3e6578' if differential else '#4c596c'))
        gradient.setColorAt(1, QtGui.QColor('#354256'))
        pen('#8c9bae', 1.2)
        p.setBrush(gradient)
        p.drawPath(body)
        # Inset equipment deck, hood, bumpers and fasteners.
        rounded(QtCore.QRectF(rear + length * .12, body_top + width * .14, length * .53, width * .72), '#303b4c', '#738196', 7)
        if differential:
            rounded(QtCore.QRectF(rear + length * .20, body_top + width * .18, length * .60, width * .64), '#283e50', '#6e9ab2', 9)
            text(rear + length * .29, center + 4, 'DIFF DRIVE', '#90b4c9')
        else:
            rounded(QtCore.QRectF(rear + length * .70, body_top + width * .18, length * .19, width * .64), '#53647a', '#7a8da5', 5)
        for sign in (-1, 1):
            y = center + sign * width * .32
            line(rear + length * .17, y, rear + length * .58, y, '#46566c')
            rounded(QtCore.QRectF(front - 5, center + sign * width * .30 - 5, 5, 10), '#c4e4ff', '#b3d6ff', 2)
        for x in (rear + length * .15, rear + length * .61):
            for y in (body_top + width * .19, body_bottom - width * .19):
                pen('#90a0b5')
                p.setBrush(QtGui.QColor('#202a38'))
                p.drawEllipse(QtCore.QPointF(x, y), 2, 2)
        rounded(QtCore.QRectF(rear - 2, center - width * .32, 5, width * .64), '#222b38', '#5d6c80', 2)
        if hitch['enabled']:
            hx = sx(-hitch['offset'])
            rounded(QtCore.QRectF(hx, center - max(3, .03 * scale), max(1, rear - hx), max(6, .06 * scale)),
                    '#354357', '#8193ac', 3)
            pen('#b5c6db', 1.5)
            p.setBrush(QtGui.QColor('#4f657e'))
            p.drawEllipse(QtCore.QPointF(hx, center), max(5, .035 * scale), max(5, .035 * scale))
            p.setBrush(QtGui.QColor('#1a2330'))
            p.drawEllipse(QtCore.QPointF(hx, center), max(2, .015 * scale), max(2, .015 * scale))
            line(hx, center - 9, hx, top_card.bottom() - 27, theme.BORDER, True)
            dimension('hitch_offset', 'Hitch offset', 108, top_card.bottom() - 27)
        # Tires with tread lines and side rails; faint axle datums.
        for x in positions:
            line(sx(x), body_top - 12, sx(x), body_bottom + 12, theme.BORDER, True)
            for sign in (-1, 1):
                tire = QtCore.QRectF(sx(x - g['wheel_radius']), ty(sign * g['track_width'] / 2 + g['wheel_width'] / 2),
                                    2 * g['wheel_radius'] * scale, g['wheel_width'] * scale)
                rounded(tire, '#161c25', '#627187', 4)
                p.save()
                p.setClipRect(tire.adjusted(2, 2, -2, -2))
                for tx in range(int(tire.left() + 4), int(tire.right()), 7):
                    line(tx, tire.top() + 2, tx + 3, tire.bottom() - 2, '#364152')
                p.restore()
                steered = not differential and (x == positions[-1] or self.profile['kinematics'] == 'four_wheel_steering' and x == positions[0])
                if steered:
                    line(tire.left() + 5, tire.center().y(), tire.right() - 5, tire.center().y(), theme.ACCENT)
        line(sx(xmin) - 12, center, sx(xmax) + 12, center, theme.BORDER, True)
        dimension('length', 'Length', w / 2, 76, rear, front)
        dimension('width', 'Width', w - 88, center, vertical=(front + 24, body_top, body_bottom))
        dimension('track_width', 'Track', 83, center, vertical=(rear - 24, ty(g['track_width'] / 2), ty(-g['track_width'] / 2)))
        tire_y = ty(-g['track_width'] / 2)
        line(sx(positions[-1]), tire_y + g['wheel_width'] * scale / 2,
             w / 2, top_card.bottom() - 27, theme.BORDER)
        dimension('wheel_width', 'Tire width', w / 2, top_card.bottom() - 27)

        # Side chassis: raised deck, sloping nose and rounded wheel cutouts.
        chassis_top = sz(g['wheel_radius'] + g['height'])
        chassis_bottom = sz(g['wheel_radius'])
        body_height = chassis_bottom - chassis_top
        side = QtGui.QPainterPath()
        side.moveTo(rear, chassis_top + body_height * .18)
        side.lineTo(rear + length * .06, chassis_top)
        side.lineTo(front - length * .24, chassis_top)
        side.lineTo(front - length * .07, chassis_top + body_height * .28)
        side.lineTo(front, chassis_top + body_height * .36)
        side.lineTo(front, chassis_bottom - 5)
        side.lineTo(front - 6, chassis_bottom)
        side.lineTo(rear + 6, chassis_bottom)
        side.lineTo(rear, chassis_bottom - 5)
        side.closeSubpath()
        if differential:
            side = QtGui.QPainterPath()
            side.addRoundedRect(QtCore.QRectF(rear, chassis_top, length, body_height), 12, 12)
        r = g['wheel_radius'] * scale
        for x in positions:
            arch = QtGui.QPainterPath()
            arch.addEllipse(QtCore.QPointF(sx(x), sz(g['wheel_radius'])), r * 1.09, r * 1.09)
            side = side.subtracted(arch)
        gradient = QtGui.QLinearGradient(0, chassis_top, 0, chassis_bottom)
        gradient.setColorAt(0, QtGui.QColor('#7b8797'))
        gradient.setColorAt(.35, QtGui.QColor('#556379'))
        gradient.setColorAt(1, QtGui.QColor('#303d51'))
        pen('#8c9bae', 1.2)
        p.setBrush(gradient)
        p.drawPath(side)
        p.save()
        p.setClipPath(side)
        rounded(QtCore.QRectF(rear + length * .12, chassis_top + body_height * .18, length * .52, body_height * .33), '#354256', '#7c8ba0', 4)
        for i in range(5):
            x = rear + length * (.72 + i * .026)
            line(x, chassis_top + body_height * .35, x - 3, chassis_top + body_height * .58, '#29364a')
        p.restore()
        if hitch['enabled']:
            hx, hy = sx(-hitch['offset']), sz(hitch['height'])
            rounded(QtCore.QRectF(hx, hy + 2, max(1, rear - hx + 3), 6), '#354357', '#8193ac', 2)
            line(hx, hy + 5, hx, hy - 3, '#a8b9cf')
            pen('#c2d2e4', 1.2)
            p.setBrush(QtGui.QColor('#7b91ac'))
            p.drawEllipse(QtCore.QPointF(hx, hy - 3), max(4, .025 * scale), max(4, .025 * scale))
            line(hx, hy, hx - 18, hy, theme.BORDER)
            text(hx - 48, hy - 13, 'HITCH', theme.MUTED)
            dimension('hitch_height', 'Hitch height', w - 100, side_card.top() + 76)
        # Ground line, wheels, alloy hubs and bolts.
        line(rear - 30, sz(0) + 2, front + 30, sz(0) + 2, theme.BORDER)
        for x in positions:
            point = QtCore.QPointF(sx(x), sz(g['wheel_radius']))
            pen('#11161e', 3)
            p.setBrush(QtGui.QColor('#202833'))
            p.drawEllipse(point, r, r)
            pen('#4c596b', 2)
            p.setBrush(QtGui.QColor('#151d28'))
            p.drawEllipse(point, r * .76, r * .76)
            pen('#8896a9')
            p.setBrush(QtGui.QColor('#506078'))
            p.drawEllipse(point, r * .49, r * .49)
            for angle in range(0, 360, 60):
                a = math.radians(angle)
                p.setBrush(QtGui.QColor('#adbacb'))
                p.drawEllipse(point + QtCore.QPointF(math.cos(a) * r * .30, math.sin(a) * r * .30), 1.7, 1.7)
            pen('#93a3b7')
            p.setBrush(QtGui.QColor('#263346'))
            p.drawEllipse(point, r * .16, r * .16)
        if len(positions) > 1:
            dimension('wheelbase', 'Axle span' if len(positions) > 2 else 'Wheelbase',
                      (sx(0) + sx(positions[-1])) / 2, side_card.bottom() - 29, sx(0), sx(positions[-1]))
        else:
            text(w / 2 - 73, side_card.bottom() - 23, 'Single drive axle · 2 wheels', theme.MUTED)
        dimension('height', 'Body height', w - 88, chassis_top + body_height / 2,
                  vertical=(front + 24, chassis_top, sz(g['wheel_radius'])))
        radius_y = sz(g['wheel_radius'])
        line(135, radius_y, sx(0), radius_y, theme.BORDER)
        line(sx(0), radius_y, sx(0) - r * .7, radius_y - r * .7, theme.MUTED)
        dimension('wheel_radius', 'Radius', 82, radius_y)
        overhang_y = side_card.top() + 76
        line(rear, chassis_top, rear, overhang_y, theme.BORDER, True)
        line(sx(0), chassis_top, sx(0), overhang_y, theme.BORDER, True)
        dimension('rear_overhang', 'Rear extent' if len(positions) == 1 else 'Rear overhang', (rear + sx(0)) / 2, overhang_y, rear, sx(0))
        # Sensor glyphs and interactive targets in both views.
        for index, sensor in enumerate(sensors):
            selected = index == self.selected_sensor
            color = theme.ACCENT if selected else theme.WARN
            for y in (ty(sensor['y']), sz(sensor['z'])):
                point = QtCore.QPointF(sx(sensor['x']), y)
                self.sensor_regions.append((index, QtCore.QRectF(point.x() - 12, y - 12, 24, 24)))
                pen(color, 1.5)
                p.setBrush(theme.color(color, 35))
                p.drawEllipse(point, 11 if selected else 8, 11 if selected else 8)
                if sensor['type'] == 'camera':
                    rounded(QtCore.QRectF(point.x() - 5, y - 4, 10, 8), '#263345', color, 2)
                else:
                    p.setBrush(QtGui.QColor(color))
                    p.drawEllipse(point, 3, 3)
                text(point.x() + 14, y - 10, sensor['name'], theme.LINK if selected else color)
            yaw = math.radians(sensor['yaw'])
            line(sx(sensor['x']), ty(sensor['y']), sx(sensor['x']) + 22 * math.cos(yaw), ty(sensor['y']) - 22 * math.sin(yaw), color)
        # Small local axes at the origin rather than a large cross over the body.
        for y in (center, sz(0)):
            x = sx(0)
            line(x, y, x + 19, y, theme.GOOD)
            line(x, y, x, y - 19, theme.GOOD)
            pen(theme.GOOD)
            p.setBrush(QtGui.QColor(theme.SURFACE))
            p.drawEllipse(QtCore.QPointF(x, y), 3, 3)
        text(10, h - 10, '↗  Click any dimension to edit', theme.LINK)
        text(w - 256, h - 10, 'base_link  ·  x forward / y left / z up')
        p.end()
