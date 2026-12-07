"""Hitch Calibration controls for the driving app."""
import numpy as np

from .panel_state import IDLE, OBSERVING, RECORDING
from .qt import QtWidgets
from .widgets import Card, set_tone


class HitchCard(Card):
    def __init__(self, panel):
        super().__init__(panel, "HITCH CALIBRATION")
        body = self.body
        hint = QtWidgets.QLabel("Align the truck and trailer centre lines, then hold still for 3–5 seconds before setting zero.")
        hint.setWordWrap(True)
        body.addWidget(hint)
        self.hitch_start = QtWidgets.QPushButton("Start calibration recording")
        self.hitch_start.clicked.connect(self._start_hitch_calibration)
        body.addWidget(self.hitch_start)
        self.hitch_preview = QtWidgets.QCheckBox("Show trailer detection points")
        self.hitch_preview.setToolTip("Green points are used by the estimator; the green box is its detection region.")
        self.hitch_preview.toggled.connect(self._preview_hitch)
        body.addWidget(self.hitch_preview)
        self.hitch_readout = QtWidgets.QLabel("Waiting for estimator")
        self.hitch_readout.setWordWrap(True)
        body.addWidget(self.hitch_readout)
        self.hitch_zero = QtWidgets.QPushButton("Set straight / zero")
        self.hitch_zero.clicked.connect(lambda: self.bridge.calibrate_hitch())
        body.addWidget(self.hitch_zero)
        toggle = QtWidgets.QToolButton()
        toggle.setText("Detection region and direction ▸")
        toggle.setCheckable(True)
        body.addWidget(toggle)
        advanced = QtWidgets.QGroupBox("Region in LiDAR frame (metres)")
        advanced.hide()
        toggle.toggled.connect(advanced.setVisible)
        form = QtWidgets.QFormLayout(advanced)
        self.hitch_roi = {}
        for key, label, value in (("roi_x_min", "X minimum", -1.2), ("roi_x_max", "X maximum", -0.35),
                                  ("roi_y_half", "Y half-width", 0.65), ("roi_z_min", "Z minimum", -0.1),
                                  ("roi_z_max", "Z maximum", 0.7)):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0.05 if key == "roi_y_half" else -10., 10.)
            spin.setDecimals(2)
            spin.setSingleStep(0.05)
            spin.setValue(value)
            self.hitch_roi[key] = spin
            form.addRow(label, spin)
        self.hitch_apply = QtWidgets.QPushButton("Apply and save region")
        self.hitch_flip = QtWidgets.QCheckBox("Reverse raw angle sign")
        self.hitch_flip.setChecked(True)
        form.addRow(self.hitch_flip)
        self.hitch_apply.clicked.connect(lambda: self.bridge.calibrate_hitch(dict(
            {key: spin.value() for key, spin in self.hitch_roi.items()},
            hitch_angle_sign=-1.0 if self.hitch_flip.isChecked() else 1.0)))
        form.addRow(self.hitch_apply)
        body.addWidget(advanced)
        self.hitch_notice = QtWidgets.QLabel("Zero sets alignment only; verify measured angles on both sides.")
        self.hitch_notice.setWordWrap(True)
        body.addWidget(self.hitch_notice)
        self._hitch_settings_loaded = False
        self.hide()

    def _start_hitch_calibration(self):
        self.hitch_preview.setChecked(True)
        self.panel.mapping._record_sensors()

    def _preview_hitch(self, on):
        self.view.hitch_calibration = on
        if on:
            self.view.center = np.array([-1.0, 0.0])
            self.view.scale = max(self.view.width(), 400) / 5.0
            self.view.set_follow(False)

    def refresh(self, status):
        visible = self.panel.connected and status.mode == "robot" and status.trailer
        self.setVisible(visible)
        self.view.hitch_calibration = visible and self.panel.state in (OBSERVING, RECORDING) and self.hitch_preview.isChecked()
        self.hitch_start.setEnabled(visible and self.panel.state == IDLE)
        self.hitch_preview.setEnabled(visible and self.panel.state in (IDLE, OBSERVING, RECORDING))
        latest = getattr(self.bridge, "hitch_calibration", None)
        data = latest.value if latest is not None and latest.fresh(0.5) else None
        active = visible and self.panel.state in (OBSERVING, RECORDING)
        self.hitch_zero.setEnabled(bool(active and data and data.get("ready")))
        self.hitch_apply.setEnabled(bool(active and data))
        if data:
            angle, raw, std = data.get("angle_deg"), data.get("raw_deg"), data.get("std_deg")
            angle_text = "—" if angle is None else f"{angle:+.1f}°"
            raw_text = "—" if raw is None else f"{raw:+.1f}°"
            jitter = "—" if std is None else f"{std:.1f}°"
            state = ("No trailer face — adjust detection region" if data.get('points', 0) < 10 else
                     "Waiting for stationary CAN feedback" if not data.get('stationary') else
                     "Steady — ready to zero" if data.get("ready") else "Hold still / collecting samples")
            self.hitch_readout.setText(f"Angle {angle_text} · raw {raw_text}\n"
                                      f"{data.get('points', 0)} points · variation {jitter}\n{state}")
            if not self._hitch_settings_loaded:
                for key, spin in self.hitch_roi.items():
                    spin.setValue(data[key])
                self.hitch_flip.setChecked(data['hitch_angle_sign'] < 0)
                self._hitch_settings_loaded = True
        else:
            self.hitch_readout.setText("Waiting for estimator" if active else "Start a calibration recording to see the trailer.")
            self._hitch_settings_loaded = False
        reply = getattr(self.bridge, "hitch_reply", None)
        if reply is not None:
            self.hitch_notice.setText(reply[1])
            set_tone(self.hitch_notice, "" if reply[0] else "bad")
