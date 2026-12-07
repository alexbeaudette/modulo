"""Hitch calibration controls and estimator feedback."""
import numpy as np

from .panel_state import IDLE, OBSERVING, RECORDING, ENGAGED
from .qt import QtWidgets
from .widgets import set_tone


class HitchControls:
    def _hitch_calibration(self, layout):
        body = self._card(layout, "HITCH CALIBRATION")
        self.hitch_calibration_card = body.parentWidget()
        hint = QtWidgets.QLabel("Align truck and trailer. Hold still for 3–5 seconds, then press Set 0°. "
                               "Recording alone does not save calibration.")
        hint.setWordWrap(True)
        body.addWidget(hint)
        self.hitch_start = QtWidgets.QPushButton("Start calibration recording")
        self.hitch_start.clicked.connect(self._start_hitch_calibration)
        body.addWidget(self.hitch_start)
        self.hitch_zero = QtWidgets.QPushButton("Set 0° (straight)")
        self.hitch_zero.setEnabled(False)
        self.hitch_zero.clicked.connect(lambda: self.bridge.calibrate_hitch())
        body.addWidget(self.hitch_zero)
        self.hitch_preview = QtWidgets.QCheckBox("Show trailer detection points")
        self.hitch_preview.setToolTip("Green points are used by the estimator; the green box is its detection region.")
        self.hitch_preview.toggled.connect(self._preview_hitch)
        body.addWidget(self.hitch_preview)
        self.hitch_readout = QtWidgets.QLabel("Waiting for estimator")
        self.hitch_readout.setWordWrap(True)
        body.addWidget(self.hitch_readout)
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
        self.hitch_calibration_card.hide()

    def _start_hitch_calibration(self):
        self.hitch_preview.setChecked(True)
        self._record_sensors()

    def _preview_hitch(self, on):
        self.view.hitch_calibration = on
        if on:
            self.view.center = np.array([-1.0, 0.0])
            self.view.scale = max(self.view.width(), 400) / 5.0
            self.view.set_follow(False)

    def _show_hitch_calibration(self, status):
        visible = self.connected and status.mode == "robot" and status.trailer
        self.hitch_calibration_card.setVisible(visible and self.state in (IDLE, OBSERVING, RECORDING))
        self.view.hitch_calibration = visible and self.state in (OBSERVING, RECORDING) and self.hitch_preview.isChecked()
        self.hitch_start.setEnabled(visible and self.state == IDLE)
        self.hitch_preview.setEnabled(visible and self.state in (IDLE, OBSERVING, RECORDING))
        latest = getattr(self.bridge, "hitch_calibration", None)
        data = latest.value if latest is not None and latest.fresh(0.5) else None
        active = visible and self.state in (OBSERVING, RECORDING)
        self.hitch_zero.setEnabled(bool(active and data and data.get("ready")))
        self.hitch_apply.setEnabled(bool(active and data))
        if data:
            angle, raw, std = data.get("angle_deg"), data.get("raw_deg"), data.get("std_deg")
            angle_text = "—" if angle is None else f"{angle:+.1f}°"
            raw_text = "—" if raw is None else f"{raw:+.1f}°"
            jitter = "—" if std is None else f"{std:.1f}°"
            state = ("No trailer face — adjust detection region" if data.get('points', 0) < 10 else
                     "Estimate rejected / angle unstable — check trailer detection points and region"
                     if 'filtered_deg' in data and data['filtered_deg'] is None else
                     "Waiting for stationary CAN feedback" if not data.get('stationary') else
                     "Steady — ready to zero" if data.get("ready") else
                     "Angle unstable — check trailer detection points and region" if std is not None and std > 2. else
                     f"Collecting steady samples: {data.get('samples', 0)}/25; need at least 3 seconds")
            if not active:
                state = "Disengage to calibrate" if self.state == ENGAGED else "Start sensors to set 0°; recording alone does not save zero."
            self.hitch_readout.setText(f"Angle {angle_text} · raw {raw_text}\n"
                                      f"{data.get('points', 0)} points · variation {jitter}\n{state}")
            self.hitch_zero.setToolTip("Save the current aligned pose as 0°" if self.hitch_zero.isEnabled() else state)
            if not self._hitch_settings_loaded:
                for key, spin in self.hitch_roi.items():
                    spin.setValue(data[key])
                self.hitch_flip.setChecked(data['hitch_angle_sign'] < 0)
                self._hitch_settings_loaded = True
        else:
            message = ("Waiting for live estimator feedback" if active else
                       "Start calibration recording or Start an observation session to set 0°. "
                       "A saved recording does not apply calibration automatically.")
            self.hitch_readout.setText(message)
            self.hitch_zero.setToolTip(message)
            self._hitch_settings_loaded = False
        reply = getattr(self.bridge, "hitch_reply", None)
        if reply is not None:
            self.hitch_notice.setText(reply[1])
            set_tone(self.hitch_notice, "" if reply[0] else "bad")
