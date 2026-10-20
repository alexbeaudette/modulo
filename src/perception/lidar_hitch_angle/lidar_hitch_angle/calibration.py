"""Stationary sample collection and persistent hitch calibration."""
from collections import deque
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import yaml


class CalibrationWindow:
    def __init__(self):
        self.samples = deque()
        self.velocity = None
        self.velocity_at = -math.inf

    def speed(self, value, now):
        self.velocity, self.velocity_at = value, now
        if not math.isfinite(value) or abs(value) > 0.02:
            self.samples.clear()

    def add(self, angle, now):
        if self.samples and now - self.samples[-1][0] >= 0.5:
            self.samples.clear()
        if math.isfinite(angle):
            self.samples.append((now, angle))
        self.prune(now)

    def prune(self, now):
        while self.samples and now - self.samples[0][0] > 5.0:
            self.samples.popleft()

    def summary(self, now):
        self.prune(now)
        values = [value for _, value in self.samples]
        stationary = (self.velocity is not None and math.isfinite(self.velocity)
                      and abs(self.velocity) <= 0.02 and now - self.velocity_at < 0.5)
        fresh = bool(self.samples) and now - self.samples[-1][0] < 0.5
        span = self.samples[-1][0] - self.samples[0][0] if self.samples else 0.0
        std = float(np.std(values)) if values else None
        ready = bool(stationary and fresh and len(values) >= 25 and span >= 3.0 and std <= 2.0)
        return dict(samples=len(values), std_deg=std, stationary=stationary, ready=ready,
                    mean_deg=float(np.mean(values)) if values else None)


def save_calibration(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = stream.name
            yaml.safe_dump(values, stream)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
