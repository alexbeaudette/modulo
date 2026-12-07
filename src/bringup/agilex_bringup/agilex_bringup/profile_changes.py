"""Compare saved edits with the source profile captured at session start."""
from copy import deepcopy
from pathlib import Path

from .vehicle_profiles import load_profile


class ProfileChanges:
    def __init__(self):
        self.path = None
        self.original = None
        self._signature = None
        self._status = (False, "")

    def start(self, path, profile):
        self.path = Path(path)
        self.original = deepcopy(profile)
        self._signature = None
        self._status = (False, "")

    def status(self):
        if self.path is None:
            return False, ""
        try:
            stat = self.path.stat()
            signature = (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            if signature != self._signature:
                changed = load_profile(self.path) != self.original
                self._status = (changed, "Profile updated · Stop and Start to apply" if changed else "")
                self._signature = signature
        except FileNotFoundError:
            self._signature = None
            self._status = (True, "Saved profile missing · Restore it before restarting")
        except (ValueError, OSError) as error:
            self._signature = None
            self._status = (True, f"Saved profile needs attention · {error}")
        return self._status
