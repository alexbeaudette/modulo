"""The Linux desktop must resolve modulo's identity to its launcher and icon."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/gui/agilex_app"))
from agilex_app.desktop import install


def test_desktop_registration_resolves_modulo_icon_and_launches_workspace(tmp_path):
    gi = pytest.importorskip("gi")
    gi.require_version("Gio", "2.0")
    from gi.repository import Gio

    root = tmp_path / 'modulo 100% $lab "room"'
    executable = root / "launch.sh"
    icon = root / "src/gui/agilex_app/agilex_app/assets/modulo-icon-256.png"
    icon.parent.mkdir(parents=True)
    shutil.copy(ROOT / "src/gui/agilex_app/agilex_app/assets/modulo-icon-256.png", icon)
    executable.write_text('#!/usr/bin/python3\nfrom pathlib import Path\n'
                          'Path(__file__).with_name("launched").write_text("ok")\n')
    executable.chmod(0o755)
    destination = install(root, tmp_path / "data")
    validator = shutil.which("desktop-file-validate")
    if validator:
        subprocess.run([validator, str(destination)], check=True)
    info = Gio.DesktopAppInfo.new_from_filename(str(destination))
    assert info is not None
    assert info.get_name() == "modulo"
    assert info.get_startup_wm_class() == "modulo"
    assert info.get_icon().get_file().get_path() == str(icon)
    info.launch([], None)
    # Wait for only the benign test launcher to confirm Exec quoting, including %/$/quotes.
    import time
    deadline = time.monotonic() + 3
    marker = root / "launched"
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(.01)
    assert marker.read_text() == "ok"
    before = destination.stat().st_mtime_ns
    assert install(root, tmp_path / "data") == destination
    assert destination.stat().st_mtime_ns == before
