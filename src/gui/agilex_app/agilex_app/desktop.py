"""Register the workspace launcher so Linux desktops can resolve modulo's icon."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess


APP_ID = "modulo"


def _value(text):
    return str(text).replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r")


def _exec_argument(path):
    # Desktop Exec has its own quoting and percent field codes, independent of a shell.
    text = str(path).replace("%", "%%")
    for character in ("\\", '"', "`", "$"):
        text = text.replace(character, "\\" + character)
    return _value('"' + text + '"')


def launcher(root):
    root = Path(root).resolve()
    executable = root / "launch.sh"
    icon = root / "src/gui/agilex_app/agilex_app/assets/modulo-icon-256.png"
    for path in (executable, icon):
        if not path.is_file():
            raise FileNotFoundError(f"Missing modulo launcher asset: {path}")
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=modulo\n"
        "Comment=Robotics session controls and map\n"
        f"Exec=/usr/bin/env {_exec_argument(executable)}\n"
        f"Path={_value(root)}\n"
        f"Icon={_value(icon)}\n"
        "Terminal=false\n"
        "StartupNotify=true\n"
        "StartupWMClass=modulo\n"
        "Categories=Science;\n"
    )


def install(root=None, data_home=None):
    if root is None:
        root = os.environ.get("AGILEX_STACK_ROOT") or Path(__file__).resolve().parents[4]
    if data_home is None:
        data_home = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
    destination = Path(data_home) / "applications" / f"{APP_ID}.desktop"
    content = launcher(root)
    if destination.is_file() and destination.read_text() == content:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".desktop.tmp")
    temporary.write_text(content)
    temporary.replace(destination)
    updater = shutil.which("update-desktop-database")
    if updater:
        subprocess.run([updater, str(destination.parent)], check=False, capture_output=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--data-home", type=Path)
    args = parser.parse_args()
    print(install(args.root, args.data_home))


if __name__ == "__main__":
    main()
