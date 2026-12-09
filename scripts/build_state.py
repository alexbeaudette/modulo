"""Keep the shared ROS build/install directories consistent with the checkout."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def checkout(root):
    if not (root / ".git").exists():
        return "source archive"
    branch = subprocess.run(
        ["git", "-C", str(root), "symbolic-ref", "--quiet", "HEAD"],
        capture_output=True, text=True,
    )
    if branch.returncode == 0:
        return branch.stdout.strip()
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"], text=True,
    ).strip()


def read_state(path):
    try:
        state = json.loads(path.read_text())
        return state if isinstance(state, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def write_state(path, context, ready):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"version": 1, "checkout": context, "ready": ready}) + "\n")
    temporary.replace(path)


def prune_links(roots):
    count = 0
    for root in roots:
        for directory, directories, files in os.walk(root, followlinks=False):
            for name in directories + files:
                path = Path(directory) / name
                if path.is_symlink() and not path.exists():
                    path.unlink()
                    count += 1
    if count:
        print(f"Removed {count} broken generated symlinks.", flush=True)


def manage(action, root, distro):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", distro):
        raise ValueError("Invalid ROS distribution name")
    roots = [root / name / distro for name in ("build", "install")]
    # Never follow a redirected output directory when removing generated files.
    for path in roots:
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError(f"Refusing to manage symlinked output directory: {path}")
    path = roots[0] / ".agilex-build-state.json"
    context = checkout(root)
    state = read_state(path)
    matches = state.get("version") == 1 and state.get("checkout") == context
    rebuild = f"Run: {root}/scripts/build.sh all"
    if action == "prepare":
        if not matches:
            previous = state.get("checkout", "an untracked checkout")
            print(f"Resetting generated build/install output for {distro}: {previous} -> {context}",
                  flush=True)
            for directory in roots:
                if directory.exists():
                    shutil.rmtree(directory)
        prune_links(roots)
        write_state(path, context, ready=False)
    elif action == "finish":
        if not matches:
            raise RuntimeError(f"Checkout changed during the build. {rebuild}")
        write_state(path, context, ready=True)
    elif not matches or state.get("ready") is not True:
        raise RuntimeError(f"Build output is missing, unfinished, or from another branch ({context}). {rebuild}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "finish", "check"))
    parser.add_argument("root", type=Path)
    parser.add_argument("distro")
    args = parser.parse_args()
    try:
        manage(args.action, args.root.resolve(), args.distro)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
