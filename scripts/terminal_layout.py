"""Write a private Terminator JSON layout with one labeled grid of panes."""
import json
from pathlib import Path
import shlex
import sys


def layout(session, names):
    columns = 2 if len(names) <= 6 else 3
    panes = [{"title": name, "command": shlex.join([
        "bash", str(Path(session) / f"{name}.command.sh")])} for name in names]
    rows = [{"children": panes[i:i + columns]} for i in range(0, len(panes), columns)]
    return {"layout": {"vertical": True, "modulo": rows}}


if __name__ == "__main__":
    session = Path(sys.argv[1])
    (session / "layout.json").write_text(json.dumps(layout(session, sys.argv[2:])))
