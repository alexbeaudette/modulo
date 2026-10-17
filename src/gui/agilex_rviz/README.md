# agilex_rviz

The AgileX panel for RViz, docked on the left of `agilex_bringup/rviz/agilex.rviz`.
Start it with `./scripts/gui.sh`; the README's [GUI section](../../../README.md#the-agilex-gui)
describes its use.

| Card | What it does |
|---|---|
| Header | **Rec** (bag of the run), **Logs** (session log folder), session state |
| Session | Simulation/Robot, trailer, map, planner, controller; Start, Engage/Disengage, Stop; required feedback |
| Vehicle | Speed, direction, chassis control mode, steering vs. command, hitch angle, planner status, command |
| Pose and goal | RViz's pose and goal tools, or an exact typed pose |
| View | Top/3D camera, follow the vehicle, layer toggles |

The panel is a thin client. Session commands go to the session manager
(`agilex_bringup/session_node.py`) on `/agilex/session/command`, and its
latched `/agilex/session/status` drives the controls, so the rules about which
planner and controller fit together, the motion watchdog and process
ownership all live in Python. The dashboard subscribes to the vehicle topics
directly; in an RViz started by `./scripts/launch_terminals.sh` it works without the manager and
the session controls are hidden.

The panel also applies a dark Fusion palette to the whole RViz window. It
builds against the Qt that `rviz_common` uses: Qt 5 on Humble, Qt 6 on newer
distributions.

| File | Contents |
|---|---|
| `src/agilex_panel.*` | Layout, ROS interfaces, refresh at 10 Hz |
| `src/widgets.*` | Toggle switch, centred gauge, status chips |
| `src/theme.*` | Colours, palette and stylesheet |
