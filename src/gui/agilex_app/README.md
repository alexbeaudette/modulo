# agilex_app

The AgileX app: the AgileX panel beside a top-down map, in Python without RViz.

```bash
./launch.sh
```

`launch.sh` runs the GUI session manager (`agilex_bringup/session_node.py --app`)
and this window, so the session behaves exactly as in `./scripts/gui.sh`: the
same commands, feedback watchdog, recording and logs, and closing the window
stops the session. Run alone (`python3 -m agilex_app`), the window shows the
vehicle and dashboard of a session started elsewhere.

In Robot mode the app adds a **Sensors and mapping** card, used with no
session running. **Check sensors** runs the manager's sensor check
(`scripts/test_hardware.sh`). **Record rosbag** records the sensors for a map
(`scripts/record_bag.sh`), with the view showing the live LiDAR around the
vehicle. **Make map** runs `scripts/map.sh create` on a recording.
**Terminals** opens `scripts/watch_logs.sh`: Terminator panes following each
part's log live.

| Module | Contents |
|---|---|
| `window.py` | Main window and entry point; the 30 Hz map and 10 Hz panel timers |
| `panel.py` | The AgileX panel, ported from `agilex_rviz` |
| `map_view.py` | Top-down map: lanelet areas and lines, map cloud raster, paths, markers, LiDAR, the vehicle model and goal preview, or the live LiDAR around the vehicle while recording; zoom, pan, pose and goal tools |
| `model.py` | agilex_description's URDF as filled outlines: boxes and cylinders from their dimensions, meshes from their convex hull, placed with TF |
| `ros.py` | One node in a background thread: subscriptions, TF, the session-command client, pose publishers |
| `theme.py`, `qt.py` | The shared dark theme; PySide6 or PyQt5 |

The vehicle is drawn from the same `/robot_description` and TF as RViz, so its
geometry, steering and hitch always match the model there. Wheels are drawn
through the body so the steering stays visible from above.
