# Vehicle profiles

Every robot in the app is defined by a saved JSON file under `config/vehicles/`. The app starts with no robot selected—**Start** stays disabled until a valid, supported profile is chosen.

The two included examples (`agilex_hunter_2.json` and `diff_drive_robot.json`) are ordinary profiles. Vehicle names and filenames never trigger special behaviour; you can copy, rename, or create new profiles without touching application code.

## Creating and editing profiles

```bash
./launch_vehicle_builder.sh
./launch.sh
```

1. Open **Vehicle Builder** (standalone or from the app's vehicle menu) to create a profile or edit an existing one.
2. Configure kinematics, axle count, body/wheel geometry, motion limits, base connection, and sensor mounts/connections.
3. Use **Save** or **Save as new…**, then select the profile in the app while stopped.

When you click **Start**, the supervisor freezes a snapshot of the profile under `log/gui_*/vehicle_profile.json` for the duration of the session. If you edit and save the profile while a session is running, a **Profile updated · Stop and Start to apply** notice appears (temporary session speed or steering-delay tweaks do not trigger this).

New profiles start with editable default dimensions and no connected hardware, sensors, hitch, or trailer.

## Appearance

**Vehicle Builder → Appearance** lets you customize visuals independently of motion parameters:
* Choose primitive geometry, load a saved preset from `config/appearances/`, change body/wheel colours, or import COLLADA (`.dae`) meshes.
* Imported meshes are automatically scaled to your profile's dimensions (use `X` forward, `Y` left, `Z` up, with `Z` as the wheel axle).
* Use **Load…** to import an appearance from a preset or another vehicle, and **Export…** to save a reusable preset. Each vehicle stores its own copy.

## Automatic motion parameters

For two-axle Ackermann vehicles, editing the profile in Vehicle Builder automatically propagates parameters across the stack—no robot-specific planner/controller YAML is needed:

| Profile setting | Applied to |
|---|---|
| Wheelbase | Hybrid A* turning radius, MPC/LQR bicycle model, simulator, and CAN odometry |
| Body/wheel dimensions, track, rear overhang, hitch | Planner footprint, localization, and obstacle self-filters |
| Steering angle and rate | Planner curvature/speed profile, controller limits, and simulated steering |
| Forward and reverse speeds | Separate directional caps in planner, controllers, simulator, and CAN commands |
| Acceleration | Planner acceleration/braking and controller acceleration constraints |
| Steering delay | Simulated actuator delay |
| Trailer wheelbase, body/wheel dimensions, hitch angle | Trailer simulator, V5/paired references, MPC/LQR, display, and self-filters |

Profile parameters override package/map defaults via `vehicle_profiles.parameter_overrides`. Search resolution, tracking tolerances, cost weights, and actuator time constants remain tuning parameters.

## Drivers and capabilities

Available operations are resolved from the profile's kinematics and registered driver adapters:

| Configuration | Supported operations |
|---|---|
| **Two-axle Ackermann** | Simulation with Hybrid A* and truck MPC/LQR |
| **Two-axle Ackermann + trailer** | Trailer simulation with V5 and trailer MPC/LQR; straight-line sim |
| **Ackermann + Hunter CAN adapter** | Robot autonomy with configured LiDAR/IMU adapters (RC for manual) |
| **Single-axle differential** | Differential simulation with geometric/A* planner and Pure Pursuit |
| **Differential + ESP32 serial adapter** | Robot manual driving, 2D SLAM, autonomy, sensor checks, and recording |
| **4WS, multi-axle Ackermann, differential trailers** | Profile & preview (runtime adapter required) |

* **Sensors:** Helios, Airy, and WT905 resolve through the shared sensor registry for all vehicle types. Setting a sensor to **Not connected** keeps its visual placement on the model without launching a driver.
* **ESP32 I/O:** Configure USB device, baud rate, gamepad mapping, RPM limit, wheel swap, and command/encoder signs under **I/O**. See [differential.md](differential.md) for details.

## Trailers

In **Vehicle Builder → Trailer**, enable **Configure a trailer** to set coupling-to-axle distance, overhangs, width, wheels, and max hitch angle (a rear hitch is automatically added under **Geometry**). Save, select the profile, and toggle **Trailer** on in the Session card to attach it.

* Trailer autonomy uses V5 with trailer MPC or LQR; trailer goals refer to the trailer rear axle.
* On a Hunter CAN base, the LiDAR hitch estimator supplies trailer feedback using the profile's geometry priors (requires a level, forward-facing LiDAR calibrated before driving).

## App workflow summary

* **Simulation:** Start → Initial pose → Engage → Set goal.
* **Robot (Autonomy):** Start → wait for required feedback → Initial pose → Engage → Set goal (hold ROS enable bumper on ESP32).
* **Robot (Manual):** Start → release both bumpers → hold manual enable bumper (ESP32).
* **Check sensors:** Runs the profile's resolved sensor drivers with motion inhibited.
* **Record rosbag → Make map:** Records mapping sensors and builds a map using the recording's saved profile snapshot.

## Extending the app

To add a new robot base or sensor:
1. Implement the protocol adapter under `src/vehicle/`.
2. Register its settings, node specs, feedback, and lifecycle requirements in `vehicle_runtime.py`.
3. Reuse existing sensor adapters and kinematics where possible—avoid manufacturer- or name-based branches in the GUI or supervisor.

Direct CLI launches always require `vehicle_profile:=/path/to/profile.json`. Internally, the ROS supervisor delegates command dispatch to `supervisor_commands.py`, readiness/watchdogs to `supervisor_feedback.py`, background tasks to `supervisor_jobs.py`, and edit detection to `profile_changes.py`.