# Robot run sequence

Run commands from this workspace. The app starts without a selected vehicle.

```bash
./launch.sh
```

1. Select a saved vehicle profile, or create one through **Vehicle Builder…**.
2. In the builder, check dimensions, limits, base I/O and sensor connections/mounts.
3. Save and select the profile while the session is stopped.
4. Choose Simulation, or choose Robot and an available operation. For an Ackermann
   trailer session, configure the trailer in Vehicle Builder, save and select the
   profile, then turn Trailer on.
5. For autonomy, select an existing reviewed map, Start, place Initial pose,
   wait for the profile's required feedback, Engage and Set goal.
6. Disengage to stop motion while observing; Stop to close the session.

For ESP32 manual driving, Start in **Robot / Manual driving**, release both
bumpers, then hold the manual enable bumper. For ESP32 autonomy, release both
bumpers after Engage and hold the ROS enable bumper. See
[differential driving](docs/differential.md) for the measured geometry and
physical/encoder sign settings.

**Check sensors** checks the selected profile with motion inhibited. **Rec**
records the run and its profile/runtime snapshots, without raw LiDAR. To make
a new map with configured LiDAR and IMU, use **Record rosbag → Stop → Make map**.
Differential recording uses manual gamepad driving. Sensor mounting comes from
the recording's saved profile; review the generated map before autonomy.

Builds choose software, not a robot:

```bash
./scripts/build.sh differential
./scripts/build.sh sim
```

Terminal simulation also requires an explicit profile:

```bash
./launch_terminals.sh sim vehicle_profile:="$PWD/config/vehicles/diff_drive_robot.json"
./launch_terminals.sh sim vehicle_profile:="$PWD/config/vehicles/agilex_hunter_2.json" trailer:=true
```

Use the app/session manager for supervised hardware operation. Device paths and
CAN interfaces belong to the selected profile and are edited in Vehicle Builder.
