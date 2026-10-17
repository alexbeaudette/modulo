# Robot run sequence

Run these commands from the `agilex_stack` folder.
Mapping uses the robot's existing RC remote.

Everything below can be done in the app: run `./launch.sh` (first time:
`./scripts/setup.sh`) and choose **Robot**. Steps 2 to 4 are **Check sensors**,
**Record rosbag** and **Make map** in its **Sensors and mapping** card
(see [The AgileX app](README.md#the-agilex-app)). Driving to goals uses the
Start / Engage / Disengage / Stop sequence in
[The AgileX GUI](README.md#the-agilex-gui), which the app shares. The terminal
commands below do the same steps without the app.

## 1. Connect the laptop

- Plug in the CAN adapter and IMU USB.
- Connect LiDAR Ethernet. Use the laptop's configured LiDAR network address.
- Turn on the robot and its RC remote.

## 2. Check the sensors

```bash
./scripts/can_up.sh can0
./scripts/test_hardware.sh all
```

Wait for PASS for LiDAR, IMU and CAN. The test then stops its drivers.
PASS means messages arrive; it does not confirm calibration.

If the IMU port is different, use:

```bash
./scripts/test_hardware.sh all imu_port:=/dev/ttyUSB0
```

## 3. Record a mapping run

Choose a new name each time:

```bash
./scripts/map.sh record my_lab_run
```

Wait until the recording terminal says `Recording to ...`.
Stay still for the first second, then drive slowly around using the RC remote.
Press **Ctrl+C in the original terminal** when finished.

The recording finishes saving, sensors stop, and map generation starts
automatically. Wait for it to finish.

If needed, prefix the recording command with `IMU_PORT=/dev/ttyUSB0`.
Add `--trailer` if a trailer is attached.

## 4. Look at the map

```bash
./scripts/map.sh preview generated/my_lab_run
```

Check the walls, green floor and recorded path before using the map.
The bag is saved in `rosbags/my_lab_run/` and the map in
`maps/generated/my_lab_run/`.

The bag holds separate LiDAR, IMU and wheel-speed streams.
Map generation combines them afterward.

## Optional: record now, generate the map later

```bash
./scripts/launch_terminals.sh mapping
```

Drive with the RC remote. Ctrl+C in the original terminal finishes recording.
Use the bag folder printed by the recorder:

```bash
./scripts/map.sh create rosbags/<recording-folder> my_lab_map
./scripts/map.sh preview generated/my_lab_map
```

## Optional: PS4 or Xbox gamepad

This is a separate manual-driving module. Stop any mapping or robot session
before starting gamepad driving.

Plug the gamepad into USB. Check its inputs without the robot:

```bash
./scripts/gamepad.sh check
```

In another terminal:

```bash
source /opt/ros/lyrical/setup.bash
export ROS_DOMAIN_ID=25
ros2 topic echo /joy sensor_msgs/msg/Joy --qos-reliability best_effort
```

Check left stick up/down (axis 1), right stick left/right (axis 2),
L1/LB (button 9) and Options/Start (button 6). Indices start at zero.
Up and left should produce positive values. Stop both commands with Ctrl+C.
If the mapping differs, resolve it before driving.

With the robot connected and space to test:

```bash
./scripts/gamepad.sh drive
```

- Hold **L1 / LB** to drive.
- Left stick up/down controls forward/reverse, up to **0.3 m/s**.
- Right stick left/right steers.
- Release **L1 / LB** to stop.
- After an e-stop or RC takeover, release the e-stop/RC control and press
  **Options / Start** to request CAN control again.
- Ctrl+C stops the module.

Check steering direction, deadman release, disconnect stopping and e-stop
at low speed before a longer drive. Live gamepad driving is not yet validated.
This mode ignores autonomous controller commands and starts no sensors or
recorder. Use the RC mapping procedure above to make a map.

The gamepad module needs the `joy` package and built vehicle/bringup packages.
If missing, run `./scripts/install_deps.sh sim` and
`./scripts/build.sh sensors` once. For another gamepad, pass `device_id:=1`.
