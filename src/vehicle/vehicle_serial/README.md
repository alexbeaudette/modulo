# ESP32 differential base

The newline-JSON transport and joystick mapping come from the working
`diff_drive_robot/ROS2_ws-main/src/vehicle_serial` package. This workspace owns
its source and local interfaces; no sibling workspace or prebuilt overlay is
required. Extra desktop dashboards and duplicate launchers are omitted.

## Run through the app

```bash
./scripts/build.sh manual
./launch.sh
```

Select **Diff drive robot** in the vehicle menu. It selects **Robot / Manual
driving**. Open **Vehicle Builder… → I/O** to set the serial device (initially
`/dev/ttyACM0`), baud rate, joystick mapping and RPM ceiling. Prefer a stable
`/dev/serial/by-id/...` path. Save, then **Start**. Release both bumpers and
hold the manual enable bumper to drive. **Stop** inhibits commands before
stopping processes and explicitly sends a final zero command before closing USB.

The preset's geometry is an unmeasured template. Manual control uses its
**I/O RPM ceiling**, initially 150 RPM, independently of the physical speed
limits used by the metric motion adapter. The manual adapter displays actual
wheel positions and requested RPM, without synthesizing steering or odometry.
The separate `differential_drive` package supplies measured wheel odometry for
autonomous sessions; [differential driving](../../../docs/differential.md)
describes its estimates, calibration settings, simulator and Pure Pursuit.

## Controls

Use the **left stick**: up/down drives forward/reverse, and left/right turns.
Center up/down to spin in place, or combine both axes to turn while driving.
Keep the manual enable bumper held for both driving and turning.

Defaults are throttle axis 1 inverted, turn axis 0,
8% deadzone, manual enable button 4 (left bumper), ROS enable button 5 (right
bumper), raise button 3 (Y), lower button 0 (A). Button ordering can differ by
controller; inspect `/joy` and edit the profile. **Vehicle Builder… → I/O**
exposes **Turn axis** and **Invert turn**; profiles saved with turn axis 3
can switch to 0 for left-stick turning. Stop and Start the session after saving
to apply a mapping change. Both or neither bumper gives
zero speed. Simultaneous raise/lower requests turn both relays off.

The source selector publishes `/vehicle/command_json` (`std_msgs/String`).
The bridge is the only serial writer. It adds an incrementing 32-bit sequence
and sends at 10 Hz, with a 300 ms command timeout. The wire format remains:

```json
{"LEFT":0.0,"RIGHT":0.0,"up":0,"down":0,"sequence":1}
```

As documented by the original stack, firmware maps `LEFT` to the right motor
and the negative of `RIGHT` to the left motor. These are protocol labels;
the imported manual mixing is preserved. Firmware clamps at 250 RPM and has
its own documented 500 ms watchdog. The host enforces the profile's lower
RPM ceiling and relay interlock at its final transport boundary too.

`/vehicle/status_json` retains feedback `sequence`, `LEFT_Feedback` and
`RIGHT_Feedback` (positions in centimetres), `motor_ok`, `position_ok`, `up`
and `down`. Wheel samples alternate; one position may be older than the
other. They must not be treated as synchronous velocity measurements.

The bridge accepts finite, typed feedback matching a recently transmitted,
progressing sequence. `/vehicle/status/base_ready` means the USB link has
fresh valid replies and a live command selector. Missing feedback for 500 ms
or commands for 300 ms inhibits motion and resets the enable latch.
Reconnecting USB clears old commands.

`motor_ok` and `position_ok` remain diagnostic reports, as in the working
manual stack. They do not gate manual commands. Adding that prerequisite in
the initial integration blocked controller input when the ESP32 replied with
both flags false. Neither the original bridge nor its selector uses the flags
as an interlock; their exact firmware semantics are undocumented here. This
workspace does not contain the referenced `ESP_dev` firmware source.

`/vehicle/status/base_diagnostic` distinguishes an open USB device, current
ESP32 replies, timeouts and command-selector freshness. Current replies include
the raw firmware flags; they remain visible under **Base status** in the app
and in the logs/recording. A successful **Check sensors** establishes live
communication, not motor functionality or valid wheel calibration.

`/vehicle/status/command_sent` echoes the exact JSON and sequence only after
a complete USB write. Match its sequence to `/vehicle/status_json` to check
whether a requested RPM passed the transport gate and received an ESP32 reply.
This confirms communication, not that the motor controller applied the request.

If nonzero requests receive matching replies but the robot stays still and both
firmware flags remain false, check controller power and status first. Stopping
the session and restarting the ESP32 after the motor controllers are powered
can recover initialization. A USB serial reconnect alone is not a confirmed
chip reset. Restart the session and verify both flags and actual movement.

## Permissions and timeouts

Every base-driver launch resets the ESP32 application through DTR/RTS, waits
one second for startup, and reopens USB before sending commands. Power the
motor controllers before Start so firmware can initialize them during boot.
USB reconnects within a running driver do not repeat the explicit reset.
The reset does not enter the bootloader or flash firmware. The ROS parameter
`reset_on_start:=false` disables it for pseudo-terminal emulators or devices
without reset-line support. Reset failures keep the transport unavailable.

Manual and autonomous permissions are distinct manager heartbeats:
`/vehicle/manual_inhibit` and `/vehicle/auto_inhibit` (`std_msgs/Bool`, transient
local). A missing or older-than-300-ms heartbeat inhibits that input.
The manual adapter permits manual input after Start and keeps autonomous
input inhibited. Holding the right bumper cannot bypass that restriction.

The selector independently requires fresh base communication and joystick input
(250 ms). Startup, communication recovery, heartbeat loss, and conflicting
bumpers require releasing both bumpers before enabling motion again.
An inhibited autonomous input also discards cached ROS commands.

The typed RPM input is `/vehicle/rpm_command` (`agilex_msgs/msg/WheelRpm`,
`left_rpm`, `right_rpm`), with a 300 ms timeout. These are physical left/right,
forward-positive RPM. The selector's configurable swap/command signs translate
them to the ESP32 wire labels; manual stick mixing is unchanged. Autonomous
sessions permit this input after Engage while the ROS bumper is held.
Standalone diagnostics can
explicitly set `require_session:=false`; the app always requires its heartbeat.

## Verification

`tests/test_serial_control.py` checks input selection, limits and stopping.
`tests/test_serial_bridge.py` exercises the ROS nodes through a pseudo-terminal
ESP32 emulator, including false firmware flags, heartbeat/joystick loss,
missing/invalid/replayed feedback, recovery and final shutdown:

```bash
source /opt/ros/lyrical/setup.bash
source install/lyrical/local_setup.bash
RUN_ROS_INTEGRATION=1 ROS_DOMAIN_ID=88 python3 -m pytest -q tests/test_serial_bridge.py
```

These checks use no robot hardware. Physical directions, bumper mapping,
relay behavior and stopping still need verification on the actual robot.
