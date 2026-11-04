# RoboSense Airy driver

The standalone Python decoder and UDP receiver are imported from the working
`diff_drive_robot/ROS2_ws-main/src/airy_lidar` package. This copy removes its
separate Tk dashboard; status and live clouds belong in the driving app.
Attribution and the referenced decoder design's license remain in
[NOTICE-rslidar-sdk](NOTICE-rslidar-sdk).

The decoder supports 48/96-channel modes and single/dual returns. Valid DIFOP
calibration must arrive before point clouds can be produced. The node publishes
`PointCloud2` with float32 `x`, `y`, `z`, `intensity` using the host clock.

Build with `./scripts/build.sh manual`. In Vehicle Builder, add an Airy sensor,
select the **RoboSense Airy** adapter, and configure its connection and mounting.
The shared runtime launches it and uses the saved frame name in both the driver
and URDF. It reuses the app's `/rslidar_points` input.

Default network settings: sensor `192.168.1.200`, MSOP port `6699`, DIFOP port
`7788`. Configure the computer's Ethernet interface on that subnet, for example
`192.168.1.102/24`. The receiver binds all local interfaces and filters by sensor
IP. Both ports are editable in the builder.

For independent diagnostics after sourcing the ROS/workspace overlay:

```bash
ros2 run airy_lidar airy_lidar_node --ros-args \
  -p sensor_ip:=192.168.1.200 -p msop_port:=6699 -p difop_port:=7788 \
  -p frame_id:=airy_link -p topic:=/rslidar_points
```

The app's Check sensors action verifies cloud arrival; protocol calibration
and physical mounting still determine the cloud's accuracy.

Cloud coordinates are the native decoder coordinates. A forward-facing Airy
can require substantial roll/pitch/yaw in its profile; zero rotation means its
coordinate axes already match `base_link`, not merely that the dome faces
forward. Inspect floor and wall alignment in the robot frame before mapping.
