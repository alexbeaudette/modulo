"""Supervisor timing and graph names shared by its components."""
STATUS_PERIOD_S = 0.25
STALE_AFTER_S = 0.5
ENGAGE_GRACE_S = 2.0
CAN_START_TIMEOUT_S = 10.0
FEEDBACK_RECOVERY_S = 1.0  # stopped while a brief LiDAR/hitch interruption recovers
FILES_PERIOD_S = 5.0   # rescan maps/ and rosbags/
GRAPH_SETTLE_S = 5.0   # stopped nodes can stay in the ROS graph this long
PLANNER_STATUS = ("/planner/status", "/planning/hybrid_astar/status", "/planning/differential/status")
# Nodes of a session this manager did not start (another GUI or ./launch_terminals.sh).
FOREIGN_NODES = {"hunter_can", "agilex_sim", "planner", "localization", "truck_mpc",
                 "truck_trailer_mpc", "truck_lqr", "truck_trailer_lqr", "agilex_viz",
                 "vehicle_serial", "vehicle_control", "gamepad", "vehicle_lidar", "vehicle_imu",
                 "differential_state", "differential_controller"}
