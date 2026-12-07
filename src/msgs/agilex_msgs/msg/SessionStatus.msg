# GUI session state, latched on /agilex/session/status by the session manager.

uint8 IDLE = 0        # nothing running; the configuration can change
uint8 STARTING = 1
uint8 OBSERVING = 2   # vehicle or simulator, localization and display; motion disabled
uint8 ENGAGED = 3     # planner and controller running
uint8 STOPPING = 4
uint8 CHECKING = 5    # checking the robot's sensors (scripts/test_hardware.sh)
uint8 RECORDING = 6   # recording the robot's sensors (as ./launch.sh mapping); motion disabled
uint8 MAPPING = 7     # making a map from a recording (scripts/map.sh create)

builtin_interfaces/Time stamp
uint8 state
string message                # result of the last command, or the reason motion stopped

# Configuration of the current (or next) session
string vehicle_profile        # selected profile JSON path; empty means no vehicle selected
bool profile_changed          # saved edits differ from the source captured at Start
string profile_change_message # advisory; the running session keeps its frozen snapshot
string operation              # autonomy | manual
string[] operations           # operations implemented for the selected vehicle/mode
string runtime_problem        # unsupported configuration; package/device checks follow at Start
string mapping_problem        # empty when the selected vehicle supports mapping
string mode                   # simulation | robot
bool trailer
string map
string planner
string controller
string can_interface
string imu_port
float64 steer_delay_s 0.09 # selected simulation steering dead time, seconds
float64 max_speed_mps      # selected autonomous forward speed limit, metres/second

# Choices valid for this mode and trailer setting
string[] maps
string[] planners
string[] planner_labels
string[] controllers
string[] controller_labels

# Feedback the motion watchdog requires; ENGAGE is accepted when ready
string[] feedback
bool[] feedback_fresh
bool ready

bool recording
string recording_path
string log_dir

# The robot's sensors: live while they run, otherwise the last check
uint8 SENSOR_UNKNOWN = 0
uint8 SENSOR_WAITING = 1      # being checked, or started and not heard from yet
uint8 SENSOR_OK = 2
uint8 SENSOR_FAILED = 3
string[] sensors              # LiDAR, IMU, CAN
uint8[] sensor_states
string[] bags                 # recordings under rosbags/ a map can be made from, newest first
