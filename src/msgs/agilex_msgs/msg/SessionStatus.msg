# GUI session state, latched on /agilex/session/status by the session manager.

uint8 IDLE = 0        # nothing running; the configuration can change
uint8 STARTING = 1
uint8 OBSERVING = 2   # vehicle or simulator, localization and display; motion disabled
uint8 ENGAGED = 3     # planner and controller running
uint8 STOPPING = 4

builtin_interfaces/Time stamp
uint8 state
string message                # result of the last command, or the reason motion stopped

# Configuration of the current (or next) session
string mode                   # simulation | robot
bool trailer
string map
string planner
string controller
string can_interface
string imu_port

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
