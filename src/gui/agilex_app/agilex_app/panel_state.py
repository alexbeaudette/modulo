"""Display names and session-state values shared by panel components."""
MOVING_SPEED = 0.02   # [m/s]
# agilex_msgs/SessionStatus states
IDLE, STARTING, OBSERVING, ENGAGED, STOPPING, CHECKING, RECORDING, MAPPING = range(8)
STATE_NAMES = ("Idle", "Starting…", "Observing", "Engaged", "Stopping…", "Checking…", "Recording", "Mapping…")
STATE_TONES = ("", "accent", "accent", "good", "warn", "accent", "bad", "accent")
SENSOR_TONES = ("", "accent", "good", "bad")   # SENSOR_UNKNOWN, _WAITING, _OK, _FAILED
SENSOR_TIPS = ("Not checked", "Waiting for data", "Sending data", "No data")
CONTROL_MODES = {1: ("Autonomous", "good"), 2: ("Steer only", "warn"), 3: ("Speed only", "warn"),
                 4: ("Manual", "warn"), 5: ("Disengaged", ""), 6: ("Not ready", "bad")}
