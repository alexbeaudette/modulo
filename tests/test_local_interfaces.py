"""Native interface contracts and dependency closure."""
from pathlib import Path
import xml.etree.ElementTree as ET

from rosidl_runtime_py.utilities import get_message


ROOT = Path(__file__).resolve().parents[1]


def test_custom_interfaces_belong_to_one_local_package():
    names = ("Control", "Lateral", "Longitudinal", "Trajectory", "TrajectoryPoint",
             "VelocityReport", "SteeringReport", "ControlModeReport", "TrailerState", "WheelRpm")
    for name in names:
        message = get_message(f"agilex_msgs/msg/{name}")
        assert message.__module__.startswith("agilex_msgs.msg.")
    assert sorted(p.name for p in (ROOT / "src/msgs").iterdir() if p.is_dir()) == ["agilex_msgs"]


def test_interface_package_depends_only_on_standard_ros_interfaces():
    package = ET.parse(ROOT / "src/msgs/agilex_msgs/package.xml").getroot()
    assert {node.text for node in package.findall("depend")} == {
        "builtin_interfaces", "geometry_msgs", "std_msgs"}


def test_nested_command_and_trajectory_types_are_local():
    from agilex_msgs.msg import Control, Trajectory, TrajectoryPoint
    command = Control()
    assert command.lateral.__class__.__module__.startswith("agilex_msgs.")
    assert command.longitudinal.__class__.__module__.startswith("agilex_msgs.")
    trajectory = Trajectory()
    trajectory.points = [TrajectoryPoint()]
    assert trajectory.points[0].__class__.__module__.startswith("agilex_msgs.")
