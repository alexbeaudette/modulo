from setuptools import find_packages, setup

package_name = "vehicle_serial"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.md"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ROS 2 workspace maintainer",
    maintainer_email="maintainer@example.com",
    description="ESP32 differential base transport and command arbitration.",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "vehicle_serial_node = vehicle_serial.vehicle_serial_node:main",
        "vehicle_joy_node = vehicle_serial.vehicle_joy_node:main",
    ]},
)
