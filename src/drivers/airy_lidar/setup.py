from setuptools import find_packages, setup

package_name = "airy_lidar"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.md", "NOTICE-rslidar-sdk"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ROS 2 workspace maintainer",
    maintainer_email="maintainer@example.com",
    description="Standalone Python ROS 2 driver for RoboSense Airy.",
    license="BSD-3-Clause",
    entry_points={"console_scripts": ["airy_lidar_node = airy_lidar.driver:main"]},
)
