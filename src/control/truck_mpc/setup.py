from glob import glob

from setuptools import find_packages, setup

package_name = "truck_mpc"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="agilex_stack",
    maintainer_email="noreply@example.com",
    description="Truck rear-axle MPC with a ROS 2 signed-velocity adapter.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "truck_mpc = truck_mpc.node:main",
        ],
    },
)
