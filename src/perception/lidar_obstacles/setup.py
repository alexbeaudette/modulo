from glob import glob

from setuptools import find_packages, setup

package_name = "lidar_obstacles"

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
    maintainer='Alexandre Beaudette',
    maintainer_email='a2beaude@uwaterloo.ca',
    description="LiDAR points around the rig that are not the floor, the truck or the trailer.",
    license='Apache-2.0',
    entry_points={
        "console_scripts": [
            "lidar_obstacles = lidar_obstacles.node:main",
        ],
    },
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
)
