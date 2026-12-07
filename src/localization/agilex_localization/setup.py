from glob import glob

from setuptools import find_packages, setup

package_name = "agilex_localization"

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
    description="Wheel/IMU dead reckoning corrected by point-to-plane ICP against a point-cloud map.",
    license='Apache-2.0',
    entry_points={
        "console_scripts": [
            "localization = agilex_localization.localization_node:main",
            "map_cloud_publisher = agilex_localization.map_cloud_publisher:main",
            "slam_bridge = agilex_localization.slam_node:main",
        ],
    },
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
)
