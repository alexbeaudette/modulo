from glob import glob
from setuptools import find_packages, setup

package_name = "truck_trailer_mpc"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
        (f"share/{package_name}/launch", glob("launch/*.xml")),
        # The vendored controller YAML (default/controller/vehicle). Without
        # these installed, load_controller_config() cannot find its default
        # and the node dies at startup with FileNotFoundError.
        (
            f"share/{package_name}/controller_config",
            glob("config/core/*.yaml"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer='Alexandre Beaudette',
    maintainer_email='a2beaude@uwaterloo.ca',
    description="ROS 2 adapter for the Python truck-trailer MPC controller.",
    license='Apache-2.0',
    entry_points={
        "console_scripts": [
            "truck_trailer_mpc = truck_trailer_mpc.node:main",
            "truck_trailer_mpc_debug_plotter = truck_trailer_mpc.debug_plotter:main",
        ],
    },
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
)
