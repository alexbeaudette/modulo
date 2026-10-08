from glob import glob
from setuptools import find_packages, setup

package_name = "four_state_mpc_controller"
controller_package_dir = "Four_State_MPC/src"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]) + find_packages(where=controller_package_dir),
    package_dir={"four_state_mpc": f"{controller_package_dir}/four_state_mpc"},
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
            glob(f"{controller_package_dir}/../configs/*.yaml"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="TODO",
    maintainer_email="TODO@example.com",
    description="ROS 2 adapter for the Python four-state MPC controller.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "four_state_mpc_controller = four_state_mpc_controller.node:main",
            "four_state_mpc_debug_plotter = four_state_mpc_controller.debug_plotter:main",
            "four_state_mpc_sim_command_adapter = four_state_mpc_controller.sim_command_adapter:main",
        ],
    },
)
