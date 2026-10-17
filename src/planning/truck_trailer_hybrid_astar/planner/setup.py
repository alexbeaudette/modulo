from glob import glob

from setuptools import find_packages, setup

package_name = "planner"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.xml")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Electrans",
    maintainer_email="ben.schnapp@cplaneai.com",
    description="Truck/trailer reference planner for the truck-trailer MPC.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "planner = planner.planner_node:main",
            "straight_line_planner = planner.straight_line_planner:main",
            "v5_planner = planner.v5_planner:main",
            "v5_plan_offline = planner.v5_plan_offline:main",
        ],
    },
)
