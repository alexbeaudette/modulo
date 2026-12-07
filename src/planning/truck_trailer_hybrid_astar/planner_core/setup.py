from setuptools import find_packages, setup

package_name = "planner_core"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "VENDORED.md"]),
    ],
    install_requires=["numpy", "pyyaml", "scipy", "setuptools"],
    zip_safe=True,
    maintainer="Ben Schnapp",
    maintainer_email="ben.schnapp@cplaneai.com",
    description="Vendored ROS-independent truck-trailer planning core (V5 yard planner).",
    license="Apache-2.0",
)
