from glob import glob

from setuptools import find_packages, setup

package_name = "agilex_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.py")),
        (f"share/{package_name}/config", glob("config/*.yaml") + glob("config/*.json")),
        (f"share/{package_name}/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
    maintainer='Alexandre Beaudette',
    maintainer_email='a2beaude@uwaterloo.ca',
    description="Launch, transforms, RViz setup and the GUI session manager for the AgileX stack.",
    license='Apache-2.0',
    entry_points={
        "console_scripts": [
            "viz = agilex_bringup.viz_node:main",
            "pedestrian_supervisor = agilex_bringup.pedestrian_node:main",
        ],
    },
)
