from glob import glob

from setuptools import find_packages, setup

package_name = "truck_trailer_lqr"
setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.xml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
    maintainer='Alexandre Beaudette',
    maintainer_email='a2beaude@uwaterloo.ca',
    description="Rear-hitch truck-trailer speed/steering LQR for AgileX.",
    license='Apache-2.0',
    entry_points={
        "console_scripts": ["truck_trailer_lqr = truck_trailer_lqr.node:main"]
    },
)
