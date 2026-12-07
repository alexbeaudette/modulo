from glob import glob

from setuptools import find_packages, setup

setup(
    name="truck_lqr",
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/truck_lqr"]),
        ("share/truck_lqr", ["package.xml"]),
        ("share/truck_lqr/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "numpy", "scipy"],
    zip_safe=True,
    maintainer='Alexandre Beaudette',
    maintainer_email='a2beaude@uwaterloo.ca',
    description="Two-input truck LQR and common ROS reference execution.",
    license='Apache-2.0',
    entry_points={"console_scripts": ["truck_lqr = truck_lqr.node:main"]},
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
)
