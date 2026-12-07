from glob import glob

from setuptools import find_packages, setup

setup(
    name="thesis_controllers",
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/thesis_controllers"]),
        ("share/thesis_controllers", ["package.xml"]),
        ("share/thesis_controllers/config", glob("config/*")),
    ],
    package_data={"thesis_controllers": ["core/ORIGIN.json"]},
    install_requires=["setuptools", "numpy", "scipy", "osqp", "quadprog>=0.1.13,<0.2"],
    zip_safe=True,
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
    maintainer='Alexandre Beaudette',
    maintainer_email='a2beaude@uwaterloo.ca',
    description="Standalone thesis LQR and MPC implementations with AgileX integration.",
    license='Apache-2.0',
    entry_points={
        "console_scripts": [
            "thesis_lqr = thesis_controllers.node:lqr_main",
            "thesis_baseline_mpc = thesis_controllers.node:baseline_main",
            "thesis_new_mpc = thesis_controllers.node:new_main",
        ]
    },
)
