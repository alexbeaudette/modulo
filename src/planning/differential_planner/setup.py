from setuptools import find_packages, setup

setup(
    name='differential_planner', version="0.1.0", packages=find_packages(),
    data_files=[("share/ament_index/resource_index/packages", ["resource/differential_planner"]),
                ("share/differential_planner", ["package.xml"])],
    install_requires=["setuptools"], zip_safe=True,
    maintainer="agilex_stack", maintainer_email="noreply@example.com",
    description="Profile-based differential robot planning and control.", license="Apache-2.0",
    entry_points={"console_scripts": ['differential_planner = differential_planner.node:main']},
)
