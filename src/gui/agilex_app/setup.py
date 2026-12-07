from setuptools import find_packages, setup

package_name = "agilex_app"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer='Alexandre Beaudette',
    maintainer_email='a2beaude@uwaterloo.ca',
    description="The AgileX app: the AgileX panel beside a top-down map, without RViz.",
    license='Apache-2.0',
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
)
