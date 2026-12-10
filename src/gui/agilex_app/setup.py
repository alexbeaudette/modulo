from setuptools import find_packages, setup

package_name = "agilex_app"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    package_data={package_name: ["assets/*", "assets/fonts/*"]},
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer='Alexandre Beaudette',
    maintainer_email='a2beaude@uwaterloo.ca',
    description="modulo: profile controls, vehicle builder and a live map.",
    license='Apache-2.0',
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
)
