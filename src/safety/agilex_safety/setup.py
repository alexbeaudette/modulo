from setuptools import setup

setup(name='agilex_safety', version='0.1.0', packages=['agilex_safety'],
      data_files=[('share/ament_index/resource_index/packages', ['resource/agilex_safety']),
                  ('share/agilex_safety', ['package.xml'])],
      install_requires=['setuptools'], zip_safe=True,
    maintainer='Alexandre Beaudette',
    maintainer_email='a2beaude@uwaterloo.ca',
    author='Alexandre Beaudette',
    author_email='a2beaude@uwaterloo.ca',
    license='Apache-2.0',
)
