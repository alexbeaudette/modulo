from setuptools import setup

setup(name='agilex_safety', version='0.1.0', packages=['agilex_safety'],
      data_files=[('share/ament_index/resource_index/packages', ['resource/agilex_safety']),
                  ('share/agilex_safety', ['package.xml'])],
      install_requires=['setuptools'], zip_safe=True)
