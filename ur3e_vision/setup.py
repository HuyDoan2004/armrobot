from setuptools import setup
from glob import glob
import os

package_name = 'ur3e_vision'
setup(
    name=package_name,
    version='0.1.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='azusa',
    maintainer_email='azusa@localhost',
    description='UR3 camera-frame object detection with NanoOWL NanoSAM and aligned RealSense RGB-D',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'detector = ur3e_vision.detector_node:main',
        ],
    },
)
