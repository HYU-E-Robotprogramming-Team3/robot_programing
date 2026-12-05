from setuptools import find_packages, setup

package_name = 'twolink_kinematics'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ros',
    maintainer_email='ros@todo.todo',
    description='Arm geometry, kinematics and marker tracking node for the twolink robot',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'tracking_node = twolink_kinematics.tracking_node:main',
            'scan_node = twolink_kinematics.scan_node:main',
        ],
    },
)
