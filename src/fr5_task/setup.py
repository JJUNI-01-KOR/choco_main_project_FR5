from glob import glob
from setuptools import setup

package_name = 'fr5_task'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='choco',
    maintainer_email='todo@todo.com',
    description='State machine and FR5 SDK access (the only package that moves the robot)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'stack_test = fr5_task.stack_test:main',
            'return_test = fr5_task.return_test:main',
            'supply_test = fr5_task.supply_test:main',
            'task_manager = fr5_task.task_manager:main',
        ],
    },
)
