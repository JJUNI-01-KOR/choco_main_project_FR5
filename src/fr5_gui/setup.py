from setuptools import setup

package_name = 'fr5_gui'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='choco',
    maintainer_email='todo@todo.com',
    description='FR5 pick and place control GUI (PyQt5)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'gui_node = fr5_gui.gui_node:main',
            'fake_task = fr5_gui.fake_task:main',
        ],
    },
)
