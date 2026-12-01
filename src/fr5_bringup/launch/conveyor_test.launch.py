from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0'),
        Node(package='fr5_conveyor', executable='conveyor_node', output='screen',
             parameters=[{'port': LaunchConfiguration('port')}]),
    ])
