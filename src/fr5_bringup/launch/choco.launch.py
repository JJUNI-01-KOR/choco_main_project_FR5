# 전체 실행: 컨베이어 + 주문 상태 머신(task_manager) + GUI (김찬중, 12/01)
#   ros2 launch fr5_bringup choco.launch.py
#   ros2 launch fr5_bringup choco.launch.py vel_move:=30.0 gui:=false
# task_manager 는 글자 모델·밀기 정책(torch) 때문에 가상환경 파이썬으로 켠다.
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

HOME = os.path.expanduser('~')


def generate_launch_description():
    models = LaunchConfiguration('models')
    sdk = os.path.join(HOME, 'fairino_course')      # Fairino SDK 위치
    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0', description='아두이노 시리얼 포트'),
        DeclareLaunchArgument('models', default_value=os.path.join(HOME, 'choco_ws', 'models'), description='모델 폴더'),
        DeclareLaunchArgument('venv_python', default_value=os.path.join(HOME, 'venvs', 'choco_yolo', 'bin', 'python'),
                              description='torch 가 든 가상환경 파이썬'),
        DeclareLaunchArgument('vel_move', default_value='15.0', description='이동 속도 상한 [%]. 0.0 이면 points.yaml 값'),
        DeclareLaunchArgument('gui', default_value='true', description='GUI 를 같이 켤지'),
        SetEnvironmentVariable('PYTHONPATH', os.pathsep.join(p for p in (os.environ.get('PYTHONPATH', ''), sdk) if p)),

        Node(package='fr5_conveyor', executable='conveyor_node', output='screen',
             parameters=[{'port': LaunchConfiguration('port')}]),
        Node(package='fr5_task', executable='task_manager', output='screen', emulate_tty=True,
             prefix=[LaunchConfiguration('venv_python')],
             parameters=[{
                 'vel_move': ParameterValue(LaunchConfiguration('vel_move'), value_type=float),
                 'letter_model': PathJoinSubstitution([models, 'letter_obb.pt']),
                 'orient_model': PathJoinSubstitution([models, 'orient.pt']),
                 'push_model': PathJoinSubstitution([models, 'push_policy.pt']),
             }]),
        Node(package='fr5_gui', executable='gui_node', output='screen',
             condition=IfCondition(LaunchConfiguration('gui'))),
    ])
