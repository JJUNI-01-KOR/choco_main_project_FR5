# GUI 손 조작 시험 (12/02). "홈으로" 버튼이 부르는 task_manager.go_home, "그리퍼 열기" 버튼이 부르는 open_gripper.
import os
import sys

import pytest

pytest.importorskip('rclpy')        # task_manager 는 ROS 노드 파일이라 rclpy 가 있어야 불러올 수 있다
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.points import Points    # noqa: E402
from fr5_task.robot_io import RobotIO    # noqa: E402
from fr5_task.task_manager import go_home, open_gripper    # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')


def make(z):
    lines = []
    pts = Points(POINTS)
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    robot._sim_pose = [-200.0, -550.0, z, 0.0, 0.0, 90.0]
    return robot, pts, lines


# 낮게 서 있으면(상자 안) 먼저 제자리에서 곧게 올라간 뒤 홈으로 간다.
def test_low_pose_lifts_straight_up_before_home():
    robot, pts, lines = make(z=5.0)
    go_home(robot, pts)
    safe_z = float(pts['Z_TRAY_PICK']) + float(pts.get('CARRY_OFFSET', 150))
    assert robot._sim_pose[:3] == [-200.0, -550.0, safe_z]      # x, y 는 그대로, z 만 올라감
    lift = next(i for i, line in enumerate(lines) if '홈 전 상승' in line)
    home = next(i for i, line in enumerate(lines) if 'P_HOME' in line)
    assert lift < home


# 이미 높이 있으면 올라가는 동작 없이 바로 홈으로 간다.
def test_high_pose_goes_home_directly():
    robot, pts, lines = make(z=400.0)
    go_home(robot, pts)
    assert not any('홈 전 상승' in line for line in lines)
    assert any('P_HOME' in line for line in lines)


# 그리퍼 열기: 끝까지(100 %) 열고, 탑에 놓을 때와 같은 느린 속도를 쓴다. 로봇은 움직이지 않는다.
def test_open_gripper_opens_fully_and_slowly_without_moving():
    robot, pts, lines = make(z=5.0)
    robot._sim_grip = 57.0
    open_gripper(robot, pts)
    assert robot._sim_grip == 100.0
    assert robot._sim_pose[:3] == [-200.0, -550.0, 5.0]
    assert any(f"speed {pts.get('PLACE_OPEN_SPEED_PCT', 10)}" in line for line in lines)
