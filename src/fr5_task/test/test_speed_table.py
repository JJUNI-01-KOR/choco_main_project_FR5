# 구간별 속도(points.yaml 의 VEL_*)가 컨베이어·글자 스캔·마커 이동에도 쓰이는지 (12/1). 로봇은 dry_run.
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.conv_arrange import ConvArrange          # noqa: E402
from fr5_task.letter_pick import LetterPick            # noqa: E402
from fr5_task.marker_gate import MarkerGate            # noqa: E402
from fr5_task.points import Points                     # noqa: E402
from fr5_task.robot_io import RobotIO                  # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')
# 값이 서로 달라야 어느 설정을 썼는지 알 수 있다
TABLE = {'VEL_APPROACH': 41, 'VEL_PICK_DOWN': 11, 'VEL_LIFT': 31, 'VEL_CARRY': 71, 'VEL_PLACE_DOWN': 12,
         'VEL_PLACE_UP': 32, 'VEL_RETURN': 72}


def make(cap=None):
    pts = Points(POINTS)
    pts._flat.update(TABLE)
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    if cap:
        robot.vel_cap = cap
    return pts, robot, lines


def speeds(lines):
    """[(이름, 속도)] - dry_run 이동 로그에서."""
    found = (re.match(r'\[dry_run\] (.+?): (?:IK-MoveJ )?[JP]\[[^\]]*\] vel ([\d.]+)', line) for line in lines)
    return [(m.group(1), float(m.group(2))) for m in found if m]


def conveyor(robot, pts):
    return ConvArrange(robot, pts, wait_arrived=lambda timeout: True, log=lambda *_: None)


def test_conveyor_to_stack_uses_the_speed_table():
    pts, robot, lines = make()
    assert conveyor(robot, pts).pick_and_stack(1).ok
    assert speeds(lines) == [
        ('P_CONV_END_WAIT', 71), ('P_CONV_PICKUP', 41), ('P_CONV_END_PICK', 11), ('P_CONV_PICKUP (들기)', 31),
        ('P_STACK2_VIA', 71), ('P_STACK2_PICKUP', 71), ('P_STACK2 1층', 12), ('P_STACK2_PICKUP (후퇴)', 32),
        ('P_SCAN_BOX2_0', 72)]


def test_conveyor_to_box_uses_the_speed_table():
    pts, robot, lines = make()
    conveyor(robot, pts)._drop_in_box()
    assert [v for _, v in speeds(lines)] == [71, 71, 12, 32]


def test_slow_test_run_still_caps_conveyor_speeds():
    pts, robot, lines = make(cap=10)
    conveyor(robot, pts).pick_and_stack(1)
    assert max(v for _, v in speeds(lines)) == 10


def test_going_to_box_scan_pose_uses_return_speed():
    pts, robot, lines = make()
    pts._flat.update(BOX1_CAM_A=[[-1.0, 0.0], [0.0, 1.0]], BOX1_CAM_T=[0.0, 0.0])
    LetterPick(robot, pts, lambda: [], log=lines.append).scan()
    assert MarkerGate(robot, pts, lambda: {1}, log=lines.append).go(1)
    assert [v for name, v in speeds(lines) if name == 'P_SCAN_BOX1_0'] == [72, 72]


# vel_move 로 느리게 시험할 때 스캔 자세 이동이 제한을 넘으면 안 된다
def test_slow_test_run_still_caps_scan_pose_moves():
    pts, robot, lines = make(cap=15)
    robot.vel_move = 15
    pts._flat.update(BOX1_CAM_A=[[-1.0, 0.0], [0.0, 1.0]], BOX1_CAM_T=[0.0, 0.0])
    LetterPick(robot, pts, lambda: [], log=lines.append).scan()
    assert MarkerGate(robot, pts, lambda: {1}, log=lines.append).go(1)
    assert max(v for _, v in speeds(lines)) == 15


def test_put_back_goes_up_at_place_up_speed():
    pts, robot, lines = make()
    pick = LetterPick(robot, pts, lambda: [], log=lines.append)
    pick.pick = lambda needed: type('R', (), {'ok': True, 'x': 0.0, 'y': 0.0, 'final_rz': 0.0, 'regrasped': False})()
    pick.pick_and_put_back({'E': 1})
    assert speeds(lines)[-1] == ('위로', 32)
