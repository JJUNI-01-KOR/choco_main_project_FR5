# return_tray 시험. 로봇 대신 dry_run 인 RobotIO 를 쓰고, 로그로 움직인 순서를 본다.
# 실행: python3 -m pytest src/fr5_task/test/test_return_tray.py
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.points import Points                                          # noqa: E402
from fr5_task.return_tray import (DROP_APPROACH_DZ, GRIP_FAILED, OK,       # noqa: E402
                                  STOPPED, ReturnTray)
from fr5_task.robot_io import RobotIO                                       # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')


# dry_run 로봇과 회수 객체, 그리고 로그가 쌓이는 리스트를 만든다.
def make(confirm=None):
    pts = Points(POINTS)
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    return ReturnTray(robot, pts, confirm=confirm, log=lines.append), robot, pts, lines


# 로그에서 집으러 내려간 줄만 고른다.
def picks(lines):
    return [line for line in lines if '(집기)' in line]


def test_returns_top_layer_first():
    tray, _, _, lines = make()
    result = tray.return_stack(3)
    assert result.status == OK and result.ok
    assert result.returned == [3, 2, 1]
    assert ['3층' in p for p in picks(lines)] == [True, False, False]
    assert '1층' in picks(lines)[-1]


def test_pick_height_follows_stack_pitch():
    tray, _, pts, _ = make()
    base_z = pts.pose('P_STACK2')[2]
    pitch = float(pts['STACK_PITCH'])
    assert tray.stack_pose(1)[2] == base_z
    assert abs(tray.stack_pose(3)[2] - (base_z + 2 * pitch)) < 1e-6
    assert tray.stack_pose(3)[:2] == pts.pose('P_STACK2')[:2]


def test_drop_places_are_spread_and_inside_reach_of_drop_point():
    tray, _, pts, _ = make()
    drop = pts.pose('P_BOX2_DROP')
    places = [tray.drop_pose(n) for n in range(3)]
    assert places[0] == drop
    assert len({(p[0], p[1]) for p in places}) == 3         # 세 자리가 서로 다르다
    assert all(p[2] == drop[2] and p[3:] == drop[3:] for p in places)
    assert all(p[0] <= drop[0] for p in places)             # +x 쪽은 상자 벽이라 그쪽으로는 안 간다 (11/25)


# 놓을 때는 위에서 접근해 내려갔다가 다시 위로 빠진다.
def test_drop_goes_down_from_above_and_back_up():
    tray, robot, pts, lines = make()
    tray.return_stack(1)
    drop_lines = [line for line in lines if '놓을 자리' in line]
    assert ['위' in line for line in drop_lines] == [True, False, True]
    above_z = pts.pose('P_BOX2_DROP')[2] + DROP_APPROACH_DZ
    assert f'{above_z:.1f}' in drop_lines[0]
    assert robot.tcp_pose() == pts.pose('P_STACK2_PICKUP')   # 끝나면 탑 위로 돌아와 있다


def test_retries_then_succeeds():
    tray, robot, _, lines = make()
    robot.sim_grip_results = [False, True]
    result = tray.return_stack(1)
    assert result.ok and result.retries == 1
    assert len(picks(lines)) == 2


# 끝내 못 잡으면 그 층에서 멈추고, 아래층은 건드리지 않는다.
def test_stops_when_grip_keeps_failing():
    tray, robot, pts, lines = make()
    robot.sim_grip_results = [True] + [False] * 3            # 3층은 잡고, 2층은 세 번 다 실패
    result = tray.return_stack(3)
    assert result.status == GRIP_FAILED
    assert result.returned == [3] and result.failed_layer == 2
    assert not any('1층' in p for p in picks(lines))
    assert robot.grip_pos() == float(pts['GRIP_OPEN_PCT'])   # 그리퍼는 열어 둔다


def test_confirm_false_stops_before_next_layer():
    asked = []
    tray, _, _, lines = make(confirm=lambda layer: asked.append(layer) or layer != 2)
    result = tray.return_stack(3)
    assert result.status == STOPPED and result.returned == [3]
    assert asked == [3, 2]


def test_rejects_bad_layer_count():
    tray, _, _, _ = make()
    for layers in (0, 4):
        try:
            tray.return_stack(layers)
        except ValueError:
            continue
        raise AssertionError('ValueError 가 나야 한다')
