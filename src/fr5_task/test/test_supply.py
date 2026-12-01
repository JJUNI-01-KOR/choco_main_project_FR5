# supply 시험. 로봇 대신 dry_run 인 RobotIO, 카메라 대신 가짜 detect 함수를 쓴다.
# 실행: python3 -m pytest src/fr5_task/test/test_supply.py
import os
import re
import sys
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task import cam_map                                                # noqa: E402
from fr5_task.points import Points                                          # noqa: E402
from fr5_task.robot_io import RobotIO                                       # noqa: E402
from fr5_task.supply import (GRIP_FAILED, NO_VISION, OK, Supply, Target,    # noqa: E402
                             choose, inside_box, least_turn, merge_targets, to_target, wrap180)

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')
# 시험용 변환: 카메라 x → base -y, 카메라 y → base -x (좌우가 뒤집힌 경우)
CAL = {'BOX2_CAM_A': '[[0.0, -1.0], [-1.0, 0.0]]', 'BOX2_CAM_T': '[0.0, 0.0]',
       'GRIP_AXIS_DEG': '0', 'GRIP_TURN_SIGN': '1', 'BOX2_GRIP_FIX': '[0.0, 0.0]'}


# 실측 전이라 비어 있는 변환값을 시험용 값으로 채운 points.yaml 을 만든다.
def points(tmp_path):
    text = open(POINTS, encoding='utf-8').read()
    for key, value in CAL.items():
        text, n = re.subn(rf'(?m)^(\s*){key}:.*$', rf'\g<1>{key}: {value}', text)
        assert n == 1, key
    path = tmp_path / 'points.yaml'
    path.write_text(text, encoding='utf-8')
    return Points(str(path))


# 카메라가 본 큐브 하나 (Cube.msg 와 같은 항목).
def cube(label, x, y, yaw=0.0, ok0=True, ok90=True):
    return SimpleNamespace(label=label, x=x, y=y, z=390.0, yaw=yaw, grip_ok_0=ok0, grip_ok_90=ok90)


# scenes: detect() 를 부를 때마다 차례로 돌려줄 큐브 목록. 다 쓰면 마지막 것을 계속 돌려준다.
def make(tmp_path, scenes, stack=None):
    pts = points(tmp_path)
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    queue = list(scenes)
    detect = lambda: queue.pop(0) if len(queue) > 1 else queue[0]           # noqa: E731
    return Supply(robot, pts, detect, stack=stack, log=lines.append), robot, pts, lines


def test_wrap180():
    assert wrap180(100.0) == -80.0 and wrap180(-100.0) == 80.0 and wrap180(90.0) == -90.0


def test_to_target_converts_position_and_turn():
    A, T = [[0.0, -1.0], [-1.0, 0.0]], [5.0, 0.0]
    t = to_target(cube('red', 10.0, 20.0, yaw=0.0), (-200.0, -400.0), A, T, grip_axis=0.0, turn_sign=1.0)
    assert (t.x, t.y) == (-215.0, -410.0)
    # 그림의 0° 축은 base 의 -90° 방향, 90° 축은 180° 방향이다. 손가락이 base x 로 벌어지므로
    # 90° 축은 그대로(0°) 잡고, 0° 축은 손목을 90° 돌려야 잡는다.
    assert abs(t.turns[0]) < 1e-6 and abs(abs(t.turns[1]) - 90.0) < 1e-6


def test_to_target_keeps_only_free_axes():
    A, T = [[0.0, -1.0], [-1.0, 0.0]], [0.0, 0.0]
    t = to_target(cube('red', 0, 0, ok0=True, ok90=False), (0, 0), A, T, 0.0, 1.0)
    assert len(t.turns) == 1 and abs(abs(t.turns[0]) - 90.0) < 1e-6
    blocked = to_target(cube('red', 0, 0, ok0=False, ok90=False), (0, 0), A, T, 0.0, 1.0)
    assert not blocked.graspable


def test_choose_prefers_cube_far_from_others():
    targets = [Target('red', 0, 0, [0.0]), Target('blue', 30, 0, [0.0]),
               Target('red', 200, 0, [0.0]), Target('red', 100, 100, [])]
    assert choose(targets, 'red') is targets[2]
    assert choose(targets, 'green') is None
    assert choose([targets[3]], 'red') is None          # 막힌 큐브뿐이면 고르지 않는다


def test_merge_targets_dedups_within_distance():
    old = [Target('red', 0, 0, []), Target('blue', 50, 0, [0.0])]
    new = [Target('red', 8, 6, [10.0]), Target('red', 40, 0, [0.0]), Target('blue', 55, 0, [])]
    merged = merge_targets(old, new, 15.0)
    assert len(merged) == 3
    assert merged[0].graspable              # 같은 큐브면 잡을 수 있다고 본 쪽을 남긴다
    assert merged[1].graspable              # 잡을 수 있던 것은 그대로 둔다


def test_supplies_all_when_enough(tmp_path):
    stacked = []
    scene = [cube('yellow', 0, 0), cube('yellow', 60, 0), cube('red', 0, 60)]
    supply, _, _, lines = make(tmp_path, [scene], stack=stacked.append)
    result = supply.supply(['yellow', 'yellow'])
    assert result.status == OK and result.placed == 2 and result.shortage == 0
    assert result.found == 2 and stacked == [1, 2]
    assert len(result.pick_history) == 2
    assert sum('P_STACK2_PICKUP (큐브 쥔 채)' in line for line in lines) == 2


def test_returns_shortage_when_box_runs_out(tmp_path):
    stacked = []
    scenes = [[cube('yellow', 0, 0)], [cube('red', 50, 50)]]       # 하나 집고 나면 노랑이 없다
    supply, _, _, _ = make(tmp_path, scenes, stack=stacked.append)
    result = supply.supply(['yellow', 'yellow', 'yellow'])
    assert result.ok and result.placed == 1 and result.shortage == 2 and stacked == [1]


def test_blocked_cubes_are_counted_but_not_picked(tmp_path):
    scene = [cube('blue', 0, 0, ok0=False, ok90=False)]
    supply, _, _, lines = make(tmp_path, [scene])
    result = supply.supply(['blue'])
    assert result.ok and result.found == 1 and result.blocked == 1
    assert result.placed == 0 and result.shortage == 1
    assert not any('상자 2 집기' in line for line in lines)
    # 스캔 자세는 하나라 다른 자세로 옮겨 가지 않는다
    assert not any('P_SCAN_BOX2_1' in line or 'P_SCAN_BOX2_2' in line for line in lines)


def test_pick_goes_down_from_above_with_turn(tmp_path):
    supply, _, pts, lines = make(tmp_path, [[cube('green', 10.0, 20.0, yaw=30.0, ok90=False)]])
    result = supply.supply(['green'])
    assert result.placed == 1
    pick = supply.pick_pose(Target('green', 1.0, 2.0, [15.0]), 15.0)
    assert pick[:3] == [1.0, 2.0, float(pts['Z_TRAY_PICK'])]
    assert abs(pick[5] - (pts.pose('P_BOX2_DROP')[5] + 15.0)) < 1e-6
    wrapped = supply.pick_pose(Target('green', 1.0, 2.0, [-30.0]), -30.0)
    assert -180.0 <= wrapped[5] <= 180.0          # rz 는 -180~180 을 벗어나지 않는다
    moves = [line for line in lines if '상자 2 집' in line]
    assert ['위' in m for m in moves] == [True, False, True]
    above_z = float(pts['Z_TRAY_PICK']) + float(pts['APPROACH_OFFSET'])
    assert f'{above_z:.1f}' in moves[0]


# 손목 회전 보정(BOX2_GRIP_FIX)이 있으면 집는 자리 x, y 에 그만큼 더한다. 집은 자리 기록은 카메라가 본 자리 그대로다.
def test_pick_pose_adds_grip_fix(tmp_path):
    supply, _, pts, _ = make(tmp_path, [[cube('green', 10.0, 20.0)]])
    pts._flat['BOX2_GRIP_FIX'] = [1.5, -0.5]
    pick = supply.pick_pose(Target('green', 1.0, 2.0, [15.0]), 15.0)
    assert pick[:2] == [2.5, 1.5]
    result = supply.supply(['green'])
    assert result.pick_history == [(-20.0, -10.0)]


# 실물 값: 집는 기준 rz -178.85, 스캔 자세 rz 90.0, 탑 위 자세 rz -177.344 (12/01).
PATH_RZ = dict(ref_rz=-178.85, scan_rz=90.0, stack_rz=-177.344)


# 양쪽 축이 다 열린 큐브(+30° 또는 -60°): 스캔 → 집기 → 탑으로 가는 길 위에 있는 -60° 를 고른다.
# +30° 는 121° 돌아갔다가 32° 되돌아온다 (합 153°), -60° 는 31° + 62° (합 93°).
def test_least_turn_prefers_angle_on_the_way():
    assert least_turn([30.0, -60.0], **PATH_RZ) == pytest.approx(-60.0)
    assert least_turn([-20.0, 70.0], **PATH_RZ) == pytest.approx(-20.0)
    assert least_turn([0.0, -90.0], **PATH_RZ) == pytest.approx(0.0)       # 둘 다 길 위(합이 같다) → 앞의 것 그대로


# 한 축만 열린 큐브: 그리퍼는 반 바퀴 돌려도 같으므로 turn 과 turn ± 180° 중 덜 도는 쪽을 고른다.
def test_least_turn_uses_half_turn_when_shorter():
    assert least_turn([-64.6], **PATH_RZ) == pytest.approx(-64.6)       # 길 위에 있으면 그대로
    assert least_turn([60.0], **PATH_RZ) == pytest.approx(-120.0)       # +60° (합 210°) 보다 -120° (합 150°)
    assert least_turn([20.0], **PATH_RZ) == pytest.approx(20.0)         # 반 바퀴 돌린 -160° 는 더 멀다


# 스캔 자세에서 반 바퀴 가까이 도는 각도(+88.9° ~ +90°)는 고르지 않는다 (12/01 J6 한계 err 185).
def test_least_turn_avoids_half_turn_from_scan():
    for turn in (88.9, 89.5, 89.99):
        chosen = least_turn([turn], **PATH_RZ)
        from_scan = abs((PATH_RZ['ref_rz'] + chosen - PATH_RZ['scan_rz'] + 180.0) % 360.0 - 180.0)
        assert from_scan < 5.0


# 어떤 큐브 각도에서도 스캔 → 집기, 집기 → 탑 회전이 각각 140° 를 넘지 않는다.
def test_least_turn_never_rotates_far():
    for yaw in range(-90, 90):
        for turns in ([float(yaw)], sorted([float(yaw), wrap180(yaw + 90.0)], key=abs)):
            rz = PATH_RZ['ref_rz'] + least_turn(turns, **PATH_RZ)
            for other in (PATH_RZ['scan_rz'], PATH_RZ['stack_rz']):
                assert abs((rz - other + 180.0) % 360.0 - 180.0) <= 140.0


# 스캔 자세를 모르면(찍기 전) 예전처럼 가장 작은 각도를 쓴다.
def test_least_turn_without_scan_keeps_first():
    assert least_turn([30.0, -60.0], ref_rz=-178.85, scan_rz=None, stack_rz=-177.344) == 30.0


# 공급이 집을 때 실제로 덜 도는 각도로 내려간다 (스캔 때 손목 90°).
def test_pick_uses_least_turn(tmp_path):
    supply, robot, pts, lines = make(tmp_path, [[cube('green', 10.0, 20.0, yaw=30.0)]])
    supply.turn_by_path = True
    ref = pts.pose('P_BOX2_DROP')[5]
    robot.tcp_pose = lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 90.0]
    assert supply.supply(['green']).placed == 1
    log = next(line for line in lines if '집기:' in line)
    turn = float(log.split('손목')[1].replace('°', ''))
    from_scan = abs((ref + turn - 90.0 + 180.0) % 360.0 - 180.0)
    assert from_scan <= 92.0 and -92.0 <= turn <= 0.0


def test_grip_failure_rescans_then_gives_up(tmp_path):
    supply, robot, pts, lines = make(tmp_path, [[cube('red', 0, 0)]])
    robot.sim_grip_results = [False, False, False]
    result = supply.supply(['red'])
    assert result.status == GRIP_FAILED and result.placed == 0 and result.retries == 3
    assert sum('상자 2 집기' in line for line in lines) == 3
    assert robot.grip_pos() == float(pts['GRIP_OPEN_PCT'])


def test_grip_retry_succeeds(tmp_path):
    stacked = []
    supply, robot, _, _ = make(tmp_path, [[cube('red', 0, 0)]], stack=stacked.append)
    robot.sim_grip_results = [False, True]
    result = supply.supply(['red'], first_layer=2)
    assert result.ok and result.placed == 1 and result.retries == 1 and stacked == [2]


def test_no_vision_is_an_error(tmp_path):
    supply, _, _, _ = make(tmp_path, [None])
    result = supply.supply(['red'])
    assert result.status == NO_VISION and result.placed == 0


# 밀기를 흉내 낸다: 부를 때마다 기록하고 정해 둔 답을 돌려준다.
class FakePusher:
    def __init__(self, answers=(True,)):
        self.calls, self.answers = [], list(answers)

    def push(self, targets, color, pushes, ref_rz=None):
        self.calls.append((color, pushes, len(targets), ref_rz))
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


# pusher 를 붙인 Supply 를 만든다 (make 와 같고 pusher 만 더한다).
def make_with_pusher(tmp_path, scenes, pusher):
    supply, robot, pts, lines = make(tmp_path, scenes, stack=lambda layer: None)
    supply.pusher = pusher
    return supply, robot, pts, lines


# 주문 색이 전부 막혀 있으면 밀고, 다시 스캔해서 열린 큐브를 집는다.
def test_blocked_cube_is_pushed_then_picked(tmp_path):
    blocked = cube('yellow', 0.0, 0.0, ok0=False, ok90=False)
    opened = cube('yellow', 5.0, 0.0)
    pusher = FakePusher()
    # 스캔에서 막혀 보인 뒤 밀고, 다음 스캔에서 열린다
    supply, _, _, lines = make_with_pusher(tmp_path, [[blocked], [opened]], pusher)
    result = supply.supply(['yellow'])
    assert result.ok and result.placed == 1 and result.pushes == 1
    assert pusher.calls == [('yellow', 0, 1, pusher.calls[0][3])]
    assert any('yellow 집기' in line for line in lines)


# PUSH_MAX 번 밀어도 안 열리면 그 큐브는 모자란 개수로 친다 (오류가 아니다).
def test_gives_up_after_push_max(tmp_path):
    blocked = cube('yellow', 0.0, 0.0, ok0=False, ok90=False)
    pusher = FakePusher()
    supply, _, pts, _ = make_with_pusher(tmp_path, [[blocked]], pusher)
    result = supply.supply(['yellow'])
    assert result.ok and result.placed == 0 and result.shortage == 1
    assert result.pushes == int(pts['PUSH_MAX']) and [c[1] for c in pusher.calls] == [0, 1, 2]


# 안전하게 밀 곳이 없으면(pusher 가 False) 바로 그만둔다. 주문 색이 아예 없으면 밀지 않는다.
def test_no_safe_push_or_no_cube_means_no_push(tmp_path):
    blocked = cube('yellow', 0.0, 0.0, ok0=False, ok90=False)
    pusher = FakePusher(answers=(False,))
    supply, _, _, _ = make_with_pusher(tmp_path, [[blocked]], pusher)
    assert supply.supply(['yellow']).pushes == 0 and len(pusher.calls) == 1

    pusher = FakePusher()
    supply, _, _, _ = make_with_pusher(tmp_path, [[cube('red', 0.0, 0.0)]], pusher)
    assert supply.supply(['yellow']).shortage == 1 and not pusher.calls


# 큐브 각도는 로봇 기준으로 바뀌어 Target 에 남는다 (밀기 정책이 쓴다).
def test_target_keeps_cube_yaw_in_base():
    A = [[0.0, -1.0], [-1.0, 0.0]]
    target = to_target(cube('red', 0.0, 0.0, yaw=20.0), (0.0, 0.0), A, [0.0, 0.0], 0.0, 1.0)
    assert abs(wrap180(target.yaw - cam_map.angle_to_base(20.0, A))) < 1e-6


# 상자 2 테두리: 모서리 큐브 중심 범위에서 15 mm 밖까지만 상자 안으로 본다. 값이 없으면 전부 통과.
def test_inside_box_uses_corner_cubes_with_small_tolerance():
    corners = [[-68.7, -680.8], [-336.2, -687.0], [-74.9, -415.1], [-342.2, -417.8]]
    assert inside_box(-205.0, -550.0, corners)              # 상자 2 가운데
    assert inside_box(-60.0, -550.0, corners)               # 벽에 붙은 큐브 (측정 오차 안)
    assert not inside_box(60.0, -550.0, corners)            # 상자 1 의 가장 가까운 큐브 자리
    assert not inside_box(-205.0, -380.0, corners)          # 상자 밖 (로봇 쪽)
    assert inside_box(60.0, -550.0, None)


# 스캔 화면에 걸린 상자 1 의 큐브는 버린다 (11/27 실물: 상자 1 에 둔 노랑을 집으러 감).
def test_scan_drops_cubes_outside_box2(tmp_path):
    pts = points(tmp_path)                                  # 시험용 변환과 실제 상자 2 범위
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    robot.tcp_pose = lambda: [-236.4, -489.8, 355.2, -2.5, 0.8, -178.8]     # P_SCAN_BOX2_0 의 실제 TCP
    A, T = pts['BOX2_CAM_A'], pts['BOX2_CAM_T']

    # 로봇 좌표 (x, y) 에 큐브가 보이도록 카메라 좌표를 거꾸로 구한다.
    def at(label, x, y):
        det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
        bx, by = x - (-236.4) - T[0], y - (-489.8) - T[1]
        return cube(label, (A[1][1] * bx - A[0][1] * by) / det, (-A[1][0] * bx + A[0][0] * by) / det)

    supply = Supply(robot, pts, lambda: [at('yellow', -200.0, -550.0), at('yellow', 60.0, -500.0)], log=lines.append)
    supply.box_filter = True
    targets = supply.scan()
    assert len(targets) == 1 and abs(targets[0].x + 200.0) < 0.5
    assert any('상자 밖의 큐브 1개' in line for line in lines)
