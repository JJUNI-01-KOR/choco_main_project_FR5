# letter_pick 시험. 로봇 대신 dry_run 인 RobotIO, 카메라 대신 가짜 detect 함수를 쓴다.
# 실행: python3 -m pytest src/fr5_task/test/test_letter_pick.py
import os
import re
import sys
from collections import Counter

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'fr5_vision'))
from fr5_task.letter_pick import (GRIP_FAILED, NEED_PUSH, NO_VISION, NOT_FOUND, OK,   # noqa: E402
                                  CalibrationMissing, LetterPick)
from fr5_task import cam_map                                                         # noqa: E402
from fr5_task.letter_pose import angle_diff, upright_after_place, wrap180            # noqa: E402
from fr5_task.points import Points                                                   # noqa: E402
from fr5_task.robot_io import RobotIO                                                # noqa: E402
from fr5_vision.letter_scan import Seen                                              # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')
# 시험용 변환: 카메라 x → base -x, 카메라 y → base +y (위에서 본 사진은 base 와 x 가 뒤집힘)
CAL = {'BOX1_CAM_A': '[[-1.0, 0.0], [0.0, 1.0]]', 'BOX1_CAM_T': '[0.0, 0.0]',
       'P_REORIENT': '{p: [-700.0, 200.0, 0.0, -0.79, -1.06, -88.85], user: 0}'}


def points(tmp_path, calibrated=True, reorient=True):
    """points.yaml 의 상자 1 변환·재잡기 자리를 시험용으로 고정한다 (실측값이 들어 있어도 시험은 같은 결과)."""
    text = open(POINTS, encoding='utf-8').read()
    values = dict(CAL)
    if not calibrated:
        values['BOX1_CAM_A'] = values['BOX1_CAM_T'] = 'null'
    if not reorient:
        values['P_REORIENT'] = 'null'
    for key, value in values.items():
        text, n = re.subn(rf'(?m)^(\s*){key}:.*$', rf'\g<1>{key}: {value}', text)
        assert n == 1, key
    path = tmp_path / 'points.yaml'
    path.write_text(text, encoding='utf-8')
    return Points(str(path))


def seen(label, x, y, up=-90.0, yaw=0.0, ok0=True, ok90=True):
    return Seen(label, x, y, 380.0, yaw, up, ok0, ok90)


def make(tmp_path, scenes, **kw):
    pts = points(tmp_path, **kw)
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    queue = list(scenes)
    detect = lambda: queue.pop(0) if len(queue) > 1 else queue[0]       # noqa: E731
    return LetterPick(robot, pts, detect, log=lines.append), robot, pts, lines


def small_wrist_turn(robot, pts):
    """스캔 손목을 집는 각도 근처로 둔다 (접근이 직선 이동이 되게). TCP 위치는 (0, 0) 그대로."""
    robot.tcp_pose = lambda: [0.0, 0.0, 0.0, 0.0, 0.0, float(pts['PLACE_RZ_DEG'])]


def moves(lines):
    """dry_run 로그에서 직선 이동(MoveL) 자세 [x, y, z, rx, ry, rz] 목록. 로그는 '[dry_run] <이름>: P[...] vel'."""
    out = []
    for line in lines:
        m = re.search(r'\[dry_run\] .+?: P\[([^\]]+)\] vel', line)          # 이름에 ':' 가 있어도 읽는다
        if m:
            out.append([float(v) for v in m.group(1).split(',')])
    return out


def test_refuses_to_move_without_calibration(tmp_path):
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 0, 0)]], calibrated=False)
    with pytest.raises(CalibrationMissing):
        pick.pick({'E': 1})
    assert not moves(lines)


def test_direct_pick_goes_to_converted_position_with_up_down_grip(tmp_path):
    # 글자 위쪽이 사진 위(-90°): 큐브 y축(90°) 방향이 위·아래라서 ok90 이 열려 있어야 바로 집는다
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 10.0, 20.0, up=-90.0, yaw=0.0, ok0=False, ok90=True)]])
    small_wrist_turn(robot, pts)
    res = pick.pick({'E': 1})
    assert res.ok and res.kind == 'DIRECT' and not res.regrasped
    m = moves(lines)
    above, down, up = m[0], m[1], m[2]
    # 카메라 (10, 20) → base (-10, 20), TCP 는 dry_run 에서 0
    assert (res.x, res.y) == pytest.approx((-10.0, 20.0))
    assert down[:3] == pytest.approx([-10.0, 20.0, float(pts['Z_TRAY_PICK'])], abs=0.06)   # 로그는 소수 첫째 자리
    assert above[2] == pytest.approx(down[2] + 80.0, abs=0.06) and up == above
    # 글자 위쪽 사진 -90° → base 에서 A 로 옮기면 -90° (y 는 그대로, 위쪽 = -y) = LETTER_UP_DEG 이므로 rz = 놓는 rz
    assert down[5] == pytest.approx(float(pts['PLACE_RZ_DEG']), abs=0.06)
    assert any('gripper close' in l for l in lines) and not any('P_REORIENT' in l for l in lines)


def test_regrasp_when_only_left_right_faces_are_open(tmp_path):
    pick, robot, pts, lines = make(tmp_path, [[seen('L', 10.0, 20.0, up=-90.0, yaw=0.0, ok0=True, ok90=False)]])
    res = pick.pick({'L': 1})
    assert res.ok and res.kind == 'REGRASP' and res.regrasped
    m = moves(lines)
    first = [p for p in m if abs(p[2] - float(pts['Z_TRAY_PICK'])) < 0.06 and abs(p[0] + 10.0) < 0.06][0]
    again = [p for p in m if abs(p[0] + 700.0) < 1e-6 and abs(p[2]) < 1e-6]
    assert len(again) == 2                    # P_REORIENT 에 내려놓고, 같은 자리에서 다시 집음
    drop_rz, regrasp_rz = again[0][5], again[1][5]
    assert angle_diff(regrasp_rz, drop_rz) == pytest.approx(90.0, abs=0.2)   # 다시 잡을 때는 90° 돌려서
    assert res.final_rz == pytest.approx(regrasp_rz, abs=0.06)


def spot_and_first(lines, pts):
    """(상자에서 처음 집은 자세, 재잡기 자리에 내려놓은 자세, 거기서 다시 집은 자세)."""
    m = moves(lines)
    first = [p for p in m if abs(p[2] - float(pts['Z_TRAY_PICK'])) < 0.06 and abs(p[0] + 10.0) < 0.06][0]
    drop, again = [p for p in m if abs(p[0] + 700.0) < 1e-6 and abs(p[2]) < 1e-6]
    return first, drop, again


@pytest.mark.parametrize('up', [-90.0, -60.0, 10.0, 90.0, 137.0, 180.0])
def test_regrasp_sets_the_cube_down_square_and_splits_the_turn(tmp_path, up):
    # 재잡기 자리에는 반듯하게 놓고(글자 방향은 상관없음), 돌릴 각은 두 운반 구간에 나눠 한 번에 90° 를 넘지 않는다
    scene = [seen('L', 10.0, 20.0, up=up, yaw=up + 90.0, ok0=True, ok90=False)]
    pick, robot, pts, lines = make(tmp_path, [scene])
    res = pick.pick({'L': 1})
    assert res.ok and res.regrasped
    first, drop, again = spot_and_first(lines, pts)
    face = float(pts['LETTER_UP_DEG'])
    up_base = cam_map.angle_to_base(up, [[-1.0, 0.0], [0.0, 1.0]])
    placed_up = upright_after_place(up_base, first[5], drop[5])
    off = (placed_up - face) % 90.0
    assert min(off, 90.0 - off) < 0.2                                        # 반듯함
    assert angle_diff(drop[5], first[5]) <= 90.2                             # 상자 → 재잡기 자리
    assert angle_diff(res.place_rz, again[5]) <= 90.2                        # 재잡기 자리 → 글자 자리
    assert angle_diff(upright_after_place(placed_up, again[5], res.place_rz), face) < 0.2    # 마지막엔 정면


def test_regrasp_turn_is_judged_by_the_joints_not_the_angle_alone(tmp_path):
    # 각도 차이가 작아도 J6 한계 때문에 반대로 크게 도는 자리가 있다 → IK 관절값으로 고른다
    scene = [seen('L', 10.0, 20.0, up=10.0, yaw=100.0, ok0=True, ok90=False)]
    pick, robot, pts, lines = make(tmp_path, [scene])
    assert pick.pick({'L': 1}).ok
    usual = spot_and_first(lines, pts)[1][5]

    def ik(pose, ref):
        long_way = 300.0 if abs(pose[0] + 700.0) < 1e-6 and angle_diff(pose[5], usual) < 1.0 else 0.0
        return [0.0, 0.0, 0.0, 0.0, 0.0, wrap180(90.0 - pose[5]) + long_way]

    pick, robot, pts, lines = make(tmp_path, [scene])
    robot.ik = ik
    assert pick.pick({'L': 1}).ok
    assert angle_diff(spot_and_first(lines, pts)[1][5], usual) > 45.0


def test_prefers_direct_over_regrasp(tmp_path):
    scene = [seen('E', 0, 0, ok0=True, ok90=False), seen('E', 100, 0, ok0=False, ok90=True)]
    pick, *_ = make(tmp_path, [scene])
    res = pick.pick({'E': 1})
    assert res.kind == 'DIRECT' and res.x == pytest.approx(-100.0)


def test_need_push_when_every_needed_cube_is_blocked(tmp_path):
    pick, robot, pts, lines = make(tmp_path, [[seen('P', 0, 0, ok0=False, ok90=False)]])
    res = pick.pick({'P': 1})
    assert res.status == NEED_PUSH and not moves(lines)[2:]


def test_not_found_and_no_vision(tmp_path):
    pick, *_ = make(tmp_path, [[seen('E', 0, 0)]])
    assert pick.pick({'Z': 1}).status == NOT_FOUND
    pick, *_ = make(tmp_path, [None])
    assert pick.pick({'E': 1}).status == NO_VISION


def test_retries_after_failed_grip_then_succeeds(tmp_path):
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 0, 0)]])
    robot.sim_grip_results = [False, True]
    res = pick.pick({'E': 1})
    assert res.ok and res.retries == 1
    robot.sim_grip_results = [False, False, False]
    assert make(tmp_path, [[seen('E', 0, 0)]])[0].pick({'E': 1}).ok       # 새 로봇은 항상 성공


def test_gives_up_after_max_retries(tmp_path):
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 0, 0)]])
    robot.sim_grip_results = [False] * 10
    res = pick.pick({'E': 1})
    assert res.status == GRIP_FAILED and res.retries == int(pts.get('MAX_GRIP_RETRY', 2)) + 1


def test_does_not_move_to_other_scan_poses(tmp_path):
    first = [seen('E', 0, 0, ok0=False, ok90=False)]
    second = [seen('E', 200, 0)]
    pick, robot, pts, lines = make(tmp_path, [first, second])
    res = pick.pick({'E': 1})
    assert not res.ok                                             # 스캔 자세는 하나라 다시 보지 않는다
    assert not any('P_SCAN_BOX1_1' in l or 'P_SCAN_BOX1_2' in l for l in lines)


def test_pick_and_put_back_returns_cube_to_same_spot(tmp_path):
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 10.0, 20.0)]])
    small_wrist_turn(robot, pts)
    res = pick.pick_and_put_back({'E': 1})
    assert res.ok
    m = moves(lines)
    assert m[-2][:3] == pytest.approx(m[1][:3], abs=0.06)         # 제자리에 내려놓음
    assert 'gripper open' in lines[-2] or any('gripper open' in l for l in lines[-3:])


def test_regrasp_without_taught_reorient_spot_stops_with_clear_error(tmp_path):
    pick, *_ = make(tmp_path, [[seen('L', 0, 0, ok0=True, ok90=False)]], reorient=False)
    with pytest.raises(RuntimeError, match='P_REORIENT'):
        pick.pick({'L': 1})


def test_refuses_to_start_if_place_rz_would_close_fingers_along_the_row(tmp_path, monkeypatch):
    pts = points(tmp_path)
    pts._flat['PLACE_RZ_DEG'] = -179.656           # 지금 P_SLOT1_1 의 rz
    with pytest.raises(ValueError, match='옆 큐브'):
        LetterPick(RobotIO(pts, dry_run=True, log=lambda *_: None), pts, lambda: [])


def test_pick_segment_speeds_can_be_set_separately(tmp_path):
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 0, 0)]])
    small_wrist_turn(robot, pts)
    pts._flat.update(VEL_APPROACH=40, VEL_PICK_DOWN=6, VEL_LIFT=15)
    assert pick.pick({'E': 1}).ok
    speeds = [float(m.group(1)) for line in lines
              for m in [re.search(r': P\[[^\]]+\] vel ([\d.]+)', line)] if m]
    assert speeds == [40, 6, 15]


def test_regrasp_carries_the_cube_to_the_spot_by_joint_moves(tmp_path):
    # 상자 → 판은 직선 이동이 관절 한계에 걸린다(err 185). 높이 올라 관절 이동으로 가고, 손목도 높은 곳에서 돌린다
    pick, robot, pts, lines = make(tmp_path, [[seen('L', 10.0, 20.0, ok0=True, ok90=False)]])
    res = pick.pick({'L': 1})
    assert res.ok and res.regrasped
    joint = [[float(v) for v in m.group(1).split(',')] for line in lines
             for m in [re.search(r'IK-MoveJ P\[([^\]]+)\]', line)] if m]
    assert [p[:3] for p in joint] == [[-700.0, 200.0, 250.0]] * 2
    assert joint[1][5] == pytest.approx(res.final_rz, abs=0.06) and joint[0][5] != joint[1][5]
    straight = moves(lines)
    first_at_spot = next(i for i, p in enumerate(straight) if p[0] == -700.0)
    assert straight[first_at_spot - 1][2] == 250.0        # 상자에서는 똑바로 올라가기만 한다


def test_failed_second_grasp_stops_instead_of_rescanning(tmp_path):
    # 큐브가 재잡기 자리에 남아 있는데 계속하면 다음 큐브를 그 위에 내려놓는다
    pick, robot, pts, lines = make(tmp_path, [[seen('L', 0, 0, ok0=True, ok90=False)]])
    robot.sim_grip_results = [True, False]
    with pytest.raises(RuntimeError, match='P_REORIENT'):
        pick.pick({'L': 1})


def test_opens_wider_before_going_down_to_a_cube(tmp_path):
    # 70% 는 양옆 여유가 2.9mm 라 위치 오차에 손가락 끝이 큐브 윗면에 닿았다 (11/26 실물)
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 0, 0)]])
    small_wrist_turn(robot, pts)
    pts._flat['PICK_OPEN_PCT'] = 85
    assert pick.pick({'E': 1}).ok
    first_move = next(i for i, line in enumerate(lines) if ' 위: P[' in line)
    opened = [line for line in lines[:first_move] if 'gripper open' in line]
    assert opened and ': 85' in opened[-1]


def test_opens_fully_on_the_plate_but_not_in_the_box(tmp_path):
    # 판 위는 손가락이 글자 줄과 직각으로 벌어져 활짝 열어도 된다. 상자는 옆 큐브 때문에 덜 연다
    pick, robot, pts, lines = make(tmp_path, [[seen('L', 0, 0, ok0=True, ok90=False)]])
    pts._flat.update(PICK_OPEN_PCT=80, PLATE_OPEN_PCT=100)
    assert pick.pick({'L': 1}).ok
    opened = [int(m.group(1)) for line in lines for m in [re.search(r'gripper open: (\d+)%', line)] if m]
    assert opened == [80, 100, 100]          # 상자에서 집기, 재잡기 자리에 놓기, 거기서 다시 집기


def test_uses_another_grasp_direction_when_the_wrist_cannot_reach(tmp_path):
    # J6 한계로 해가 없는 각도가 있다 (11/26 계산) → 큐브를 쥐기 전에 다른 방향을 고른다
    scene = [seen('E', 0, 0)]
    first = make(tmp_path, [scene])[0].pick({'E': 1})
    pick, robot, pts, lines = make(tmp_path, [scene])
    robot.reachable = lambda pose, ref: angle_diff(pose[5], first.final_rz) >= 1.0
    res = pick.pick({'E': 1})
    assert res.ok and angle_diff(res.final_rz, first.final_rz) == pytest.approx(180.0)
    assert angle_diff(res.place_rz, first.place_rz) == pytest.approx(180.0)


def test_checks_the_wrist_angles_it_will_actually_use_at_the_spot(tmp_path):
    scene = [seen('L', 10.0, 20.0, up=-60.0, yaw=30.0, ok0=True, ok90=False)]
    pick, robot, pts, lines = make(tmp_path, [scene])
    asked = []
    robot.reachable = lambda pose, ref: asked.append(list(pose)) or True
    assert pick.pick({'L': 1}).ok
    checked = {round(p[5], 1) for p in asked if abs(p[0] + 700.0) < 1e-6}
    used = {round(p[5], 1) for p in moves(lines) if abs(p[0] + 700.0) < 1e-6}
    assert used <= checked


def test_stops_before_touching_a_cube_when_no_direction_is_reachable(tmp_path):
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 0, 0)]])
    robot.reachable = lambda pose, ref: False
    with pytest.raises(RuntimeError, match='손목'):
        pick.pick({'E': 1})
    assert not any('gripper' in line for line in lines)


def test_large_wrist_turn_over_the_box_uses_a_joint_move(tmp_path):
    # 직선 이동은 거의 180° 돌릴 때 도는 방향이 J6 한계를 넘길 수 있다 → 접근점까지 관절 이동
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 0, 0, up=90.0)]])      # 사진에서 아래를 보는 글자
    robot.tcp_pose = lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 90.0]                  # 스캔 때 손목 90° → 집는 rz 와 거의 180° 차이
    assert pick.pick({'E': 1}).ok
    assert any('위: IK-MoveJ' in line for line in lines)


# 11/30 에 다시 티칭한 스캔 자세는 J6 -87° 라 한쪽으로는 약 80° 만 직선으로 돌 수 있다 → 100° 도 관절 이동
@pytest.mark.parametrize('turn, joint', [(100.0, True), (-100.0, True), (45.0, False)])
def test_wrist_turn_over_60_degrees_uses_a_joint_move(tmp_path, turn, joint):
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 0, 0)]])
    assert pick.pick({'E': 1}).ok
    grasp_rz = moves(lines)[-1][5]                  # 집는 손목 각도 (마지막 직선 이동 = 들기)
    lines.clear()
    pick.scan_rz = grasp_rz - turn                  # 스캔 때 손목
    pick._grasp(0.0, 0.0, 2.5, grasp_rz, 'E')
    assert any('위: IK-MoveJ' in line for line in lines) is joint


# 상자 밖의 것(마커를 YOLO 가 글자로 본 것)은 버린다 (11/30 실물: 상자 오른쪽 마커를 E 로 보고 집으려 함).
def test_scan_drops_detections_outside_box1(tmp_path):
    pick, robot, pts, lines = make(tmp_path, [[seen('E', 0.0, 0.0), seen('E', -190.0, 0.0)]])
    robot.tcp_pose = lambda: [194.4, -550.0, 410.0, -1.8, -0.9, -90.0]       # 상자 1 가운데 위
    pick.box_filter = True
    cands = pick.scan()
    assert [round(c.x, 1) for c in cands] == [194.4]                          # x 384.4 는 상자 밖
    assert any('상자 밖' in line for line in lines)


def test_box_filter_is_on_only_for_real_robot(tmp_path):
    assert make(tmp_path, [[]])[0].box_filter is False                        # dry_run 은 TCP 가 가짜
