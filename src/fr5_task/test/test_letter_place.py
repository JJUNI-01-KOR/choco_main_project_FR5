# letter_place 시험: dry_run 인 RobotIO 로 움직임 순서와 손목 각도를 본다.
# 실행: python3 -m pytest src/fr5_task/test/test_letter_place.py
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.letter_place import LetterPlace                      # noqa: E402
from fr5_task.letter_pose import angle_diff, plan_grasp            # noqa: E402
from fr5_task.points import Points                                 # noqa: E402
from fr5_task.robot_io import RobotIO                              # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')


def make():
    pts = Points(POINTS)
    for key in [k for k in pts._flat if k.startswith('VEL_')]:   # 구간 속도를 안 준 기본 동작을 시험한다
        del pts._flat[key]
    lines = []
    return LetterPlace(RobotIO(pts, dry_run=True, log=lines.append), pts, lines.append), pts, lines


def moves(lines):
    out = []
    for line in lines:
        m = re.search(r'\[dry_run\] (.+?): (?:IK-MoveJ )?P\[([^\]]+)\] vel ([\d.]+)', line)
        if m:
            out.append((m.group(1), [float(v) for v in m.group(2).split(',')], float(m.group(3))))
    return out


def test_sequence_lift_travel_descend_open_lift():
    lp, pts, lines = make()
    lp.place(-591.0, 61.7, -2.0, 91.15, here=[141.0, -612.0, 82.5, -0.8, -1.1, 159.1])
    m = moves(lines)
    names = [n for n, _, _ in m]
    assert names == ['놓기: 쥔 채 올라감', '놓기: 목적지 위로', '놓기: 내려감', '놓기: 올라감']
    up, over, down, lift = (p for _, p, _ in m)
    travel = float(pts.get('PLACE_TRAVEL_Z', 250.0))
    # 올라갈 때는 쥔 자리 그대로, 손목 각도도 그대로
    assert up[:2] == pytest.approx([141.0, -612.0], abs=0.06) and up[2] == pytest.approx(travel, abs=0.06)
    assert up[5] == pytest.approx(159.1, abs=0.06)
    # 옆 이동은 높이를 유지한 채 목적지 위로 가면서 손목을 놓는 각도로 돌린다
    assert over[:3] == pytest.approx([-591.0, 61.7, travel], abs=0.06) and over[5] == pytest.approx(91.15, abs=0.06)
    # 내려갈 때와 올라올 때는 같은 x, y 로 똑바로
    assert down[:3] == pytest.approx([-591.0, 61.7, -2.0], abs=0.06) and down[5] == pytest.approx(91.15, abs=0.06)
    assert lift[:2] == pytest.approx(down[:2], abs=0.06) and lift[2] == pytest.approx(travel, abs=0.06)
    assert any('gripper open' in l and 'speed 10' in l for l in lines)       # 천천히 연다


def test_slow_speed_when_carrying_and_descending_but_normal_for_lateral_move():
    lp, pts, lines = make()
    lp.place(0.0, 0.0, 0.0, 91.15, here=[1.0, 2.0, 80.0, 0.0, 0.0, 0.0])
    speeds = {n: v for n, _, v in moves(lines)}
    assert speeds['놓기: 쥔 채 올라감'] == speeds['놓기: 내려감'] == speeds['놓기: 올라감'] == lp.robot.vel_pick
    assert speeds['놓기: 목적지 위로'] == lp.robot.vel_move


def test_returns_to_scan_pose_when_asked():
    lp, pts, lines = make()
    lp.place(0.0, 0.0, 0.0, 91.15, here=[1.0, 2.0, 80.0, 0.0, 0.0, 0.0], back_to='P_SCAN_BOX1_0')
    assert 'P_SCAN_BOX1_0' in lines[-1]


def test_letter_ends_up_facing_letter_up_deg_for_picked_cube():
    # 11/25 실물에서 집은 "2": 글자 위쪽 base -21°, 스캔 rz -178.8°
    lp, pts, lines = make()
    plan = plan_grasp(-21.0, True, False, float(pts['PLACE_RZ_DEG']), float(pts['LETTER_UP_DEG']),
                      ref_rz_deg=-178.8)
    after = lp.expected_up_deg(-21.0, plan.final_rz, plan.place_rz)
    assert angle_diff(after, float(pts['LETTER_UP_DEG'])) < 1e-6          # 놓은 뒤 글자 위쪽 = -90° (사람 쪽에서 읽힘)


def test_each_segment_speed_can_be_set_separately():
    lp, pts, lines = make()
    pts._flat.update(VEL_LIFT=11, VEL_CARRY=22, VEL_PLACE_DOWN=5, VEL_PLACE_UP=33)
    lp.place(0.0, 0.0, 0.0, 91.15, here=[1.0, 2.0, 80.0, 0.0, 0.0, 0.0])
    assert [v for _, _, v in moves(lines)] == [11, 22, 5, 33]


def test_return_after_placing_has_its_own_speed():
    lp, pts, lines = make()
    pts._flat['VEL_RETURN'] = 44
    lp.place(0.0, 0.0, 0.0, 91.15, here=[1.0, 2.0, 80.0, 0.0, 0.0, 0.0], back_to='P_SCAN_BOX1_0')
    back = [line for line in lines if 'P_SCAN_BOX1_0' in line]
    assert back and back[-1].endswith('vel 44')
