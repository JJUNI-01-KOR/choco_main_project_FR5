# fake_plan 시험. 가짜 주문 순서를 큐브 추적(cube_tracker)에 그대로 흘려 넣어, 화면에 그려질 큐브가
# 제자리에 놓이는지 본다.  실행: python3 -m pytest src/fr5_gui/test/test_fake_plan.py
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_gui.robot_model import RobotModel, find_description      # noqa: E402

DESC = find_description()
try:
    from fr5_task.letter_layout import layout
    from fr5_task.points import Points
    PTS = Points()
except Exception:       # fr5_task 를 찾지 못하면 건너뛴다
    PTS = None
pytestmark = pytest.mark.skipif(DESC is None or PTS is None, reason='fairino_description 또는 fr5_task 가 없다')

AREAS = {'box1': (37.5, 337.5, -700.0, -400.0), 'box2': (-362.5, -62.5, -700.0, -400.0)}


@pytest.fixture(scope='module')
def planner():
    from fr5_gui.fake_plan import Planner
    return Planner(RobotModel(DESC), PTS)


# 단계 목록을 GUI 가 받는 순서대로 큐브 추적에 넣는다. 다 만들고 정리하기를 기다리는 때의 큐브를 따로 돌려준다.
def play(planner, steps):
    from fr5_gui.cube_tracker import CubeTracker
    t = CubeTracker((55, 60), AREAS)
    q, pct, built, homes = planner.home, 100.0, None, 0
    for s in steps:
        if s['kind'] == 'move':
            q = s['q']
        elif s['kind'] == 'grip':
            for mid in np.linspace(pct, s['pct'], 5):       # 그리퍼가 움직이는 동안의 표본
                t.update(planner.tcp(q), float(mid))
            pct = s['pct']
            if s['result'] is not None:
                t.grip_result(s['result'])
        elif s['kind'] == 'scan':
            t.set_scan(s['area'], s['cubes'])
        elif s['kind'] == 'state' and s['state'] == 'HOME':
            homes += 1
        if s['kind'] == 'wait_clear' and built is None:      # 다 만들고 정리하기를 기다리는 때
            built = [(c.label, c.T.copy()) for c in t.cubes if c.area is None]
        t.update(planner.tcp(q), pct)
    return t, built


def yaw(T):
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


def states(steps):
    return [s['state'] for s in steps if s['kind'] == 'state']


def test_order_runs_letters_then_stack_then_returns(planner):
    st = states(planner.plan('RED2', ['red', 'red']))
    assert st[0] == 'M1_SCAN' and st[-1] == 'IDLE'
    assert st.index('M1_PLACE') < st.index('M2_STACK') < st.index('M2_RETURN') < st.index('M1_RETURN')


def test_letters_land_on_their_slots_facing_the_user(planner):
    t, built = play(planner, planner.plan('RED2', ['red', 'red']))
    on_plate = {label: T for label, T in built if label in 'RED2'}
    for ch, x, y, _ in layout(PTS, 'RED', '2'):
        assert np.allclose(on_plate[ch][:2, 3], (x, y), atol=1.5), ch
        assert abs((yaw(on_plate[ch]) - 180.0 + 180.0) % 360.0 - 180.0) < 1.5, ch     # 글자 위가 -Y


def test_stack_is_square_and_one_pitch_apart(planner):
    t, built = play(planner, planner.plan('RED2', ['red', 'red']))
    reds = sorted((T for label, T in built if label == 'red'), key=lambda T: T[2, 3])
    assert len(reds) == 2
    for T in reds:
        assert np.allclose(T[:2, 3], PTS.pose('P_STACK2')[:2], atol=1.5)
        assert abs((yaw(T) + 45.0) % 90.0 - 45.0) < 1.5                 # 판과 나란히
    assert abs(reds[1][2, 3] - reds[0][2, 3] - PTS['STACK_PITCH']) < 1.5


def test_everything_is_back_in_its_box_at_the_end(planner):
    t, _ = play(planner, planner.plan('RED2', ['red', 'red']))
    assert t.held is None
    assert all(c.area is not None for c in t.cubes)
    assert sorted(c.label for c in t.cubes if c.area == 'box1' and c.label in 'RED2') == ['2', 'D', 'E', 'R']
    assert sum(c.label == 'red' for c in t.cubes if c.area == 'box2') == 2


def test_returned_cubes_keep_clear_of_the_others(planner):
    t, _ = play(planner, planner.plan('RED2', ['red', 'red']))
    for area in ('box1', 'box2'):
        xy = [c.T[:2, 3] for c in t.cubes if c.area == area]
        gaps = [np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1:]]
        assert min(gaps) > 30.0, area                                   # 큐브(25 mm)끼리 겹치지 않는다


def test_upside_down_letter_is_put_down_and_regrasped(planner):
    st = states(planner.plan('RED2', ['red', 'red']))
    assert 'M1_FIX' in st           # 가짜 상자 1 의 E 는 거의 거꾸로 놓여 있다


def test_shortage_takes_a_cube_from_the_belt(planner):
    steps = planner.plan('RED2', ['red', 'red'], shortage=1)
    assert 'M2_WAIT_END' in states(steps) and any(s['kind'] == 'scan' and s['area'] == 'belt' for s in steps)
    t, built = play(planner, steps)
    assert sum(label == 'red' for label, _ in built) == 2


def test_a_missed_grab_is_retried(planner):
    steps = planner.plan('RED2', ['red', 'red'], miss=1)
    assert [s['result'] for s in steps if s['kind'] == 'grip'].count(False) == 1
    t, built = play(planner, steps)
    assert len(built) == 6          # 못 잡은 뒤에도 글자 4개와 탑 2층이 다 놓인다


def test_single_layer_and_long_word(planner):
    t, built = play(planner, planner.plan('YELLOW1', ['yellow']))
    assert sorted(label for label, _ in built) == sorted(list('YELLOW1') + ['yellow'])


def test_other_color_from_belt_goes_to_box2_and_the_next_one_is_stacked(planner):
    steps = planner.plan('RED3', ['red'] * 3, box=1, belt=['red', 'green', 'red'])
    assert states(steps).count('M2_WAIT_END') == 3 and 'ERROR' not in states(steps)
    t, built = play(planner, steps)
    assert sum(label == 'red' for label, _ in built) == 3           # 상자 1개 + 벨트 2개
    assert all(label != 'green' for label, _ in built)              # 초록은 판에 오지 않는다
    box2 = [c.label for c in t.cubes if c.area == 'box2']
    assert box2.count('green') == 2 and box2.count('red') == 3      # 걸러낸 초록과 회수한 빨강이 상자 2 에 있다


def test_belt_running_out_reports_error_and_still_returns_everything(planner):
    steps = planner.plan('RED3', ['red'] * 3, box=1, belt=['green'])
    st = states(steps)
    assert 'ERROR' in st and st[-1] == 'IDLE' and st.index('ERROR') < st.index('M2_RETURN')
    assert '벨트에 큐브가 없음' in next(s['warning'] for s in steps if s.get('state') == 'ERROR')
    t, _ = play(planner, steps)
    assert t.held is None and all(c.area is not None for c in t.cubes)


# 다 만들면 대기 자리(P_END_WAIT)로 가서 WAIT_CLEAR 로 서고, 정리하기를 기다린 뒤에 회수한다 (12/02).
def test_built_order_waits_for_cleanup_at_end_wait_pose(planner):
    steps = planner.plan('RED1', ['red'])
    kinds = [s['kind'] for s in steps]
    i = kinds.index('wait_clear')
    assert steps[i - 1] == {'kind': 'state', 'state': 'WAIT_CLEAR', 'warning': ''}
    assert steps[i - 2]['kind'] == 'move' and list(steps[i - 2]['q']) == list(planner.end_wait)
    after = [s['state'] for s in steps[i:] if s['kind'] == 'state']
    assert after[0] == 'M2_RETURN' and after[-2:] == ['HOME', 'IDLE']


# 오류로 끝나면(벨트에 큐브 없음) 기다리지 않고 바로 회수한다.
def test_failed_order_does_not_wait_for_cleanup(planner):
    steps = planner.plan('RED2', ['red', 'red'], box=1, belt=[])
    assert 'wait_clear' not in [s['kind'] for s in steps]
