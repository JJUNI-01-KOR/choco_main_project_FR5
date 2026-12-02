# cube_tracker 시험.  실행: python3 -m pytest src/fr5_gui/test/test_cube_tracker.py
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_gui.cube_tracker import CubeTracker, parse_scan, pose      # noqa: E402

AREAS = {'box1': (0.0, 300.0, -700.0, -400.0), 'box2': (-400.0, -100.0, -700.0, -400.0)}
BOX1 = [{'label': 'R', 'x': 100, 'y': -500, 'z': 0, 'yaw': 30},
        {'label': 'E', 'x': 200, 'y': -600, 'z': 0, 'yaw': 0}]


# 손끝 자세: 아래를 보는 그리퍼가 (x, y, z) 에 있고 yaw 만큼 돌아 있다.
def tcp(x, y, z, yaw=0.0):
    return pose(x, y, z, yaw)


def tracker():
    t = CubeTracker(ok_range=(55, 60), areas=AREAS)
    t.set_scan('box1', BOX1)
    return t


def labels(t):
    return sorted(c.label for c in t.cubes)


def find(t, label):
    return next(c for c in t.cubes if c.label == label)


def test_scan_adds_cubes_with_kind_and_pose():
    t = tracker()
    t.set_scan('box2', [{'label': 'red', 'x': -200, 'y': -500, 'z': 0, 'yaw': 45}])
    assert labels(t) == ['E', 'R', 'red']
    assert find(t, 'R').kind == 'letter' and find(t, 'red').kind == 'color'
    assert np.allclose(find(t, 'R').T, pose(100, -500, 0, 30))


def test_rescan_replaces_only_that_area():
    t = tracker()
    t.set_scan('box2', [{'label': 'red', 'x': -200, 'y': -500, 'z': 0, 'yaw': 0}])
    t.set_scan('box1', [{'label': 'Y', 'x': 50, 'y': -450, 'z': 0, 'yaw': 0}])
    assert labels(t) == ['Y', 'red']


def test_grip_ok_attaches_nearest_cube_and_it_follows_the_hand():
    t = tracker()
    t.update(tcp(102, -498, 0, 30), 100.0)
    got = t.grip_result(True)
    assert got.label == 'R' and t.held is got
    t.update(tcp(-600, 100, 200, 120), 57.0)
    # 손끝이 옮겨 간 만큼 큐브도 간다: 잡을 때 어긋나 있던 (-2, +2) 는 손끝 좌표계에서 그대로 남는다
    assert np.allclose(got.T[:3, 3], (tcp(-600, 100, 200, 120) @ np.linalg.inv(tcp(102, -498, 0, 30))
                                      @ pose(100, -500, 0, 30))[:3, 3])
    assert np.isclose(np.degrees(np.arctan2(got.T[1, 0], got.T[0, 0])), 120.0)


def test_grip_fail_leaves_cube_in_place():
    t = tracker()
    t.update(tcp(100, -500, 0), 100.0)
    assert t.grip_result(False) is None and t.held is None
    t.update(tcp(-600, 100, 200), 53.0)
    assert np.allclose(find(t, 'R').T, pose(100, -500, 0, 30))


def test_open_releases_cube_where_the_hand_is():
    t = tracker()
    t.update(tcp(100, -500, 0, 30), 100.0)
    t.grip_result(True)
    t.update(tcp(-600, 100, 5, 180), 57.0)
    t.update(tcp(-600, 100, 5, 180), 70.0)          # 범위(55~60)보다 충분히 열림
    assert t.held is None
    assert np.allclose(find(t, 'R').T, pose(-600, 100, 5, 180))
    t.update(tcp(-600, 100, 200, 180), 70.0)        # 손이 떠나도 큐브는 그 자리
    assert np.allclose(find(t, 'R').T[:3, 3], (-600, 100, 5))


def test_held_cube_survives_a_rescan_of_its_box():
    t = tracker()
    t.update(tcp(100, -500, 0), 100.0)
    t.grip_result(True)
    t.set_scan('box1', [{'label': 'E', 'x': 200, 'y': -600, 'z': 0, 'yaw': 0}])
    assert labels(t) == ['E', 'R'] and t.held.label == 'R'


def test_cube_returned_to_box_is_replaced_by_next_scan_of_that_box():
    t = tracker()
    t.update(tcp(100, -500, 0), 100.0)
    t.grip_result(True)
    t.update(tcp(-600, 100, 5), 57.0)
    t.update(tcp(-600, 100, 5), 70.0)               # 판 위에 놓음 (어느 상자도 아님)
    t.set_scan('box1', [])
    assert labels(t) == ['R']                       # 판 위 큐브는 상자 스캔에 지워지지 않는다
    t.update(tcp(-600, 100, 5), 100.0)
    t.grip_result(True)
    t.update(tcp(150, -550, 0), 57.0)
    t.update(tcp(150, -550, 0), 70.0)               # 상자 1 안에 되돌림
    t.set_scan('box1', [{'label': 'R', 'x': 151, 'y': -549, 'z': 0, 'yaw': 10}])
    assert labels(t) == ['R'] and np.allclose(find(t, 'R').T[:3, 3], (151, -549, 0))


def test_grab_with_no_cube_nearby_makes_an_unknown_cube():
    t = tracker()
    t.update(tcp(-90, 345, 70, 90), 100.0)          # 벨트 끝: 스캔된 큐브가 없다
    got = t.grip_result(True)
    assert got.kind == 'unknown' and len(t.cubes) == 3
    assert np.allclose(got.T[:3, 3], (-90, 345, 70))


def test_clear_outside_removes_cubes_on_plates_but_keeps_boxes():
    t = tracker()
    t.update(tcp(100, -500, 0), 100.0)
    t.grip_result(True)
    t.update(tcp(-600, 100, 5), 70.0)
    t.clear_outside()
    assert labels(t) == ['E']


# /task/grip 이 오지 않을 때: 그리퍼 % 만으로 판정한다
# 손끝 자세와 그리퍼 값을 0.05초 간격으로 넣는다 (실물의 /joint_states 와 같은 간격). pcts 의 값마다 한 번.
def feed(t, clock, x, y, z, rz, pcts, **kw):
    for pct in pcts:
        clock[0] += 0.05
        t.update(tcp(x, y, z, rz), pct, now=clock[0], **kw)


def test_without_grip_topic_settling_in_range_grabs():
    t, clock = tracker(), [0.0]
    feed(t, clock, 100, -500, 80, 30, [100.0] * 3)              # 큐브 위
    feed(t, clock, 100, -500, 0, 30, [100.0] * 3)               # 내려감
    feed(t, clock, 100, -500, 0, 30, [80.0, 62.0, 57.2] + [57.0] * 4)
    assert t.held is None                                       # 범위에 들어온 지 0.4초가 안 됐다
    feed(t, clock, 100, -500, 0, 30, [57.0] * 6)
    assert t.held is not None and t.held.label == 'R'


def test_without_grip_topic_closing_past_range_is_a_miss():
    t = tracker()
    for pct in (100.0, 80.0, 58.0, 53.2, 53.0, 53.0):   # 58 을 스쳐 지나 53 에서 멈춤
        t.update(tcp(100, -500, 0, 30), pct)
    assert t.held is None


def test_pct_grab_needs_an_open_gripper_first():
    t = tracker()
    for pct in (100.0, 57.0, 57.0):
        t.update(tcp(100, -500, 0), pct)
    t.update(tcp(-600, 100, 5), 70.0)               # 놓음
    for _ in range(3):
        t.update(tcp(-600, 100, 5), 70.0)
    assert t.held is None


def test_version_changes_only_when_something_changed():
    t = tracker()
    v = t.version
    t.update(tcp(0, 0, 300), 100.0)
    assert t.version == v                           # 아무것도 쥐지 않고 움직이기만 함
    t.update(tcp(100, -500, 0), 100.0)
    t.grip_result(True)
    assert t.version > v


def test_parse_scan_reads_json_and_rejects_bad_text():
    area, items = parse_scan('{"area": "box1", "cubes": [{"label": "Y", "x": 1, "y": 2, "z": 3, "yaw": 90}]}')
    assert area == 'box1' and items == [{'label': 'Y', 'x': 1.0, 'y': 2.0, 'z': 3.0, 'yaw': 90.0}]
    assert parse_scan('{"area": "box2", "cubes": [{"label": "red", "x": 1, "y": 2}]}')[1][0]['yaw'] == 0.0
    for bad in ('not json', '{"cubes": []}', '{"area": "box1", "cubes": [{"x": 1}]}', '[]'):
        with pytest.raises(ValueError):
            parse_scan(bad)


# 12/01 실물: 그리퍼 값이 늦게 와서, 잡힌 줄 알았을 때는 손이 이미 올라가 있었다.
# 큐브는 손이 가장 낮았던(집은) 자세 기준으로 붙어야 한다. 그래야 손끝 아래에 매달려 보이지 않는다.
def test_grab_noticed_after_the_hand_went_up_still_holds_the_cube_between_fingers():
    t, clock = tracker(), [0.0]
    feed(t, clock, 100, -500, 80, 30, [80.0])           # 큐브 위
    feed(t, clock, 100, -500, -11.3, 30, [80.0])        # 집는 높이 (큐브 중심이 손끝보다 11.3 위)
    feed(t, clock, 100, -500, 5, 30, [70.0])            # 값은 아직 닫히는 중인데 손은 올라가고 있다
    for z in (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 23.0, 24.0):
        feed(t, clock, 100, -500, z, 30, [57.0])
    assert t.held is not None and t.held.label == 'R'
    assert np.allclose(t.held.T[:3, 3], (100, -500, 24.0 + 11.3))


# 연 것을 늦게 알아도 큐브는 손이 가장 낮았던(놓은) 자리에 남는다. 손을 따라 올라가 떠 있지 않는다.
def test_release_noticed_after_the_hand_went_up_leaves_the_cube_where_it_was_put():
    t = tracker()
    t.update(tcp(100, -500, -11.3, 30), 100.0)
    t.grip_result(True)
    t.update(tcp(-600, 100, 200, 0), 57.0)              # 판 위로 옮김
    t.update(tcp(-600, 100, -11.3, 0), 57.0)            # 내려놓는 높이
    for z in (0.0, 15.0, 30.0):
        t.update(tcp(-600, 100, z, 0), 57.0)            # 값은 아직 쥔 채인데 손은 올라가고 있다
    t.update(tcp(-600, 100, 40, 0), 90.0)
    assert t.held is None
    assert np.allclose(find(t, 'R').T[:3, 3], (-600, 100, 0.0))


# 탑에서 집을 때는 맨 위 큐브가 붙는다 (아래 큐브가 손끝에 더 가깝지 않게, 쥔 큐브 중심 자리에서 가까운 것을 고른다).
def test_grab_on_a_stack_takes_the_top_cube():
    t = CubeTracker(ok_range=(55, 60), areas=AREAS)
    t.set_scan('plate', [{'label': 'red', 'x': 0, 'y': 0, 'z': 12.5, 'yaw': 0},
                         {'label': 'blue', 'x': 0, 'y': 0, 'z': 37.5, 'yaw': 0}])
    t.update(tcp(0, 0, 26.2, 0), 80.0)                  # 위 큐브를 집는 높이 (손끝이 아래 큐브 윗면 위 1.2)
    assert t.grip_result(True).label == 'blue'


def yaw_of(T):
    return float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))


# 재잡기(12/01 실물, 글자 R): 같은 자리에 두 번 내려간다. 한 번은 큐브를 내려놓으러(손목 91°), 한 번은 다시 집으러(손목 6°).
# 다시 집을 때의 자세를 집은 자세로 봐야 한다. 앞서 내려놓던 자세가 조금 더 낮았어도 그것을 고르면 안 된다
# (고르면 큐브가 두 손목 각도의 차이만큼 돌아간 채 손에 붙는다: 화면에서 R 만 누워 보였다).
@pytest.mark.parametrize('first_lower', [0.0, 0.05, 0.3])
def test_regrasp_at_same_spot_keeps_cube_orientation(first_lower):
    t = CubeTracker(ok_range=(55, 60), areas=AREAS)
    t.set_scan('box1', [{'label': 'R', 'x': 140, 'y': -520, 'z': 11, 'yaw': 85}])
    now = [0.0]

    def go(x, y, z, rz, pct, n=3):
        for _ in range(n):
            now[0] += 0.2
            t.update(tcp(x, y, z, rz), pct, now=now[0])

    go(140, -520, 80, 86.5, 80); go(140, -520, 0, 86.5, 80); go(140, -520, 0, 86.5, 57); go(140, -520, 80, 86.5, 57)
    assert t.held is not None and t.held.label == 'R'
    # 재잡기 자리에 손목 91.1° 로 내려놓고 올라간다
    go(-540, 14, 250, 91.1, 57); go(-540, 14, -3 - first_lower, 91.1, 57); go(-540, 14, -3 - first_lower, 91.1, 80)
    go(-540, 14, 250, 91.1, 80)
    assert t.held is None
    placed = yaw_of(next(c for c in t.cubes if c.label == 'R').T)
    # 손목을 5.7° 로 돌려 같은 자리로 다시 내려가 집는다 (8초 안)
    go(-540, 14, 250, 5.7, 80); go(-540, 14, -3, 5.7, 80); go(-540, 14, -3, 5.7, 57); go(-540, 14, 80, 5.7, 57)
    assert t.held is not None and t.held.label == 'R'
    assert yaw_of(t.held.T) == pytest.approx(placed, abs=0.01)          # 집었다고 큐브가 돌지 않는다
    # 판 위 자리에 손목 91.1° 로 놓는다: 큐브는 손목이 돈 만큼(85.4°)만 더 돈다
    go(-611, 118, 250, 91.1, 57); go(-611, 118, -3, 91.1, 57); go(-611, 118, -3, 91.1, 80); go(-611, 118, 250, 91.1, 80)
    final = yaw_of(next(c for c in t.cubes if c.label == 'R').T)
    assert (final - (placed + 85.4) + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=0.01)


# 집은 자리에 그대로 도로 내려놓을 때(집었다가 제자리에 놓기)도 놓인 자리는 놓을 때의 자세다.
def test_put_back_at_same_spot_uses_the_release_pose():
    t = tracker()
    now = [0.0]

    def go(x, y, z, rz, pct, n=3):
        for _ in range(n):
            now[0] += 0.2
            t.update(tcp(x, y, z, rz), pct, now=now[0])

    go(100, -500, 80, 0, 80); go(100, -500, -0.3, 0, 80); go(100, -500, -0.3, 0, 57); go(100, -500, 80, 0, 57)
    before = yaw_of(t.held.T)
    go(100, -500, 80, 40, 57); go(100, -500, 0, 40, 57); go(100, -500, 0, 40, 80); go(100, -500, 80, 40, 80)
    cube = next(c for c in t.cubes if c.label == 'R')
    assert yaw_of(cube.T) == pytest.approx(before + 40.0, abs=0.01)     # 쥐고 40° 돌려 놓았으면 큐브도 40° 돈다



# ---------------------------------------------------------------- 밀기 (12/02 실물: 회색 큐브가 생겨 공중에 떴다)
# 그리퍼 값은 관절 값보다 드물게 바뀐다: 같은 값이 세 번씩 온다 (실물에서 지나가는 중에도 같은 값이 이어졌다).
def stale(values, repeat=3):
    return [v for v in values for _ in range(repeat)]


# 밀려고 스캔 자세에서 손가락을 0 % 로 닫을 때 값이 성공 범위(55~60)를 지나간다. 잡은 것이 아니다.
def test_closing_to_push_at_scan_height_is_not_a_grab():
    t, clock = tracker(), [0.0]
    feed(t, clock, 150, -550, 400, -90, [80.0] * 5)
    feed(t, clock, 150, -550, 400, -90, stale([72.0, 64.0, 58.0, 56.0, 48.0, 30.0, 10.0, 0.0]))
    assert t.held is None and [c.kind for c in t.cubes] == ['letter', 'letter']
    # 닫은 채 내려가 40 mm 밀고 올라온다
    feed(t, clock, 230, -470, 100, 30, [0.0] * 5); feed(t, clock, 230, -470, 3, 30, [0.0] * 5)
    feed(t, clock, 260, -445, 3, 30, [0.0] * 5); feed(t, clock, 260, -445, 100, 30, [0.0] * 5)
    # 다음 집기를 하려고 벌릴 때도 범위를 지나간다
    feed(t, clock, 260, -445, 100, 30, stale([10.0, 30.0, 48.0, 56.0, 58.0, 64.0, 72.0, 80.0]))
    assert t.held is None and all(c.kind != 'unknown' for c in t.cubes)


# 높은 데서 값이 범위 안에 오래 머물러도 (천천히 지나가도) 손이 내려온 적이 없으면 잡은 것이 아니다.
def test_value_in_range_without_coming_down_is_not_a_grab():
    t, clock = tracker(), [0.0]
    feed(t, clock, 150, -550, 400, -90, [80.0] * 3 + [57.0] * 20)
    assert t.held is None and all(c.kind != 'unknown' for c in t.cubes)


# 밀기 상태에서는 부르는 쪽(GUI)이 막는다. 내려가서 값이 범위 안에 멈춰 있어도 잡지 않는다.
def test_no_grab_while_the_caller_blocks_it():
    t, clock = tracker(), [0.0]
    feed(t, clock, 100, -500, 80, 30, [80.0] * 3, can_grab=False)
    feed(t, clock, 100, -500, 0, 30, [57.0] * 20, can_grab=False)
    assert t.held is None
    feed(t, clock, 100, -500, 0, 30, [57.0] * 12)               # 막지 않으면 그때부터 다시 재서 잡는다
    assert t.held is not None and t.held.label == 'R'
