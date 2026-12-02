# return_tray 시험. 로봇 대신 dry_run 인 RobotIO 를 쓰고, 로그로 움직인 순서를 본다.
# 실행: python3 -m pytest src/fr5_task/test/test_return_tray.py
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.points import Points                                          # noqa: E402
from fr5_task.letter_layout import layout                                  # noqa: E402
from fr5_task.return_tray import (BOX1_DROP_OFFSETS, DROP_APPROACH_DZ,       # noqa: E402
                                  DROP_CLEAR_MIN_MM, DROP_CLEAR_MM, GRIP_FAILED, NO_SPACE, NO_VISION, OK, STOPPED,
                                  ReturnTray, finger_free, near_rz, nearest)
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
    above = pts.pose('P_BOX2_DROP')
    above[2] += DROP_APPROACH_DZ
    assert all(abs(a - b) < 1e-6 for a, b in zip(robot.tcp_pose(), above))   # 마지막 큐브 뒤에는 탑 위로 돌아가지 않는다 (12/01)


# 탑 위로 돌아가는 것은 집을 층이 남았을 때만이다 (3층이면 두 번).
def test_goes_back_above_stack_only_when_layers_remain():
    tray, _, _, lines = make()
    assert tray.return_stack(3).ok
    assert sum('(복귀)' in line for line in lines) == 2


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


# 공급이 집었던 자리(pick_history)를 주면 뒤에서부터 그 자리에 놓는다. 모자라면 P_BOX2_DROP 쪽 자리를 쓴다.
def test_drops_at_pick_history_from_the_back():
    tray, _, pts, lines = make()
    tray.return_stack(3, drop_xy=[(-200.0, -450.0), (-250.0, -500.0)])
    drops = [line for line in lines if '놓을 자리' in line and '위' not in line]
    z = float(pts['Z_TRAY_PICK']) + float(pts['DROP_HEIGHT'])
    assert f'[-250.0, -500.0, {z:.1f}' in drops[0]          # 마지막에 집은 자리부터
    assert f'[-200.0, -450.0, {z:.1f}' in drops[1]
    third = tray.drop_pose(2)
    assert f'[{third[0]:.1f}, {third[1]:.1f}' in drops[2]   # 기록이 모자라면 원래 자리


# 상자 2 모서리 실측값(BOX2_CORNER_CUBES)을 넣은 회수 객체. 실측 전이라 시험용 값이다 (270 mm 정사각).
BOX2 = [[-71.0, -684.0], [-341.0, -684.0], [-71.0, -416.0], [-341.0, -416.0]]


def make_box2():
    tray, robot, pts, lines = make()
    pts._flat['BOX2_CORNER_CUBES'] = BOX2
    return tray, pts, lines


# 로그에서 상자에 내려놓은 좌표 (x, y) 만 고른다.
def drop_xy_of(lines):
    return [tuple(float(v) for v in line.split('P[')[1].split(',')[:2])
            for line in lines if '놓을 자리' in line and '위' not in line and 'dry_run' in line]


# 탑 회수도 스캔 결과를 주면 상자 2 에서 큐브와 먼 곳에 놓는다. 움직이기 전에 자리를 다 정한다.
def test_stack_drops_at_widest_free_spots():
    tray, pts, lines = make_box2()
    cubes = [(-100.0, -440.0), (-150.0, -470.0), (-200.0, -450.0)]
    assert tray.return_stack(3, occupied=cubes).ok
    spots = drop_xy_of(lines)
    assert len(spots) == 3
    everything = cubes + spots
    assert all(nearest(x, y, [o for o in everything if o != (x, y)]) >= DROP_CLEAR_MM for x, y in spots)
    z = float(pts['Z_TRAY_PICK']) + float(pts['DROP_HEIGHT_CLEAR'])        # 확인한 자리라 낮게 놓는다
    assert float(pts['DROP_HEIGHT_CLEAR']) < float(pts['DROP_HEIGHT'])
    assert all(f', {z:.1f}, ' in line for line in lines if '놓을 자리' in line and '위' not in line)


# 놓는 높이 설정을 0 보다 작게 넣어도 바닥에서 집는 높이보다 아래로는 내려가지 않는다.
def test_checked_drop_never_goes_below_tray_pick_height():
    tray, pts, _ = make_box2()
    pts._flat['DROP_HEIGHT_CLEAR'] = -20
    assert tray.drop_pose_at(-200.0, -550.0, checked=True)[2] == float(pts['Z_TRAY_PICK'])
    assert tray.drop_pose_at(-200.0, -550.0)[2] == float(pts['Z_TRAY_PICK']) + float(pts['DROP_HEIGHT'])


# 상자 2 가 꽉 차 있으면 움직이지 않는다. 공급이 집었던 자리가 비어 있어도 거기로 되돌리지 않는다 (12/02).
def test_stack_stops_when_box_is_full_even_if_picked_spots_are_free():
    tray, pts, lines = make_box2()
    full = [(-71.0 - 40.0 * i, -684.0 + 40.0 * k) for i in range(7) for k in range(7)]
    took = [full[10], full[20]]
    assert tray.return_stack(2, drop_xy=took, occupied=[c for c in full if c not in took]).status == NO_SPACE
    assert tray.return_stack(2, drop_xy=took, occupied=full).status == NO_SPACE
    assert not any('dry_run' in line for line in lines)


# 모서리 실측값이 없으면 P_BOX2_DROP 쪽 고정 자리 중 빈 곳만 쓴다.
def test_stack_without_box_corners_uses_free_fixed_spots():
    tray, _, pts, lines = make()
    pts._flat.pop('BOX2_CORNER_CUBES', None)                # 실측값이 없는 경우를 본다
    home = pts.pose('P_BOX2_DROP')
    assert tray.return_stack(2, occupied=[(home[0] + 5.0, home[1])]).ok
    assert drop_xy_of(lines) == [(round(home[0] - 45.0, 1), round(home[1], 1)), (round(home[0] - 90.0, 1), round(home[1], 1))]
    assert all(f', {home[2]:.1f}, ' in line for line in lines if '놓을 자리' in line and '위' not in line)


# 상자 1 놓을 자리(P_BOX1_DROP, BOX1_DROP_OFFSETS)를 시험용 값으로 바꾼 points.yaml 로 회수 객체를 만든다.
# drop: 넣을 P_BOX1_DROP 줄. 빈 문자열이면 티칭 전처럼 비워 둔다. 실제 티칭값이 바뀌어도 시험은 그대로다.
def make_letters(tmp_path, drop='  P_BOX1_DROP: {p: [100.0, -580.0, 8.0, -2.5, 0.8, 3.0], user: 0}\n'):
    text = ''.join(line for line in open(POINTS, encoding='utf-8').read().splitlines(keepends=True)
                   if not line.strip().startswith(('P_BOX1_DROP:', 'BOX1_DROP_OFFSETS:', 'RETURN_PICK_Z:')))
    text = text.replace('mode1:\n', 'mode1:\n' + drop, 1)
    path = tmp_path / 'points.yaml'
    path.write_text(text, encoding='utf-8')
    pts = Points(str(path))
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    return ReturnTray(robot, pts, log=lines.append), pts, lines


# 배열과 같은 자리(letter_layout)를 뒤에서부터 집는다: 숫자 → 끝 글자 → 첫 글자.
def test_letters_return_from_the_back_at_layout_spots(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    result = tray.return_letters('RED', '1')
    assert result.ok and result.returned == [3, 2, 1, 0]
    slots = layout(pts, 'RED', '1')
    grabs = picks(lines)
    for grab, (label, x, y, z) in zip(grabs, reversed(slots)):
        assert f'[{x:.1f}, {y:.1f}, {z:.1f}' in grab


# 손목은 RETURN_RZ_DEG (위·아래 면을 잡는다). 판 위로는 관절 이동으로 간다.
def test_letters_grip_with_place_rz_and_go_by_joint_move(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    tray.return_letters('RED')
    rz = float(pts['RETURN_RZ_DEG'])            # 설정값이 PLACE_RZ_DEG 보다 먼저다
    assert len(picks(lines)) == 3 and all(f', {rz:.1f}] vel' in line for line in picks(lines))
    assert sum('IK-MoveJ' in line for line in lines) == 3
    assert sum('P_SCAN_BOX1_0' in line for line in lines) == 3


# 전부 되돌리면 P_HOME 에 가서 선다. 못 잡아서 멈추면 가지 않는다.
def test_letters_end_at_home_only_when_all_returned(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    assert tray.return_letters('RED', '1').ok
    assert 'P_HOME' in lines[-1]

    tray, pts, lines = make_letters(tmp_path)
    tray.robot.grip_ok = lambda: False
    assert tray.return_letters('RED').status == GRIP_FAILED
    assert not any('P_HOME' in line for line in lines)


# RETURN_RZ_DEG 가 없으면 배열과 같은 PLACE_RZ_DEG 로 집는다 (반 바퀴 반대는 J6 한계 근처라 쓰지 않는다).
def test_letters_fall_back_to_place_rz(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    del pts._flat['RETURN_RZ_DEG']
    tray.return_letters('RED')
    rz = float(pts['PLACE_RZ_DEG'])
    assert all(f', {rz:.1f}] vel' in line for line in picks(lines))


# 코드에 든 기본 자리는 벽(+y) 쪽으로 가지 않는다.
def test_default_drop_spots_stay_away_from_the_wall():
    assert all(dy <= 0 for _, dy in BOX1_DROP_OFFSETS)


# 상자 1 에 큐브를 pitch 간격으로 빽빽하게 깐 좌표. skip 에 든 자리는 비운다.
def packed_box(pts, pitch=40.0, skip=()):
    xs = sorted(c[0] for c in pts['BOX1_CORNER_CUBES'])
    ys = sorted(c[1] for c in pts['BOX1_CORNER_CUBES'])
    out = []
    x = xs[1]
    while x <= xs[2]:
        y = ys[1]
        while y <= ys[2]:
            if all(abs(x - sx) > 1 or abs(y - sy) > 1 for sx, sy in skip):
                out.append((x, y))
            y += pitch
        x += pitch
    return out


# 로그에서 상자에 내려놓은 줄만 고른다.
def drop_lines(lines):
    return [line for line in lines if '놓을 자리' in line and '위' not in line and 'dry_run' in line]


# 스캔 결과를 주면 상자 전체에서 큐브와 가장 먼 곳에 놓는다. 서로도 떨어져 있고 벽에도 붙지 않는다.
def test_letters_drop_at_widest_free_spots(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    cubes = [(100.0, -450.0), (150.0, -470.0), (200.0, -440.0)]
    assert tray.return_letters('RED', occupied=cubes).ok
    spots = [tuple(float(v) for v in line.split('P[')[1].split(',')[:2]) for line in drop_lines(lines)]
    assert len(spots) == 3
    everything = cubes + spots
    for spot in spots:
        assert min(nearest(spot[0], spot[1], [o for o in everything if o != spot]), 1e9) >= DROP_CLEAR_MM
    xs = sorted(c[0] for c in pts['BOX1_CORNER_CUBES'])
    ys = sorted(c[1] for c in pts['BOX1_CORNER_CUBES'])
    assert all(xs[1] < x < xs[2] and ys[1] < y < ys[2] for x, y in spots)


# 넓은 곳도 좁은 곳도 없으면 집었던 자리가 비어 있어도 거기로 되돌리지 않는다 (12/02).
def test_letters_do_not_go_back_to_picked_spot(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    spot = packed_box(pts)[20]
    cubes = packed_box(pts, skip=[spot])
    result = tray.return_letters('RED', only=[1], occupied=cubes, picked={1: (spot[0], spot[1], 165.8)})
    assert result.status == NO_SPACE
    assert not any('dry_run' in line for line in lines)


# 상자가 꽉 차 있으면 집었던 자리를 주든 안 주든 움직이지 않고 NO_SPACE 로 끝낸다.
def test_letters_stop_when_no_place_is_left(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    cubes = packed_box(pts)
    spot = cubes[20]
    assert tray.return_letters('RED', only=[1], occupied=cubes, picked={1: (spot[0], spot[1], 0.0)}).status == NO_SPACE
    assert tray.return_letters('RED', only=[1], occupied=cubes).status == NO_SPACE
    assert not any('dry_run' in line for line in lines)


# 손가락 축은 그대로 두고 기준 각도에서 90° 안쪽으로만 돈다.
def test_near_rz_keeps_finger_axis_and_turns_less_than_quarter():
    assert abs(near_rz(-14.2, -178.85) - 165.8) < 1e-6
    assert abs(near_rz(-93.0, -178.85) - (-93.0)) < 1e-6
    assert abs(near_rz(100.0, -178.85) - 100.0) < 1e-6     # -178.85 → 100 은 81.15° (반대쪽 -80 은 98.85°)


# 놓을 자리는 P_BOX1_DROP 에서 벌린 7곳이고 서로 겹치지 않는다.
def test_letters_drop_at_seven_separate_spots(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    assert tray.return_letters('ORANGE', '2').ok
    home = pts.pose('P_BOX1_DROP')
    drops = [line for line in lines if '놓을 자리' in line and '위' not in line]
    assert len(drops) == 7
    for line, (dx, dy) in zip(drops, BOX1_DROP_OFFSETS):
        assert f'[{home[0] + dx:.1f}, {home[1] + dy:.1f}, {home[2]:.1f}' in line


# only 로 고른 자리만 되돌린다 (배열이 중간에 멈췄을 때).
def test_letters_only_chosen_slots(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    result = tray.return_letters('GREEN', '1', only=[0, 3])
    assert result.returned == [3, 0]


# 못 잡은 자리가 0 번이어도 결과에 남는다.
def test_letters_failed_slot_zero_is_reported(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    tray.robot.grip_ok = lambda: False
    result = tray.return_letters('RED', only=[0])
    assert result.status == GRIP_FAILED and result.failed_layer == 0


# 티칭값이 없으면 움직이기 전에 알려 준다.
def test_letters_need_teaching_values(tmp_path):
    tray, _, lines = make_letters(tmp_path, drop='')
    try:
        tray.return_letters('RED')
    except KeyError as e:
        assert 'P_BOX1_DROP' in str(e)
        assert not lines
        return
    raise AssertionError('P_BOX1_DROP 이 없는데 움직였다')


# 글자 수가 한도를 넘으면 움직이기 전에 막는다.
def test_letters_reject_too_long_word(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    try:
        tray.return_letters('ORANGES')
    except ValueError:
        assert not lines
        return
    raise AssertionError('7글자를 받았다')


# 탑도 집기 전에는 그리퍼를 100% 로 벌린다. 상자에 놓을 때 여는 폭은 그대로 GRIP_OPEN_PCT (70%).
def test_stack_opens_fully_before_pick_but_not_at_drop():
    tray, _, pts, lines = make()
    tray.return_stack(2)
    before_pick = [lines[i - 1] for i, line in enumerate(lines) if '(집기)' in line]
    assert len(before_pick) == 2 and all('gripper open: 100.0%' in line for line in before_pick)
    at_drop = [line for line in lines if 'gripper open' in line and 'speed 10' in line]
    assert len(at_drop) == 2 and all(f"{pts['GRIP_OPEN_PCT']}%" in line for line in at_drop)


# 판 1 의 글자도 그리퍼를 100% 로 벌리고 집는다.
def test_letters_open_wider_before_pick(tmp_path):
    tray, pts, lines = make_letters(tmp_path)
    tray.return_letters('RED')
    opens = [line for line in lines if 'gripper open' in line and 'speed 10' not in line]
    assert len(opens) == 3 and all('100.0%' in line for line in opens)


# 쥐고 있는 큐브를 상자 2 의 빈 곳 가운데에 놓는다 (상자 2 안에서 옮기기 시험). 낮은 높이에서 놓는다.
def test_drop_held_cube_at_centre_of_free_space_in_box2():
    tray, pts, lines = make_box2()
    assert tray.drop_held_in_box2(lambda: []) == OK                     # 빈 상자면 한가운데
    (x, y), = drop_xy_of(lines)
    xs, ys = sorted(c[0] for c in BOX2), sorted(c[1] for c in BOX2)
    assert abs(x - (xs[1] + xs[2]) / 2) <= 5 and abs(y - (ys[1] + ys[2]) / 2) <= 5
    z = float(pts['Z_TRAY_PICK']) + float(pts['DROP_HEIGHT_CLEAR'])
    assert any(f', {z:.1f}, ' in line for line in lines if '놓을 자리:' in line)


# 놓을 곳이 없거나 카메라 답이 없으면 놓지 않고 상태만 돌려준다. 집었던 자리가 비어 있어도 같다 (12/02).
def test_drop_held_cube_reports_when_no_place():
    full = [(-71.0 - 40.0 * i, -684.0 + 40.0 * k) for i in range(7) for k in range(7)]
    spot = full[24]
    tray, pts, lines = make_box2()
    assert tray.drop_held_in_box2(lambda: [c for c in full if c != spot], back=spot) == NO_SPACE
    assert tray.drop_held_in_box2(lambda: full, back=spot) == NO_SPACE
    assert tray.drop_held_in_box2(lambda: None, back=spot) == NO_VISION
    assert not any('dry_run' in line for line in lines)


# 손가락이 내려갈 자리: 닫히는 축 방향으로는 45 mm, 그 옆으로는 손가락 폭만큼만 비어 있으면 된다.
def test_finger_free_looks_along_the_closing_axis_only():
    assert not finger_free((0.0, 0.0), [(40.0, 0.0)], 0.0)       # 축 방향 40 mm: 손가락이 닿는다
    assert finger_free((0.0, 0.0), [(0.0, 38.0)], 0.0)           # 옆으로 38 mm: 손가락과 상관없다
    assert finger_free((0.0, 0.0), [(40.0, 0.0)], 90.0)          # 축을 90° 돌리면 반대가 된다
    assert not finger_free((0.0, 0.0), [(0.0, 38.0)], 90.0)
    assert finger_free((0.0, 0.0), [(46.0, 0.0)], 0.0)           # 45 mm 넘으면 축 방향도 된다


# 상자 2 에 x 방향 줄을 76 mm 간격으로 채운다. 줄 사이 한가운데는 양쪽 줄에서 38 mm 라 45 mm 자리는 없다.
def rows_76():
    return [(-71.0 - 30.0 * i, y) for i in range(10) for y in (-684.0, -608.0, -532.0, -456.0)]


# 45 mm 자리가 없으면 35 mm 자리를 쓴다. 손가락이 x 방향으로 벌어지면 줄 사이에 들어간다 (12/02).
def test_stack_uses_tight_spot_when_no_wide_spot():
    tray, pts, lines = make_box2()
    cubes = rows_76()
    assert tray.return_stack(1, occupied=cubes).ok
    (x, y), = drop_xy_of(lines)
    assert DROP_CLEAR_MIN_MM <= nearest(x, y, cubes) < DROP_CLEAR_MM
    assert finger_free((x, y), cubes, float(pts['GRIP_AXIS_DEG']))
    assert any('좁은 빈 곳' in line for line in lines)


# 손가락이 줄 쪽(y 방향)으로 벌어지면 35 mm 자리도 쓰지 않는다. 집었던 자리도 없으니 움직이지 않는다.
def test_tight_spot_is_skipped_when_fingers_would_hit():
    tray, pts, lines = make_box2()
    pts._flat['GRIP_AXIS_DEG'] = 90
    assert tray.return_stack(1, occupied=rows_76()).status == NO_SPACE
    assert not any('dry_run' in line for line in lines)


# 넓은 곳을 먼저 다 쓰고, 모자란 만큼만 좁은 곳을 쓴다. 맨 아래 줄만 96 mm 띄워 넓은 곳을 조금 만든다.
def test_wide_spots_first_then_tight_spots():
    tray, pts, _ = make_box2()
    cubes = [(x, -436.0 if y == -456.0 else y) for x, y in rows_76()]
    chosen = tray.choose_spots(list(range(8)), cubes, BOX2, [], {}, '층', rz=pts.pose('P_BOX2_DROP')[5])
    kinds = [how for _, _, _, how in chosen]
    assert 'WIDE' in kinds and 'TIGHT' in kinds
    assert kinds == sorted(kinds, key=lambda k: k != 'WIDE')            # 넓은 곳이 앞에 온다
    taken = list(cubes)
    for x, y, rz, how in chosen:
        gap = nearest(x, y, taken)
        assert gap >= (DROP_CLEAR_MM if how == 'WIDE' else DROP_CLEAR_MIN_MM)
        assert rz is None                                               # 손목은 돌리지 않는다
        taken.append((x, y))
