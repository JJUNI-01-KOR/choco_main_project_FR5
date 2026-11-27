# letter_cycle 시험: 집기·놓기·스캔을 가짜로 두고, 나열 뒤 회수로 넘어가는 순서와 멈추는 조건을 본다.
# 실행: python3 -m pytest src/fr5_task/test/test_letter_cycle.py
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.letter_cycle import run_cycle                  # noqa: E402
from fr5_task.points import Points                           # noqa: E402
from fr5_task.return_tray import NO_SPACE, NO_VISION, ReturnTray     # noqa: E402
from fr5_task.robot_io import RobotIO                        # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')


# 정해 준 순서대로 글자를 "집는" 가짜 집기. 순서가 다 떨어지면 못 찾은 것으로 답한다.
class Picker:
    carry_pose = [0.0] * 6

    def __init__(self, order, spots=()):
        self.order, self.spots = list(order), list(spots)

    # spots: 집을 때마다 차례로 쓸 "집은 자리" (x, y). 없으면 (0, 0).
    def pick(self, needed):
        if not self.order:
            return SimpleNamespace(ok=False, status='NOT_FOUND')
        x, y = self.spots.pop(0) if self.spots else (0.0, 0.0)
        return SimpleNamespace(ok=True, status='OK', label=self.order.pop(0), place_rz=91.15,
                               x=x, y=y, final_rz=-93.0, regrasped=False)


class Placer:
    def place(self, x, y, z, rz, here=None, back_to=None):
        pass


# 한 바퀴를 돌린다. cubes: 스캔이 돌려줄 상자 1 의 큐브 [(x, y)] (None 이면 카메라 답 없음). answer: 사람의 답.
# cubes 가 함수면 스캔할 때마다 (몇 번째 스캔인지 1 부터) 를 주고 부른다.
def run(order, cubes=(), answer='', word='RED', digit='1', spots=()):
    count = []
    if callable(cubes):
        scene = cubes

        def cubes_now():
            count.append(1)
            return scene(len(count))
    else:
        cubes_now = lambda: cubes                           # noqa: E731
    return _run(order, cubes_now, answer, word, digit, spots)


def _run(order, cubes_now, answer, word, digit, spots):
    pts = Points(POINTS)
    lines, asked = [], []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    tray = ReturnTray(robot, pts, log=lines.append)

    def scan():
        cubes = cubes_now()
        return None if cubes is None else [SimpleNamespace(x=x, y=y) for x, y in cubes]

    def ask(text):
        asked.append(text)
        return answer

    result = run_cycle(Picker(order, spots), Placer(), tray, pts, word, digit, scan=scan, ask=ask, log=lines.append)
    return result, pts, lines, asked


# 로그에서 상자에 내려놓은 줄만 고른다.
def drops(lines):
    return [line for line in lines if '놓을 자리' in line and '위' not in line and 'dry_run' in line]


def test_arrange_then_return_everything_and_end_at_home():
    result, _, lines, asked = run(['E', '1', 'D', 'R'])
    assert result.ok and len(asked) == 1
    assert result.returned.returned == [3, 2, 1, 0]         # 숫자 → 끝 글자 → 첫 글자
    assert 'P_HOME' in lines[-1]


def test_q_skips_return():
    result, _, lines, _ = run(['E', '1', 'D', 'R'], answer='q')
    assert result.arranged.ok and result.returned is None and not result.ok
    assert not drops(lines)


# 나열이 중간에 멈추면 놓인 자리만 되돌린다.
def test_partial_arrange_returns_only_placed_slots():
    result, _, _, asked = run(['D', 'R'])
    assert result.arranged.status == 'NOT_FOUND'
    assert 'NOT_FOUND' in asked[0]
    assert result.returned.ok and result.returned.returned == [2, 0]
    assert not result.ok                                    # 나열이 다 되지 않았으니 한 바퀴 성공은 아니다


def test_nothing_placed_means_no_question_and_no_return():
    result, _, lines, asked = run([])
    assert result.returned is None and not asked and not drops(lines)


# 상자 1 에 큐브를 40 mm 간격으로 빽빽하게 깐 좌표 (넓은 빈 곳이 하나도 없다). skip 에 든 자리는 비운다.
def packed_box(pts, skip=()):
    xs = sorted(c[0] for c in pts['BOX1_CORNER_CUBES'])
    ys = sorted(c[1] for c in pts['BOX1_CORNER_CUBES'])
    grid = [(xs[1] + 40.0 * i, ys[1] + 40.0 * k) for i in range(7) for k in range(7)]
    return [g for g in grid if g not in skip]


# 상자에 넓은 곳이 있으면 큐브와 45 mm 넘게 떨어진 곳에 놓는다.
def test_drops_keep_away_from_cubes_in_the_box():
    cubes = [(100.0, -450.0), (150.0, -470.0), (200.0, -440.0)]
    result, _, lines, _ = run(['E', '1', 'D', 'R'], cubes=cubes)
    assert result.ok
    spots = [tuple(float(v) for v in line.split('P[')[1].split(',')[:2]) for line in drops(lines)]
    assert len(spots) == 4
    assert all((x - cx) ** 2 + (y - cy) ** 2 >= 45.0 ** 2 for x, y in spots for cx, cy in cubes)


# 상자가 꽉 차 있으면 나열 때 집었던 자리에, 집었던 손목 각도로 되돌린다.
def test_full_box_returns_cubes_to_where_they_were_picked():
    pts = Points(POINTS)
    took = packed_box(pts)[10:14]                           # E, 1, D, R 을 집은 자리
    result, _, lines, _ = run(['E', '1', 'D', 'R'], cubes=packed_box(pts, skip=took), spots=took)
    assert result.ok
    # 회수 순서는 숫자(1) → D → E → R
    for line, (x, y) in zip(drops(lines), [took[1], took[2], took[0], took[3]]):
        assert f'P[{x:.1f}, {y:.1f}, ' in line and ', -93.0] vel' in line


# 집었던 자리까지 막혀 있으면 판의 큐브에 손대지 않고 끝낸다.
def test_no_place_left_stops_before_moving():
    pts = Points(POINTS)
    cubes = packed_box(pts)
    result, _, lines, _ = run(['E', '1', 'D', 'R'], cubes=cubes, spots=cubes[10:14])
    assert result.returned.status == NO_SPACE and not result.ok
    assert not any('dry_run' in line for line in lines)     # 로봇은 한 번도 움직이지 않았다
    assert any('놓을 곳이 없음' in line for line in lines)


def test_no_camera_answer_means_no_return():
    result, _, lines, _ = run(['E', '1', 'D', 'R'], cubes=None)
    assert result.returned is None and result.note == '스캔 실패'
    assert not drops(lines)


# 시작 전에 한 번, 그리고 큐브를 들 때마다 한 번씩 상자를 찍는다. 놓은 자리는 사진에 안 잡혀도 다시 쓰지 않는다.
def test_scans_again_for_every_cube_and_never_reuses_a_spot():
    result, _, lines, _ = run(['E', '1', 'D', 'R'], cubes=lambda n: [])     # 가짜 카메라는 놓은 큐브를 못 본다
    assert result.ok
    assert sum('상자 1 에 큐브' in line for line in lines) == 1 + 4
    spots = [tuple(float(v) for v in line.split('P[')[1].split(',')[:2]) for line in drops(lines)]
    assert len(set(spots)) == 4
    assert all((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 >= 45.0 ** 2 for a in spots for b in spots if a != b)


# 큐브를 든 사이에 누가 그 자리에 큐브를 놓으면, 다시 찍은 사진을 보고 다른 곳에 놓는다.
def test_moves_to_another_spot_when_the_planned_one_gets_taken():
    plan, _, first, _ = run(['E', '1', 'D', 'R'], cubes=lambda n: [])
    planned = tuple(float(v) for v in drops(first)[0].split('P[')[1].split(',')[:2])
    result, _, lines, _ = run(['E', '1', 'D', 'R'], cubes=lambda n: [] if n == 1 else [planned])
    assert result.ok
    x, y = (float(v) for v in drops(lines)[0].split('P[')[1].split(',')[:2])
    assert (x - planned[0]) ** 2 + (y - planned[1]) ** 2 >= 45.0 ** 2


# 든 뒤에 보니 놓을 곳이 없으면 판의 제자리에 도로 내려놓고 멈춘다. 홈으로 가지 않는다.
def test_no_place_after_pick_puts_cube_back_on_the_plate():
    pts = Points(POINTS)
    took = packed_box(pts)[10:14]
    result, _, lines, _ = run(['E', '1', 'D', 'R'], spots=took,
                              cubes=lambda n: packed_box(pts, skip=took) if n == 1 else packed_box(pts))
    assert result.returned.status == NO_SPACE
    assert result.returned.returned == [] and result.returned.failed_layer == 3
    assert not drops(lines)
    back = [line for line in lines if '(도로 놓기)' in line and '위' not in line]
    grab = [line for line in lines if '(집기)' in line]
    assert len(back) == 1 and back[0].split('P[')[1] == grab[0].split('P[')[1]     # 집은 자세 그대로 내려놓는다
    assert not any('P_HOME' in line for line in lines)


# 든 뒤에 카메라에서 답이 없어도 도로 내려놓고 멈춘다.
def test_no_camera_after_pick_puts_cube_back():
    result, _, lines, _ = run(['E', '1', 'D', 'R'], cubes=lambda n: [] if n == 1 else None)
    assert result.returned.status == NO_VISION and not drops(lines)
    assert any('(도로 놓기)' in line for line in lines)
