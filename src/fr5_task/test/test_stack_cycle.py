# stack_cycle 시험: 로봇은 dry_run, 카메라는 가짜로 두고, 쌓기 뒤 회수로 넘어가는 순서와 멈추는 조건을 본다.
# 실행: python3 -m pytest src/fr5_task/test/test_stack_cycle.py
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.points import Points                           # noqa: E402
from fr5_task.return_tray import NO_SPACE, NO_VISION, ReturnTray     # noqa: E402
from fr5_task.robot_io import RobotIO                        # noqa: E402
from fr5_task.stack_cycle import run_stack_cycle             # noqa: E402
from fr5_task.supply import Supply                           # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')


# 카메라가 본 큐브 하나 (Cube.msg 와 같은 항목). x, y 는 카메라 기준 [mm].
def cube(label, x, y):
    return SimpleNamespace(label=label, x=x, y=y, z=390.0, yaw=0.0, grip_ok_0=True, grip_ok_90=True)


# 한 바퀴를 돌린다.
#   scenes : 카메라를 부를 때마다 차례로 돌려줄 큐브 목록 (None 이면 답 없음). 다 쓰면 마지막 것을 계속 돌려준다
#   answer : 사람의 답
#   box    : 주면 회수 전 스캔이 이 함수의 답 [(x, y)] (로봇 좌표)을 돌려준다. 공급 결과를 받아 만든다
def run(scenes, colors, answer='', first_layer=1, box=None):
    pts = Points(POINTS)
    lines, asked, stacked = [], [], []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    queue = list(scenes)
    detect = lambda: queue.pop(0) if len(queue) > 1 else queue[0]           # noqa: E731
    supply = Supply(robot, pts, detect, stack=stacked.append, log=lines.append)
    tray = ReturnTray(robot, pts, log=lines.append)

    def ask(text):
        asked.append(text)
        return answer

    if box is not None:
        real = supply.supply

        # 공급이 끝난 뒤의 스캔만 바꿔치기한다 (공급 중의 스캔은 그대로 둔다).
        def supply_then_swap(*args, **kw):
            done = real(*args, **kw)
            supply.scan = lambda point: [SimpleNamespace(x=x, y=y) for x, y in box(done)]
            return done
        supply.supply = supply_then_swap

    result = run_stack_cycle(supply, tray, colors, first_layer=first_layer, ask=ask, log=lines.append)
    return result, lines, asked, stacked


# 로그에서 상자에 내려놓은 줄만 고른다.
def drops(lines):
    return [line for line in lines if '놓을 자리' in line and '위' not in line and 'dry_run' in line]


Y1, Y2, RED = cube('yellow', -40.0, 0.0), cube('yellow', 40.0, 30.0), cube('red', 0.0, -80.0)


def test_stack_then_return_top_layer_first_and_end_at_home():
    result, lines, asked, stacked = run([[Y1, Y2, RED], [Y2, RED], [RED]], ['yellow', 'yellow'])
    assert result.ok and result.layers == 2 and stacked == [1, 2]
    assert len(asked) == 1 and '2층' in asked[0]
    assert result.returned.returned == [2, 1]
    assert len(drops(lines)) == 2 and 'P_HOME' in lines[-1]
    first_pick = min(i for i, line in enumerate(lines) if '(집기)' in line)
    looks = [i for i, line in enumerate(lines) if '상자 2 에 큐브' in line]
    assert len(looks) == 2 and looks[0] > first_pick        # 회수를 시작하면 바로 집고, 큐브를 든 뒤에야 상자를 찍는다 (층마다 한 번)
    assert not any('큐브 →' in line for line in lines[:first_pick])


def test_q_skips_return():
    result, lines, _, _ = run([[Y1], []], ['yellow'], answer='q')
    assert result.supplied.ok and result.returned is None and not result.ok
    assert not drops(lines) and not any('P_HOME' in line for line in lines)


# 큐브가 모자라 쌓기가 덜 됐으면 쌓인 층만 되돌린다.
def test_shortage_returns_only_stacked_layers():
    result, _, asked, _ = run([[Y1], []], ['yellow', 'yellow'])
    assert result.supplied.shortage == 1 and '모자람' in asked[0]
    assert result.returned.ok and result.returned.returned == [1]
    assert not result.ok                                    # 주문을 다 못 채웠으니 한 바퀴 성공은 아니다


def test_nothing_stacked_means_no_question_and_no_return():
    result, lines, asked, _ = run([[RED]], ['yellow'])
    assert result.returned is None and not asked and not drops(lines)


# 이미 쌓여 있던 층(first_layer 아래)도 같이 되돌린다.
def test_layers_already_on_the_plate_are_returned_too():
    result, _, _, stacked = run([[Y1], []], ['yellow'], first_layer=2)
    assert stacked == [2] and result.layers == 2
    assert result.returned.returned == [2, 1]


# 큐브를 든 뒤 카메라에서 답이 없으면 탑에 도로 올려놓고 멈춘다.
def test_no_camera_answer_puts_cube_back():
    result, lines, _, _ = run([[Y1], None], ['yellow'])
    assert result.returned.status == NO_VISION and result.returned.returned == []
    assert not drops(lines) and any('(도로 놓기)' in line for line in lines)


# 상자 2 를 40 mm 간격으로 빽빽하게 채운 큐브 좌표 (넓은 빈 곳이 하나도 없다).
def packed_box():
    pts = Points(POINTS)
    xs, ys = sorted(c[0] for c in pts['BOX2_CORNER_CUBES']), sorted(c[1] for c in pts['BOX2_CORNER_CUBES'])
    return [(xs[1] + 40.0 * i, ys[1] + 40.0 * k) for i in range(7) for k in range(7)]


# 상자 2 가 꽉 차 있으면 공급이 집었던 자리가 비어 있어도 거기로 되돌리지 않고, 탑에 도로 올려놓는다 (12/02).
def test_full_box_does_not_return_cube_to_where_it_was_picked():
    far = (-1000.0, -1000.0)                                # 집었던 자리 근처에는 큐브가 없다
    result, lines, _, _ = run([[Y1], []], ['yellow'], box=lambda done: packed_box() + [far])
    assert result.returned.status == NO_SPACE and not result.ok
    assert not drops(lines) and any('(도로 놓기)' in line for line in lines)


# 상자 2 가 꽉 차 있으면 든 큐브를 탑에 도로 올려놓고 끝낸다.
def test_full_box_puts_cube_back_on_the_stack():
    result, lines, _, _ = run([[Y1], []], ['yellow'], box=lambda done: packed_box() + list(done.pick_history))
    assert result.returned.status == NO_SPACE and not result.ok
    assert not drops(lines) and any('(도로 놓기)' in line for line in lines)


# 두 층이면 큐브를 들 때마다 상자를 다시 찍는다 (층마다 한 번).
def test_two_layers_scan_once_per_layer_after_each_pick():
    looks = []
    result, lines, _, _ = run([[Y1, Y2], [Y2], []], ['yellow', 'yellow'], box=lambda done: looks.append(1) or [])
    assert result.returned.ok and result.returned.returned == [2, 1] and len(looks) == 2
    order = [('집기' if '(집기)' in line else '놓기') for line in lines
             if '(집기)' in line or ('놓을 자리' in line and '위' not in line and 'dry_run' in line)]
    assert order == ['집기', '놓기', '집기', '놓기']
