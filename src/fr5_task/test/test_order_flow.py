# 주문 흐름 시험 (김찬중). 로봇 대신 dry_run 인 RobotIO, 카메라 대신 가짜(FakeVision, FakePicker)를 쓴다.
# 실행: python3 -m pytest src/fr5_task/test/test_order_flow.py
import os
import sys
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.order_flow import ERROR, OK, Order, OrderFlow, parse_order    # noqa: E402
from fr5_task.order_parts import Parts                                      # noqa: E402
from fr5_task.order_vision import FakePicker, FakeVision                    # noqa: E402
from fr5_task.points import Points                                          # noqa: E402
from fr5_task.robot_io import RobotIO                                       # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')


# ---------------------------------------------------------------- 주문 읽기
def test_parse_order_from_gui():
    order = parse_order('YELLOW2', ['yellow', 'yellow'])
    assert (order.word, order.digit, order.color, order.count) == ('YELLOW', '2', 'yellow', 2)
    assert order.total == 9         # GUI 의 total = 글자 수 + 층 수


def test_parse_order_letters_only_and_stack_only():
    assert parse_order('RED1', []) == Order('RED', '1', '', 0)
    assert parse_order('', ['Blue']) == Order('', '', 'blue', 1)


@pytest.mark.parametrize('letters, colors', [
    ('', []),                               # 빈 주문
    ('RED', ['red', 'blue']),               # 색이 두 가지
    ('PINK1', ['pink']),                    # 없는 색
    ('RED4', ['red'] * 4),                  # 4층
    ('RED12', ['red']),                     # 숫자 두 자리
])
def test_parse_order_rejects(letters, colors):
    with pytest.raises(ValueError):
        parse_order(letters, colors)


# ---------------------------------------------------------------- 순서 (가짜 parts)
class FakeParts:
    """parts 의 답을 미리 정해 두고 불린 순서를 적는다."""

    def __init__(self, letters='OK', box=0, belt=(), supply='OK', back=True, back_letters=True):
        self.calls = []
        self._letters, self._box, self._belt, self._supply = letters, box, list(belt), supply
        self._back, self._back_letters = back, back_letters

    def letters(self, word, digit, step):
        self.calls.append('letters')
        n = len(word + digit) if self._letters == 'OK' else 1
        for _ in range(n):
            step('M1_PLACE', add=1)
        return SimpleNamespace(ok=self._letters == 'OK', status=self._letters)

    def supply(self, color, count, step):
        self.calls.append('supply')
        placed = min(self._box, count)
        for _ in range(placed):
            step('M2_STACK', add=1)
        return SimpleNamespace(ok=self._supply == 'OK', status=self._supply, placed=placed)

    def belt(self, color, layer, step):
        self.calls.append(f'belt{layer}')
        status = self._belt.pop(0) if self._belt else 'LOST'
        if status == 'OK':
            step('M2_STACK', add=1)
        return SimpleNamespace(status=status)

    def return_stack(self, layers):
        self.calls.append(f'return{layers}')
        return SimpleNamespace(ok=self._back, status='OK' if self._back else 'NO_SPACE')

    def return_letters(self):
        self.calls.append('return_letters')
        return SimpleNamespace(ok=self._back_letters, status='OK' if self._back_letters else 'GRIP_FAILED')

    def home(self):
        self.calls.append('home')

    def end_wait(self):
        self.calls.append('end_wait')


def flow(parts, **kw):
    seen = []
    return OrderFlow(parts, report=lambda *a: seen.append(a), log=lambda *_: None, **kw), seen


def test_full_order_from_box_only():
    parts = FakeParts(box=2)
    f, seen = flow(parts)
    result = f.run(Order('RED', '2', 'red', 2))
    assert result.ok and (result.letters, result.stacked, result.from_belt) == (4, 2, 0)
    assert parts.calls == ['letters', 'supply', 'return2', 'return_letters', 'home']    # 탑 먼저, 글자 다음
    assert seen[-1] == ('IDLE', 6, 6, '')
    assert [s[0] for s in seen if s[0] in ('M2_RETURN', 'M1_RETURN', 'HOME')] == ['M2_RETURN', 'M1_RETURN', 'HOME']
    assert result.returned


def test_shortage_is_filled_from_belt_and_other_colors_are_skipped():
    parts = FakeParts(box=1, belt=['OTHER', 'OK', 'OTHER', 'OK'])
    f, seen = flow(parts)
    result = f.run(Order('', '', 'yellow', 3))
    assert result.ok and (result.stacked, result.from_belt, result.rejected) == (3, 2, 2)
    # 다른 색을 걸러낸 뒤에도 같은 층을 다시 시도한다
    assert parts.calls == ['supply', 'belt2', 'belt2', 'belt3', 'belt3', 'return3', 'home']
    assert any('yellow 2개 부족' in s[3] for s in seen)
    assert seen[-1][3] == ''            # 다 채우면 경고가 사라진다


def test_no_return_when_asked_to_keep_the_stack():
    parts = FakeParts(box=1)
    f, _ = flow(parts)
    result = f.run(Order('', '', 'red', 1), do_return=False)
    assert result.ok and not result.returned
    assert parts.calls == ['supply', 'home']


def test_belt_empty_returns_stack_and_goes_home():
    parts = FakeParts(box=1, belt=['OK'])           # 3개 주문, 상자 1 + 벨트 1 → 하나가 끝내 안 온다
    f, seen = flow(parts)
    result = f.run(Order('', '', 'blue', 3))
    assert result.status == ERROR and result.stacked == 2 and result.returned
    assert parts.calls[-2:] == ['return2', 'home']
    assert 'ERROR' in [s[0] for s in seen]
    assert seen[-1][0] == 'IDLE' and '벨트에 큐브가 없음' in seen[-1][3]     # 원인은 다음 주문 전까지 보인다


def test_too_many_other_colors_gives_up():
    parts = FakeParts(box=0, belt=['OTHER'] * 10)
    f, _ = flow(parts, max_other=2)
    result = f.run(Order('', '', 'green', 1))
    assert result.status == ERROR and result.rejected == 3
    assert parts.calls == ['supply', 'belt1', 'belt1', 'belt1', 'home']     # 쌓은 것이 없어 회수는 안 한다


def test_letter_failure_skips_stack_and_returns_placed_letters():
    parts = FakeParts(letters='NOT_FOUND')
    f, seen = flow(parts)
    result = f.run(Order('RED', '1', 'red', 1))
    assert result.status == ERROR and result.letters == 1 and result.returned
    assert parts.calls == ['letters', 'return_letters', 'home']
    assert '글자 배열 실패' in seen[-1][3] and '손으로' not in seen[-1][3]


def test_failed_letter_return_asks_person_to_clear_plate1():
    parts = FakeParts(box=1, back_letters=False)
    f, seen = flow(parts)
    result = f.run(Order('RED', '1', 'red', 1))
    assert result.status == ERROR and not result.returned
    assert parts.calls == ['letters', 'supply', 'return1', 'return_letters', 'home']
    assert '글자 회수 실패' in seen[-1][3] and '판 1' in seen[-1][3]


def test_failed_stack_return_skips_letter_return():
    parts = FakeParts(box=1, back=False)
    f, seen = flow(parts)
    f.run(Order('RED', '1', 'red', 1))
    assert parts.calls == ['letters', 'supply', 'return1', 'home']     # 큐브를 쥔 채일 수 있어 더 움직이지 않는다


def test_supply_error_returns_what_was_stacked():
    parts = FakeParts(box=1, supply='GRIP_FAILED')
    f, _ = flow(parts)
    result = f.run(Order('', '', 'red', 2))
    assert result.status == ERROR
    assert parts.calls == ['supply', 'return1', 'home']


def test_failed_return_is_reported():
    parts = FakeParts(box=1, back=False)
    f, seen = flow(parts)
    result = f.run(Order('', '', 'red', 1))
    assert result.status == ERROR and '탑 회수 실패' in seen[-1][3]


# ---------------------------------------------------------------- 세 파트를 실제로 이어서 (로봇만 dry_run)
def real_parts(color, box, belt, arrive=True):
    pts = Points(POINTS)
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    vision = FakeVision(color, box=box, belt=belt)
    belt_cmds = []
    parts = Parts(robot, pts, picker=FakePicker(robot, pts), letter_scan=lambda: [], box_detect=vision.box2,
                  belt_fix=vision.belt_fixer(), start_belt=lambda: belt_cmds.append('S'),
                  stop_belt=lambda: belt_cmds.append('X'),
                  wait_arrived=lambda timeout: arrive and bool(vision.belt), log=lines.append)
    return parts, lines, belt_cmds


def test_real_parts_full_order_dry_run():
    parts, lines, belt_cmds = real_parts('yellow', box=1, belt=['red', 'yellow'])
    seen = []
    f = OrderFlow(parts, report=lambda *a: seen.append(a), log=lines.append)
    result = f.run(Order('YELLOW', '2', 'yellow', 2))
    assert result.ok, result
    assert (result.letters, result.stacked, result.from_belt, result.rejected) == (7, 2, 1, 1)
    assert result.returned
    assert belt_cmds == ['S', 'S']                  # 빨강 한 번, 노랑 한 번
    states = [s[0] for s in seen]
    order = ['M1_SCAN', 'M1_PICK', 'M1_PLACE', 'M2_COUNT', 'M2_SCAN', 'M2_PICK', 'M2_STACK',
             'M2_WAIT_END', 'M2_PICK_END', 'M2_RETURN', 'M1_RETURN', 'HOME', 'IDLE']
    assert [s for i, s in enumerate(states) if s not in states[:i]] == order
    assert seen[-1] == ('IDLE', 9, 9, '')
    done = [s[1] for s in seen]
    assert done == sorted(done)                     # 끝난 개수는 줄지 않는다
    # 회수 중에 상자를 다시 찍어도 상태는 M2_SCAN 으로 돌아가지 않는다
    assert 'M2_SCAN' not in states[states.index('M2_RETURN'):]
    text = '\n'.join(str(x) for x in lines)
    assert 'P_STACK2 1층' in text and 'P_STACK2 2층' in text
    assert text.count('회수 완료') == 2 + 7         # 탑 2층 + 글자 7개


def test_rejected_belt_cube_goes_to_empty_spot_in_box2():
    parts, lines, _ = real_parts('yellow', box=0, belt=['red', 'yellow'])
    result = OrderFlow(parts, log=lines.append).run(Order('', '', 'yellow', 1), do_return=False)
    assert result.ok and result.rejected == 1
    text = '\n'.join(str(x) for x in lines)
    assert '넓은 빈 곳' in text                     # 상자 2 를 찍고 빈 곳을 골랐다
    assert '상자 2 놓는 높이' not in text           # 고정 자리로는 가지 않았다


def test_rejected_belt_cube_falls_back_to_fixed_spot_without_camera():
    parts, lines, _ = real_parts('yellow', box=0, belt=['red', 'yellow'])
    parts.supplier.detect = lambda: None            # 상자 2 카메라 답 없음
    parts.conv.read_color = lambda: 'red'
    parts.conv.pick_and_stack(1, end_at_box=False, want='yellow')
    text = '\n'.join(str(x) for x in lines)
    assert '고정 자리에 놓는다' in text and '상자 2 놓는 높이' in text
    # P_BOX2_DROP z 7.961 + 30 → 누운 큐브(25 mm) 위에서 놓는다
    assert any('상자 2 놓는 높이' in str(x) and '38.0' in str(x) for x in lines)


def test_real_parts_belt_never_arrives():
    parts, lines, belt_cmds = real_parts('blue', box=0, belt=[], arrive=False)
    f = OrderFlow(parts, log=lines.append)
    result = f.run(Order('', '', 'blue', 1))
    assert result.status == ERROR and result.stacked == 0
    assert belt_cmds == ['S', 'X']                  # 안 오면 벨트를 세운다


# ---------------------------------------------------------------- 탑 높이를 depth 로 재서 다음 층 높이 정하기 (11/30)
def stacker(heights):
    from fr5_task.conv_arrange import ConvArrange
    pts = Points(POINTS)
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    seq = list(heights)
    conv = ConvArrange(robot, pts, wait_arrived=lambda t: True, log=lines.append,
                       measure_stack=lambda: seq.pop(0) if seq else None)
    return conv, pts, lines


def placed_z(lines, layer):
    import re
    for x in lines:
        if f'P_STACK2 {layer}층:' in str(x):
            return float(re.search(r'P\[[^,]+, [^,]+, ([-\d.]+)', str(x)).group(1))


def test_next_layer_uses_measured_tower_height():
    conv, pts, lines = stacker([25.0, 52.0, 75.0])
    for layer in (1, 2, 3):
        conv._place_on_stack(layer)
    z0 = pts.pose('P_STACK2')[2]
    assert placed_z(lines, 1) == round(z0, 1)
    dz = float(pts.get('STACK_DEPTH_DZ', -1.0))                        # 12/03 부터 points.yaml 값 (-3)
    assert abs(placed_z(lines, 2) - (z0 + 25.0 + dz)) < 0.06           # 잰 25 mm + STACK_DEPTH_DZ
    assert abs(placed_z(lines, 3) - (z0 + 52.0 + dz)) < 0.06           # 2층이 52 로 높게 재졌으면 그만큼 위에
    assert any('3층 탑 높이 75 mm' in str(x) for x in lines)


def test_odd_or_missing_height_falls_back_to_pitch():
    conv, pts, lines = stacker([25.0, 30.0, None])    # 2층을 놓았는데 30 mm → 쓰러졌을 수 있음
    for layer in (1, 2, 3):
        conv._place_on_stack(layer)
    z0, pitch = pts.pose('P_STACK2')[2], float(pts['STACK_PITCH'])
    assert abs(placed_z(lines, 3) - (z0 + 2 * pitch)) < 0.06           # 3층은 고정 간격
    assert any('쓰러졌거나' in str(x) for x in lines)


def test_without_measure_keeps_fixed_pitch():
    from fr5_task.conv_arrange import ConvArrange
    pts = Points(POINTS)
    lines = []
    conv = ConvArrange(RobotIO(pts, dry_run=True, log=lines.append), pts, wait_arrived=lambda t: True,
                       log=lines.append)
    conv._place_on_stack(1)
    conv._place_on_stack(2)
    assert abs(placed_z(lines, 2) - (pts.pose('P_STACK2')[2] + float(pts['STACK_PITCH']))) < 0.06


# ---------------------------------------------------------------- 정리하기 (12/02 권오민)
# wait_clear 를 주면: 다 만든 뒤 대기 자리로 가고, WAIT_CLEAR 를 알리고, 정리 신호를 기다린 뒤에 회수한다.
def test_built_order_waits_for_cleanup_before_returning():
    parts = FakeParts(box=2)
    waited = []
    f, seen = flow(parts, wait_clear=lambda: waited.append(list(parts.calls)), hold_s=5.0,
                   sleep=lambda s: waited.append(('sleep', s)))
    result = f.run(Order('RED', '2', 'red', 2))
    assert result.ok and result.returned
    assert parts.calls == ['letters', 'supply', 'end_wait', 'return2', 'return_letters', 'home']
    assert waited == [['letters', 'supply', 'end_wait']]        # 대기 자리에 선 뒤 한 번 기다림. hold_s 는 안 씀
    states = [s[0] for s in seen]
    assert states.index('WAIT_CLEAR') < states.index('M2_RETURN')
    assert ('WAIT_CLEAR', 6, 6, '') in seen


# 오류로 끝나면 기다리지 않고 바로 회수한다.
def test_failed_order_returns_without_waiting_for_cleanup():
    parts = FakeParts(box=1, belt=())           # 1개 모자라고 벨트에도 없음
    waited = []
    f, seen = flow(parts, wait_clear=lambda: waited.append(1))
    result = f.run(Order('', '', 'red', 2))
    assert not result.ok and waited == [] and 'end_wait' not in parts.calls
    assert 'WAIT_CLEAR' not in [s[0] for s in seen]


# 회수하지 않는 실행(do_return=False)은 기다리지도 않는다.
def test_no_return_means_no_waiting():
    parts = FakeParts(box=1)
    waited = []
    f, seen = flow(parts, wait_clear=lambda: waited.append(1))
    f.run(Order('', '', 'red', 1), do_return=False)
    assert waited == [] and 'end_wait' not in parts.calls
