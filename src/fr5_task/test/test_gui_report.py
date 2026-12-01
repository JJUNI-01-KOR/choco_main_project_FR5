# gui_report 시험: 벨트 끝에서 본 큐브를 GUI 로 알리는 부분 (ROS 없이).
# 실행: python3 -m pytest src/fr5_task/test/test_gui_report.py
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task import gui_report                                             # noqa: E402
from fr5_task.points import Points                                          # noqa: E402
from fr5_task.supply import CUBE_CENTER_Z                                   # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')


# 가짜 벨트 끝 보정 함수. 부를 때마다 fixes 를 차례로 돌려주고 last_color 를 채운다.
def fake_belt_fix(fixes, colors):
    queue = list(zip(fixes, colors))

    def belt_fix():
        fix, belt_fix.last_color = queue.pop(0)
        return fix
    belt_fix.last_color = None
    return belt_fix


# 보낸 것을 모으는 가짜 scan.
def collector():
    sent = []

    def send(area, cubes, z=0.0, yaw=None):
        sent.append((area, [(c.label, c.x, c.y, c.yaw) for c in cubes], z))
        return True
    return sent, send


# 벨트 끝 큐브는 집는 점(P_CONV_END_PICK)에서 보정값만큼 옮긴 자리에, 본 색으로 뜬다.
def test_belt_cube_is_at_pick_point_plus_fix():
    pts = Points(POINTS)
    px, py, pz = pts.pose('P_CONV_END_PICK')[:3]
    sent, send = collector()
    fix = gui_report.belt_reporter(fake_belt_fix([(2.0, -3.0, 5.0)], ['green']), pts, send=send)
    assert fix() == (2.0, -3.0, 5.0)                    # 보정값은 그대로 돌려준다 (집는 동작은 바뀌지 않는다)
    assert fix.last_color == 'green'                    # 색도 그대로 읽힌다 (conv_arrange 의 read_color 가 쓴다)
    area, cubes, z = sent[0]
    assert area == 'conv'
    assert cubes == [('green', px + 2.0, py - 3.0, 5.0)]
    assert abs(z - (pz + CUBE_CENTER_Z)) < 1e-9


# 보정값을 못 구했어도(None) 색을 봤으면 티칭한 집는 점에 띄운다. 로봇도 그 자리로 집으러 간다.
def test_belt_cube_without_fix_uses_taught_point():
    pts = Points(POINTS)
    px, py, _ = pts.pose('P_CONV_END_PICK')[:3]
    sent, send = collector()
    fix = gui_report.belt_reporter(fake_belt_fix([None], ['red']), pts, send=send)
    assert fix() is None
    assert sent[0][1] == [('red', px, py, 0.0)]


# 색을 못 봤으면(큐브를 못 찾음) 벨트 구역을 비운다. 앞서 띄운 큐브가 화면에 남지 않는다.
def test_belt_without_color_clears_area():
    pts = Points(POINTS)
    sent, send = collector()
    fix = gui_report.belt_reporter(fake_belt_fix([(1.0, 1.0, 0.0), None], ['blue', None]), pts, send=send)
    fix()
    fix()
    assert [len(cubes) for _, cubes, _ in sent] == [1, 0]
    assert fix.last_color is None


# 알림이 실패해도(예외) 보정값은 그대로 돌려준다. 화면 표시 때문에 작업이 멈추면 안 된다.
def test_belt_report_failure_does_not_break_fix():
    pts = Points(POINTS)

    def broken(area, cubes, z=0.0, yaw=None):
        raise RuntimeError('보낼 수 없음')
    fix = gui_report.belt_reporter(fake_belt_fix([(1.0, 2.0, 0.0)], ['yellow']), pts, send=broken)
    assert fix() == (1.0, 2.0, 0.0)


# 벨트 보정이 없으면(None) 감싸지 않고 None 그대로다.
def test_belt_reporter_keeps_none():
    assert gui_report.belt_reporter(None, Points(POINTS)) is None
