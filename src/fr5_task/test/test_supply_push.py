# supply_push 시험: 김예은의 실제 밀기 모델을 상자 2 좌표에 넣어 계획이 나오고 밀기 동작이 실행되는지 본다 (로봇은 dry_run).
# 실행: python3 -m pytest src/fr5_task/test/test_supply_push.py   (torch 필요, 가상환경에서)
# models/push_policy.pt 가 없으면 건너뛴다 (GitHub Release 에서 받음).
import math
import os
import sys

import pytest

pytest.importorskip('torch')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.points import Points                           # noqa: E402
from fr5_task.robot_io import RobotIO                        # noqa: E402
from fr5_task.supply import Supply, Target                   # noqa: E402
from fr5_task.supply_push import SupplyPush                  # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')
MODEL = os.path.join(HERE, '..', '..', '..', 'models', 'push_policy.pt')
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason='models/push_policy.pt 없음 (Release 에서 받기)')


def make():
    pts = Points(POINTS)
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    return SupplyPush(robot, pts, MODEL, log=lines.append), robot, pts, lines


# 상자 2 가운데에 노랑이 있고 네 방향을 다른 큐브가 26 mm 간격으로 막고 있는 장면 (로봇 좌표).
def crowded(pts):
    xs = sorted(c[0] for c in pts['BOX2_CORNER_CUBES'])
    ys = sorted(c[1] for c in pts['BOX2_CORNER_CUBES'])
    cx, cy = (xs[1] + xs[2]) / 2, (ys[1] + ys[2]) / 2
    targets = [Target('yellow', cx, cy, [])]                                 # turns 가 비면 막힌 큐브
    for dx, dy in ((26, 0), (-26, 0), (0, 26), (0, -26)):
        targets.append(Target('red', cx + dx, cy + dy, [0.0]))
    return targets, (cx, cy)


def test_reads_box2_frame_from_points():
    pusher, _, pts, lines = make()
    frame = pusher.runner.policy.frame
    xs = [c[0] for c in pts['BOX2_CORNER_CUBES']]
    assert min(xs) < frame.cx < max(xs) and frame.cx < 0                     # 상자 2 는 base -x 쪽 (상자 1 은 +x)
    assert abs(frame.rot_deg) < 5 and any('상자 2' in line for line in lines)


# 막힌 큐브가 있으면 계획을 세워 민다: 닫고 → 시작점 위 → 내려가 → 밀고 → 물러나 → 올라온다. 전부 상자 2 안에서.
def test_pushes_inside_box2():
    pusher, _, pts, lines = make()
    targets, (cx, cy) = crowded(pts)
    assert pusher.push(targets, 'yellow', 0, ref_rz=-178.85)
    label, plan = pusher.history[0]
    assert label == 'yellow'
    moves = [line for line in lines if 'dry_run' in line]
    assert '손가락 닫기' in moves[0] and any('밀기 ' in line and 'mm' in line for line in moves)
    xs = sorted(c[0] for c in pts['BOX2_CORNER_CUBES'])
    ys = sorted(c[1] for c in pts['BOX2_CORNER_CUBES'])
    for x, y in (plan.start, plan.end):
        assert xs[0] - 13 < x < xs[3] + 13 and ys[0] - 13 < y < ys[3] + 13   # 큐브 중심 범위 + 큐브 반쪽 = 상자 안쪽
    assert math.hypot(plan.start[0] - cx, plan.start[1] - cy) < 120          # 대상 근처에서 민다
    assert float(pts['PUSH_Z']) == 7.5 and any(', 7.5, ' in line for line in moves)


# 주문 색에 막힌 큐브가 없으면 밀지 않는다.
def test_nothing_blocked_means_no_push():
    pusher, _, pts, lines = make()
    targets, _ = crowded(pts)
    assert not pusher.push(targets, 'red', 0)                                # 빨강은 모두 잡을 수 있다
    assert not pusher.history and not any('dry_run' in line for line in lines)


# Supply 에 붙이면: 전부 막힘 → 밀기 → 다시 스캔 → 집기 순서로 돈다.
def test_supply_with_real_pusher_pushes_then_rescans():
    pusher, robot, pts, lines = make()
    scenes = []
    supply = Supply(robot, pts, detect=lambda: [], log=lines.append, pusher=pusher)
    blocked, _ = crowded(pts)
    opened = [Target('yellow', blocked[0].x, blocked[0].y, [0.0])] + blocked[1:]
    supply.find = lambda color: (scenes.append(1) or (blocked if len(scenes) == 1 else opened), 0)
    result = supply.supply(['yellow'])
    assert result.ok and result.placed == 1 and result.pushes == 1 and len(scenes) == 2
