# marker_gate 시험. 로봇은 dry_run, 마커 인식은 가짜 함수를 쓴다.
import os
import sys
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.marker_gate import NO_MARKER, MarkerGate   # noqa: E402
from fr5_task.order_parts import Parts                   # noqa: E402
from fr5_task.points import Points                       # noqa: E402
from fr5_task.robot_io import RobotIO                    # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')


def make(seen):
    pts = Points(POINTS)
    lines = []
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    return MarkerGate(robot, pts, lambda: seen, log=lines.append), robot, pts, lines


@pytest.mark.parametrize('box, marker, point', [(1, 1, 'P_SCAN_BOX1_0'), (2, 2, 'P_SCAN_BOX2_0')])
def test_goes_to_box_when_its_marker_is_seen(box, marker, point):
    gate, _, _, lines = make({marker})
    assert gate.go(box) is True
    moves = [line for line in lines if line.startswith('[dry_run]')]
    assert 'P_MARKER_ALL' in moves[0] and point in moves[-1]


def test_both_markers_visible_is_fine():
    assert make({1, 2})[0].go(2) is True


@pytest.mark.parametrize('seen', [set(), {2}, None])
def test_does_not_go_to_box_without_its_marker(seen):
    gate, _, _, lines = make(seen)
    assert gate.go(1) is False
    assert not any('P_SCAN_BOX1_0' in line for line in lines)
    assert any('마커 1' in line for line in lines)


class NeverCalled:
    carry_pose = None

    def pick(self, needed):
        raise AssertionError('마커가 없는데 집으려 함')


def test_letter_order_stops_before_picking_without_marker():
    gate, robot, pts, lines = make({2})
    parts = Parts(robot, pts, picker=NeverCalled(), marker_gate=gate, log=lines.append)
    res = parts.letters('RED', '', lambda *a, **k: None)
    assert not res.ok and res.status == NO_MARKER


def test_stack_order_stops_before_scanning_without_marker():
    gate, robot, pts, lines = make({1})

    def detect():
        raise AssertionError('마커가 없는데 상자 2 를 찍음')

    parts = Parts(robot, pts, box_detect=detect, marker_gate=gate, log=lines.append)
    res = parts.supply('yellow', 1, lambda *a, **k: None)
    assert not res.ok and res.status == NO_MARKER and res.placed == 0 and res.pick_history == []
