# RobotIO.reachable: 움직이지 않고 역기구학 해가 있는지만 본다 (손목 한계 확인)
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_task.robot_io import RobotError, RobotIO                                    # noqa: E402

REF = [-20.0, -60.0, 64.0, -95.0, -90.0, -110.0]
POSE = [-500.0, 0.0, 250.0, 0.0, 0.0, 90.0]


class FakeSdk:
    def __init__(self, answer):
        self.answer = answer
        self.moved = False

    def GetInverseKinRef(self, kind, pose, ref):
        return self.answer

    def MoveJ(self, *a, **k):
        self.moved = True
        return 0


def io(answer):
    robot = RobotIO({}, log=lambda *_: None)
    robot.robot = FakeSdk(answer)
    return robot


@pytest.mark.parametrize('answer,ok', [
    ((0, list(REF)), True),
    (112, False),                                             # 해가 없으면 오류 번호만 온다
    ((112, None), False),
    ((0, [-20.0, -60.0, -64.0, -95.0, -90.0, -110.0]), False),    # 팔꿈치가 뒤집힌 해
    ((0, [-20.0, -60.0, 64.0, -95.0, 90.0, -110.0]), False),      # 손목 j5 가 크게 다른 해
])
def test_reachable_only_for_a_usable_solution(answer, ok):
    robot = io(answer)
    assert robot.reachable(POSE, REF) is ok and not robot.robot.moved
    if not ok:
        with pytest.raises(RobotError):
            robot.movej_to_pose(POSE, REF)
        assert not robot.robot.moved


def test_reachable_in_dry_run_cannot_check_and_says_yes():
    assert RobotIO({}, dry_run=True, log=lambda *_: None).reachable(POSE, REF) is True


def test_ik_gives_joints_without_moving_and_none_when_unusable():
    robot = io((0, list(REF)))
    assert robot.ik(POSE, REF) == REF and not robot.robot.moved
    assert io(112).ik(POSE, REF) is None
    assert RobotIO({}, dry_run=True, log=lambda *_: None).ik(POSE, REF) is None
