# RobotIO.movej_to_pose 시험: 가짜 SDK 로 역기구학 → 관절 이동과 거부 조건을 본다.
# 실행: python3 -m pytest src/fr5_task/test/test_movej_to_pose.py
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_task.robot_io import RobotError, RobotIO      # noqa: E402

REF = [-19.8, -59.8, 63.8, -95.2, -90.3, -109.6]
POSE = [-611.2, 118.4, 250.0, -0.8, -1.1, -88.85]


class Sdk:
    def __init__(self, ik):
        self.ik, self.moved = ik, []

    def GetInverseKinRef(self, kind, pose, ref):
        return self.ik

    def MoveJ(self, joints, tool, user, vel):
        self.moved.append(joints)
        return 0


def robot(ik):
    r = RobotIO({}, dry_run=False, log=lambda *_: None)
    r.robot = Sdk(ik)
    return r


def test_moves_joints_from_inverse_kinematics():
    sol = [-22.0, -60.0, 65.0, -95.0, -90.0, 159.0]
    r = robot((0, sol))
    r.movej_to_pose(POSE, REF)
    assert r.robot.moved == [sol]


@pytest.mark.parametrize('ik', [
    (112, None),                                             # 해 없음
    (0, [-22.0, -60.0, -65.0, -95.0, -90.0, 159.0]),         # 팔꿈치가 반대
    (0, [-22.0, -60.0, 65.0, -95.0, 90.0, 159.0]),           # 손목이 뒤집힘
])
def test_does_not_move_on_bad_solution(ik):
    r = robot(ik)
    with pytest.raises(RobotError):
        r.movej_to_pose(POSE, REF)
    assert r.robot.moved == []
