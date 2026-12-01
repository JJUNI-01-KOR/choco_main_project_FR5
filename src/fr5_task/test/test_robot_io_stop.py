# 비상 정지 시험 (12/01). 이동 중 정지에서 노드가 죽던 문제의 재발 방지.
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.points import Points    # noqa: E402
from fr5_task.robot_io import EStop, RobotIO    # noqa: E402

POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')


def make():
    lines = []
    return RobotIO(Points(POINTS), dry_run=True, log=lines.append), lines


# 정지는 전용 연결로 보내고, 보내다 실패해도 예외를 내지 않는다.
def test_stop_uses_its_own_connection_and_never_raises():
    robot, lines = make()

    class Busy:
        def StopMotion(self):
            raise RuntimeError('Request-sent')
    robot.robot = object()        # 이동용 연결은 건드리지 않는다 (StopMotion 이 없어도 된다)
    robot._stop_rpc = Busy()
    robot.stop()
    assert robot._estop and any('보내지 못함' in line for line in lines)


def test_stop_sends_stop_motion():
    robot, lines = make()
    sent = []

    class Rpc:
        def StopMotion(self):
            sent.append(1)
            return 0
    robot._stop_rpc = Rpc()
    robot.stop()
    assert sent == [1] and any('StopMotion' in line for line in lines)


# 정지로 끊긴 이동이 오류 값을 돌려줘도 RobotError 가 아니라 EStop 이다.
def test_error_during_estop_is_reported_as_estop():
    robot, _ = make()
    robot._estop = True
    try:
        robot._check(14, 'MoveJ')
    except EStop:
        return
    raise AssertionError('EStop 이 나야 한다')
