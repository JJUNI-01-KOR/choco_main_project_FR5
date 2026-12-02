#!/usr/bin/env python3
# 마커 확인 → 상자 스캔 자세 이동만 따로 시험한다 (fr5_task/marker_gate.py). 로봇이 움직인다.
#
#   cd ~/choco_ws && source install/setup.bash
#   export PYTHONPATH=$PYTHONPATH:$HOME/fairino_course
#   ~/yolo_env/bin/python tools/vision/marker_goto.py --task letters     # 마커 1 → P_SCAN_BOX1_0
#   ~/yolo_env/bin/python tools/vision/marker_goto.py --task stack       # 마커 2 → P_SCAN_BOX2_0
#
# 순서: P_MARKER_ALL 로 이동 → 마커 확인 → 보이면 스캔 자세로. 이동마다 Enter 로 확인한다 (--yes 면 바로).
# 카메라를 쓰는 다른 프로그램은 끈다.
import argparse
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_task'))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))

from fr5_task.marker_gate import MarkerGate                      # noqa: E402
from fr5_task.order_vision import Vision                         # noqa: E402
from fr5_task.points import Points                               # noqa: E402
from fr5_task.robot_io import DEFAULT_IP, RobotIO                # noqa: E402

SRC_YAML = os.path.join(WS, 'src', 'fr5_task', 'config', 'points.yaml')
BOX_OF_TASK = {'letters': 1, 'stack': 2}


def main():
    ap = argparse.ArgumentParser(description='마커 확인 후 상자 스캔 자세로 이동')
    ap.add_argument('--task', choices=sorted(BOX_OF_TASK), required=True)
    ap.add_argument('--vel', type=float, default=10.0, help='이동 속도 [%%] (기본 10)')
    ap.add_argument('--yes', action='store_true', help='이동 전에 묻지 않는다')
    ap.add_argument('--ip', default=DEFAULT_IP)
    args = ap.parse_args()

    pts = Points(SRC_YAML)
    vision = Vision(pts)                    # 카메라가 안 열리면 로봇에 연결하기 전에 멈춘다
    robot = RobotIO(pts, ip=args.ip)
    robot.vel_move = args.vel
    try:
        robot.connect()
        if not args.yes:
            move = robot.move_point

            def confirmed(name, *a, **kw):
                if input(f'{name} (으)로 이동한다. Enter (q = 그만) ').strip().lower() == 'q':
                    raise SystemExit('중단')
                return move(name, *a, **kw)
            robot.move_point = confirmed
        ok = MarkerGate(robot, pts, vision.markers).go(BOX_OF_TASK[args.task])
        print('도착' if ok else '마커가 없어 상자로 가지 않았다')
    finally:
        vision.stop()
        robot.close()


if __name__ == '__main__':
    main()
